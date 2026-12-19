"""
Numerical maximum likelihood estimation of the HMM and the FB-HMM (Algorithms 1 and 2), and the rules that flag
degenerate estimates.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize

from .parameters import seed, n_simulations, correlation, true_parameters, repeat_simulations, generator_matrices_sims
from .processes import simulate_scenario

# %% Working Parameters

def _working_parameters(growth_rates, volatilities, correlation, generator_matrix):
    """Unconstrained working parameters [gamma, log sigma, logit-type rho, log G_ij (i != j)] of one simulation."""

    growth_rates = np.asarray(growth_rates, dtype=float)
    volatilities = np.asarray(volatilities, dtype=float)
    generator_matrix = np.asarray(generator_matrix, dtype=float)
    n_assets, n_states = growth_rates.shape
    lower_bound = -1 / (n_assets - 1)
    off_diagonal = ~np.eye(n_states, dtype=bool)

    return np.concatenate([
        growth_rates.ravel(),
        np.log(volatilities).ravel(),
        [np.log((correlation - lower_bound) / (1 - correlation))],
        np.log(generator_matrix[off_diagonal])
    ])

def _natural_parameters(etas, n_assets, n_states, model):
    """Natural parameters (growth rates, volatilities, correlations, generator matrices) of a batch of working parameters."""

    etas = np.atleast_2d(np.asarray(etas, dtype=float))
    n_batch = etas.shape[0]
    n_growth = n_assets * n_states
    n_volatilities = n_assets * n_states if model == "fb_hmm" else n_assets
    lower_bound = -1 / (n_assets - 1)
    off_diagonal = ~np.eye(n_states, dtype=bool)

    eta_growth, eta_volatilities, eta_correlation, eta_generator = np.split(
        etas, np.cumsum([n_growth, n_volatilities, 1]), axis=1
    )
    growth_rates = eta_growth.reshape(n_batch, n_assets, n_states)
    volatilities = np.exp(eta_volatilities)
    if model == "fb_hmm":
        volatilities = volatilities.reshape(n_batch, n_assets, n_states)
    correlations = lower_bound + (1 - lower_bound) / (1 + np.exp(-eta_correlation[:, 0]))

    generator_matrices = np.zeros((n_batch, n_states, n_states))
    generator_matrices[:, off_diagonal] = np.exp(eta_generator)
    generator_matrices[:, np.arange(n_states), np.arange(n_states)] = -generator_matrices.sum(axis=2)

    return growth_rates, volatilities, correlations, generator_matrices

# %% Log-Likelihood

def _log_likelihood_batch(etas, log_returns, n_states, time_increment, model):
    """Log-likelihood (Algorithm 1) of one simulation for a batch of working parameters, with log-sum-exp scaling."""

    n_steps, n_assets = log_returns.shape

    with np.errstate(all="ignore"):
        growth_rates, volatilities, correlations, generator_matrices = _natural_parameters(etas, n_assets, n_states, model)
        n_batch = growth_rates.shape[0]

        # Equicorrelation matrix through its closed-form inverse and determinant
        one_minus_rho = 1 - correlations
        one_plus_rho = 1 + (n_assets - 1) * correlations
        inverse_weight = correlations / one_plus_rho
        log_det_corr = (n_assets - 1) * np.log(one_minus_rho) + np.log(one_plus_rho)

        # Overflowed rates get a nan log-likelihood through p_0 below
        finite_generators = np.isfinite(generator_matrices).all(axis=(1, 2))
        generator_matrices = np.where(finite_generators[:, None, None], generator_matrices, 0.0)
        transition_matrices = expm(generator_matrices * time_increment)

        # Stationary distribution from p_0' (G + 1 1') = 1'; nan if the system is singular
        stationary_system = np.swapaxes(generator_matrices + 1.0, 1, 2)
        try:
            state_probs = np.linalg.solve(stationary_system, np.ones((n_batch, n_states, 1)))[:, :, 0]
        except np.linalg.LinAlgError:
            state_probs = np.full((n_batch, n_states), np.nan)
            for b in range(n_batch):
                try:
                    state_probs[b] = np.linalg.solve(stationary_system[b], np.ones(n_states))
                except np.linalg.LinAlgError:
                    pass
        state_probs[~finite_generators] = np.nan

        means = growth_rates * time_increment
        log_constant = -0.5 * n_assets * np.log(2 * np.pi * time_increment) - 0.5 * log_det_corr

        def log_densities(residuals, current_volatilities):
            # Gaussian log-densities with covariance D C D dt, for residuals of shape (n_batch, n_assets, k)
            scaled = residuals / current_volatilities[:, :, None]
            quadratic_form = ((scaled ** 2).sum(axis=1) - inverse_weight[:, None] * scaled.sum(axis=1) ** 2) \
                / (one_minus_rho[:, None] * time_increment)
            log_det_volatility = np.log(current_volatilities).sum(axis=1)
            return (log_constant - log_det_volatility)[:, None] - 0.5 * quadratic_form

        # HMM: constant covariance, so all densities are computed at once
        if model == "hmm":
            residuals = log_returns.T[None, :, :, None] - means[:, :, None, :]
            all_log_densities = log_densities(
                residuals.reshape(n_batch, n_assets, n_steps * n_states), volatilities
            ).reshape(n_batch, n_steps, n_states)

        # Forward recursion
        log_likelihood = np.zeros(n_batch)
        for t in range(n_steps):
            if model == "hmm":
                log_f = all_log_densities[:, t]
            else:
                current_volatilities = np.einsum("bas,bs->ba", volatilities, state_probs)
                log_f = log_densities(log_returns[t][None, :, None] - means, current_volatilities)

            max_log_f = log_f.max(axis=1)
            weighted_probs = state_probs * np.exp(log_f - max_log_f[:, None])
            scaled_u = weighted_probs.sum(axis=1)
            log_likelihood += max_log_f + np.log(scaled_u)
            state_probs = np.einsum("bj,bjk->bk", weighted_probs / scaled_u[:, None], transition_matrices)

    return log_likelihood

# %% Numerical MLE

_PENALTY = 1e10  # -ell where the log-likelihood is not finite, so BFGS steps back

def _objective(eta, log_returns, n_states, time_increment, model):
    """-ell(eta) and its central finite-difference gradient, in one batched pass."""

    n_parameters = eta.size
    steps = 1e-5 * (1 + np.abs(eta))
    shifts = np.diag(steps)
    log_likelihoods = _log_likelihood_batch(np.vstack([eta, eta + shifts, eta - shifts]), log_returns, n_states,
                                            time_increment, model)

    value = -log_likelihoods[0]
    gradient = -(log_likelihoods[1:n_parameters + 1] - log_likelihoods[n_parameters + 1:]) / (2 * steps)
    if not np.isfinite(value):
        return _PENALTY, np.zeros(n_parameters)
    return value, np.nan_to_num(gradient, nan=0.0, posinf=0.0, neginf=0.0)

def _estimate_simulation(log_returns, starting_etas, n_assets, n_states, time_increment, model):
    """
    BFGS from each starting value of one simulation; keeps the highest log-likelihood and sorts the states by
    ascending average growth rate. None if no start gives a finite log-likelihood.
    """

    best_eta, best_log_likelihood = None, -np.inf
    for starting_eta in starting_etas:
        result = minimize(_objective, starting_eta, args=(log_returns, n_states, time_increment, model), jac=True,
                          method="BFGS", options={"gtol": 1e-4, "maxiter": 1000})
        if np.isfinite(result.fun) and result.fun < _PENALTY and -result.fun > best_log_likelihood:
            best_eta, best_log_likelihood = result.x, -result.fun

    if best_eta is None:
        return None

    growth_rates, volatilities, correlation, generator_matrix = (
        parameter[0] for parameter in _natural_parameters(best_eta, n_assets, n_states, model)
    )
    order = np.argsort(growth_rates.mean(axis=0))
    growth_rates = growth_rates[:, order]
    volatilities = volatilities[:, order] if model == "fb_hmm" else volatilities
    generator_matrix = generator_matrix[np.ix_(order, order)]

    return growth_rates, volatilities, correlation, generator_matrix, best_log_likelihood

def numerical_mle(log_returns, starting_values, n_years, n_steps, n_simulations, model="fb_hmm"):
    """
    Numerical MLE (Algorithm 2) of every simulation by BFGS from each starting value. The simulations are estimated in
    parallel, one per core.

    Parameters:
        log_returns (np.ndarray): Log returns of shape (n_steps, n_assets, n_simulations).
        starting_values (list[dict]): Starting values with the keys "growth_rates", "volatilities", "correlations"
                                      and "generator_matrices", simulations on the last axis.

    Returns:
        tuple: Growth rates, volatilities, correlations, generator matrices, log-likelihoods and failed (booleans),
               simulations on the last axis; nan where the estimation failed.
    """

    log_returns = np.asarray(log_returns, dtype=float)
    time_increment = n_years / n_steps
    n_assets = log_returns.shape[1]
    n_states = np.asarray(starting_values[0]["growth_rates"]).shape[1]

    growth_rates = np.full((n_assets, n_states, n_simulations), np.nan)
    volatilities = np.full((n_assets, n_states, n_simulations) if model == "fb_hmm" else (n_assets, n_simulations), np.nan)
    correlations = np.full(n_simulations, np.nan)
    generator_matrices = np.full((n_states, n_states, n_simulations), np.nan)
    log_likelihoods = np.full(n_simulations, np.nan)
    failed = np.zeros(n_simulations, dtype=bool)

    def arguments(s):
        starting_etas = [
            _working_parameters(theta["growth_rates"][..., s], theta["volatilities"][..., s],
                                theta["correlations"][s], theta["generator_matrices"][..., s])
            for theta in starting_values
        ]
        return log_returns[:, :, s], starting_etas, n_assets, n_states, time_increment, model

    # One thread per worker: the workers read these variables when they import numpy
    thread_variables = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    original_variables = {name: os.environ.get(name) for name in thread_variables}
    os.environ.update({name: "1" for name in thread_variables})

    # On Windows the workers import the file of __main__ (the calling script); it is hidden so they do not rerun it
    main_module = sys.modules["__main__"]
    hidden_main = {name: main_module.__dict__.pop(name) for name in ("__file__", "__spec__") if name in main_module.__dict__}
    if "__spec__" in hidden_main:
        main_module.__spec__ = None

    try:
        with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
            futures = {executor.submit(_estimate_simulation, *arguments(s)): s for s in range(n_simulations)}
            for future in as_completed(futures):
                s = futures[future]
                try:
                    estimate = future.result()
                except Exception:
                    estimate = None
                if estimate is None:
                    failed[s] = True
                else:
                    growth_rates[:, :, s], volatilities[..., s], correlations[s], generator_matrices[:, :, s], log_likelihoods[s] = estimate
    finally:
        main_module.__dict__.update(hidden_main)
        for name, value in original_variables.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    return growth_rates, volatilities, correlations, generator_matrices, log_likelihoods, failed

def perturbed_starting_values(growth_rates, volatilities, correlations, generator_matrices, n_starting_values, scale,
                              seed):
    """
    The given parameters followed by n_starting_values - 1 perturbations in the working parameters: growth rates times
    1 + scale Z, and scale Z added to log sigma, the transformed correlation and log G_ij.
    """

    growth_rates = np.asarray(growth_rates, dtype=float)
    volatilities = np.asarray(volatilities, dtype=float)
    correlations = np.asarray(correlations, dtype=float)
    generator_matrices = np.asarray(generator_matrices, dtype=float)
    lower_bound = -1 / (growth_rates.shape[0] - 1)
    off_diagonal = ~np.eye(generator_matrices.shape[0], dtype=bool)
    diagonal = np.arange(len(off_diagonal))
    rng = np.random.default_rng(seed)

    starting_values = [{"growth_rates": growth_rates, "volatilities": volatilities, "correlations": correlations,
                        "generator_matrices": generator_matrices}]
    for _ in range(n_starting_values - 1):
        eta_correlations = (np.log((correlations - lower_bound) / (1 - correlations))
                            + scale * rng.standard_normal(correlations.shape))
        perturbed_generators = np.where(
            off_diagonal[:, :, None], generator_matrices * np.exp(scale * rng.standard_normal(generator_matrices.shape)), 0.0
        )
        perturbed_generators[diagonal, diagonal] = -perturbed_generators.sum(axis=1)

        starting_values.append({
            "growth_rates": growth_rates * (1 + scale * rng.standard_normal(growth_rates.shape)),
            "volatilities": volatilities * np.exp(scale * rng.standard_normal(volatilities.shape)),
            "correlations": lower_bound + (1 - lower_bound) / (1 + np.exp(-eta_correlations)),
            "generator_matrices": perturbed_generators
        })

    return starting_values

# %% Degenerate Estimates

# Degenerate estimates: a failed estimation, a volatility outside VOLATILITY_BOUNDS, or a regime left at a rate above
# MAX_SWITCHING_RATE (shorter than a trading day on average); all per year
VOLATILITY_BOUNDS = (0.01, 5.0)
MAX_SWITCHING_RATE = 252

def degenerate_reasons(estimates):
    """
    Flags of shape (n_simulations, ) per reason, each counted under its first reason, and their union "Degenerate".
    estimates holds "failed", "volatilities" and "generator_matrices" with the simulations on the last axis.
    """

    failed = estimates["failed"]
    volatilities = estimates["volatilities"].reshape(-1, failed.size)
    out_of_bounds = ((volatilities < VOLATILITY_BOUNDS[0]) | (volatilities > VOLATILITY_BOUNDS[1])).any(axis=0) & ~failed
    leaving_rates = -np.diagonal(estimates["generator_matrices"], axis1=0, axis2=1)  # (n_simulations, n_states)
    short_regime = (leaving_rates > MAX_SWITCHING_RATE).any(axis=1) & ~failed & ~out_of_bounds

    return {"Failed": failed, "Volatility out of bounds": out_of_bounds, "Regime shorter than a day": short_regime,
            "Degenerate": failed | out_of_bounds | short_regime}

# %% Estimation of a Scenario

def starting_values(model, kappa, delta, n_starts=2, scale=0.3, start_seed=seed):
    """The true parameters of a scenario followed by n_starts - 1 perturbations of them (the study uses the defaults)."""

    volatilities, growth_rates = true_parameters(model, kappa, delta)
    return perturbed_starting_values(
        repeat_simulations(growth_rates), repeat_simulations(volatilities), np.full(n_simulations, correlation),
        generator_matrices_sims, n_starts, scale, start_seed
    )

def estimate(model, kappa, delta, horizon, starts=None):
    """
    Simulates the paths of a scenario over the horizon (years) and estimates the model on each, from the study's
    starting values unless starts is given. Returns a dict of the estimates with the flag "degenerate".
    """

    starts = starting_values(model, kappa, delta) if starts is None else starts
    prices = simulate_scenario(model, kappa, delta, horizon)[0]
    keys = ["growth_rates", "volatilities", "correlations", "generator_matrices", "log_likelihoods", "failed"]
    estimates = dict(zip(keys, numerical_mle(np.diff(np.log(prices), axis=0), starts, horizon, prices.shape[0] - 1,
                                             n_simulations, model=model)))
    estimates["degenerate"] = degenerate_reasons(estimates)["Degenerate"]
    return estimates
