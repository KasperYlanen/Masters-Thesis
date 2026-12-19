"""
Simulation of the Markov chain, the hidden Markov model (HMM) and the filter-based volatility HMM (FB-HMM).
"""

import numpy as np
from scipy.linalg import expm

from .filtering import discretized_filter_hmm, fb_hmm_filter_step, fb_hmm_volatilities, normalised_filter
from .parameters import (
    seed, n_days_per_year, n_simulations, true_parameters, covariance_matrix, repeat_simulations,
    initial_prices_sims, corr_matrices_sims, generator_matrices_sims, initial_state_probs_sims
)

def transition_matrices_from_generators(generator_matrices, n_years, n_steps):
    """One-step transition matrices exp(G dt) of shape (n_states, n_states, n_simulations)."""

    generator_matrices = np.asarray(generator_matrices, dtype=float)
    time_increment = n_years / n_steps
    return np.moveaxis(expm(np.moveaxis(generator_matrices, 2, 0) * time_increment), 0, 2)

def markov_chain(transition_matrices, initial_state_probs, n_steps, n_simulations, seed=None):
    """Markov chain paths by inverse transform sampling. Returns states 1, ..., n_states of shape (n_steps + 1, n_simulations)."""

    np.random.seed(seed)
    transition_matrices = np.asarray(transition_matrices, dtype=float)
    initial_state_probs = np.asarray(initial_state_probs, dtype=float)
    simulations = np.arange(n_simulations)

    cum_transition_matrices = np.cumsum(transition_matrices, axis=1)
    cum_transition_matrices[:, -1, :] = 1.0
    cum_initial_state_probs = np.cumsum(initial_state_probs, axis=0)
    cum_initial_state_probs[-1, :] = 1.0

    initial_uniforms = np.random.uniform(0, 1, size=n_simulations)
    uniforms = np.random.uniform(0, 1, size=(n_simulations, n_steps)).T

    states = np.empty((n_steps + 1, n_simulations), dtype=int)
    states[0] = (initial_uniforms > cum_initial_state_probs).sum(axis=0)
    for t in range(n_steps):
        states[t + 1] = (uniforms[t][:, None] > cum_transition_matrices[states[t], :, simulations]).sum(axis=1)

    return states + 1

def hmm(initial_prices, transition_matrices, initial_state_probs, n_years, n_steps, growth_rates, cov_matrices,
        n_simulations, seed=None):
    """
    Asset prices of the HMM, of shape (n_steps + 1, n_assets, n_simulations). The chain is simulated by markov_chain
    with the same seed, so it can be recovered by calling markov_chain again.
    """

    initial_prices = np.asarray(initial_prices, dtype=float)
    growth_rates = np.asarray(growth_rates, dtype=float)
    cov_matrices = np.asarray(cov_matrices, dtype=float)
    time_increment = n_years / n_steps
    n_assets = growth_rates.shape[0]
    simulations = np.arange(n_simulations)

    state_indices = markov_chain(transition_matrices, initial_state_probs, n_steps, n_simulations, seed) - 1
    growth_rates_stacked = np.moveaxis(growth_rates[:, state_indices[:-1], simulations], 0, 1)

    # Correlated Brownian increments
    cholesky_factors = np.linalg.cholesky(np.moveaxis(cov_matrices, 2, 0))
    rng = np.random.default_rng(seed)
    brownian_increments = rng.normal(loc=0, scale=np.sqrt(time_increment), size=(n_steps, n_simulations, n_assets))
    diffusion_increments = np.einsum("sab,tsb->tas", cholesky_factors, brownian_increments)

    log_returns = growth_rates_stacked * time_increment + diffusion_increments
    asset_prices = np.empty((n_steps + 1, n_assets, n_simulations))
    asset_prices[0] = initial_prices
    asset_prices[1:] = initial_prices * np.exp(np.cumsum(log_returns, axis=0))

    return asset_prices

def fb_hmm(initial_prices, generator_matrices, initial_state_probs, growth_rates, volatilities, corr_matrices, n_years,
           n_steps, n_simulations, seed=None):
    """
    Asset prices, states and filter of the FB-HMM, simulated jointly: on each day the volatility is frozen at the
    filter-weighted D(p_{t-1}) L, with C = L L'.

    Returns:
        tuple: Prices (n_steps + 1, n_assets, n_simulations), states (n_steps + 1, n_simulations) and the filter
               (n_steps + 1, n_states, n_simulations), rescaled to sum to one on every step.
    """

    initial_prices = np.asarray(initial_prices, dtype=float)
    growth_rates = np.asarray(growth_rates, dtype=float)
    volatilities = np.asarray(volatilities, dtype=float)
    corr_matrices = np.asarray(corr_matrices, dtype=float)
    time_increment = n_years / n_steps
    n_assets, n_states = growth_rates.shape[:2]
    simulations = np.arange(n_simulations)

    transition_matrices = transition_matrices_from_generators(generator_matrices, n_years, n_steps)
    matrix_exponentials = np.moveaxis(transition_matrices, 2, 0)

    # The chain does not depend on the prices, so it is simulated first
    states = markov_chain(transition_matrices, initial_state_probs, n_steps, n_simulations, seed)
    growth_rates_stacked = np.moveaxis(growth_rates[:, states[:-1] - 1, simulations], 0, 1)

    cholesky_factors = np.linalg.cholesky(np.moveaxis(corr_matrices, 2, 0))
    corr_matrices_inverse = np.linalg.inv(np.moveaxis(corr_matrices, 2, 0))
    rng = np.random.default_rng(seed)
    brownian_increments = rng.normal(loc=0, scale=np.sqrt(time_increment), size=(n_steps, n_simulations, n_assets))

    log_prices = np.empty((n_steps + 1, n_assets, n_simulations))
    log_prices[0] = np.log(initial_prices)
    unnormalised_filter = np.empty((n_steps + 1, n_states, n_simulations))
    unnormalised_filter[0] = initial_state_probs

    for t in range(1, n_steps + 1):
        current_volatilities = fb_hmm_volatilities(unnormalised_filter[t - 1], volatilities)
        diffusion_increments = current_volatilities * np.einsum("sab,sb->as", cholesky_factors, brownian_increments[t - 1])
        log_returns = growth_rates_stacked[t - 1] * time_increment + diffusion_increments
        log_prices[t] = log_prices[t - 1] + log_returns
        unnormalised_filter[t] = fb_hmm_filter_step(
            unnormalised_filter[t - 1], log_returns, current_volatilities, matrix_exponentials, growth_rates,
            corr_matrices_inverse, time_increment
        )

    return np.exp(log_prices), states, unnormalised_filter

def simulate_scenario(model, kappa, delta, n_years):
    """
    Simulates the n_simulations paths of a scenario with the common seed, and filters them with the true parameters.

    Returns:
        tuple: Prices (n_steps + 1, n_assets, n_simulations), states (n_steps + 1, n_simulations) and the filter
               (n_steps + 1, n_states, n_simulations).
    """

    n_steps = round(n_years * n_days_per_year)
    volatilities, growth_rates = true_parameters(model, kappa, delta)
    growth_rates_sims = repeat_simulations(growth_rates)

    if model == "hmm":
        cov_matrices_sims = repeat_simulations(covariance_matrix(volatilities))
        transition_matrices = transition_matrices_from_generators(generator_matrices_sims, n_years, n_steps)
        prices = hmm(initial_prices_sims, transition_matrices, initial_state_probs_sims, n_years, n_steps,
                     growth_rates_sims, cov_matrices_sims, n_simulations, seed)
        states = markov_chain(transition_matrices, initial_state_probs_sims, n_steps, n_simulations, seed)
        unnormalised_filter = discretized_filter_hmm(initial_state_probs_sims, generator_matrices_sims,
                                                     growth_rates_sims, cov_matrices_sims, prices, n_years, n_steps,
                                                     n_simulations)
    else:
        prices, states, unnormalised_filter = fb_hmm(
            initial_prices_sims, generator_matrices_sims, initial_state_probs_sims, growth_rates_sims,
            repeat_simulations(volatilities), corr_matrices_sims, n_years, n_steps, n_simulations, seed
        )

    return prices, states, normalised_filter(unnormalised_filter)
