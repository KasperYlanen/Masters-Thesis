"""
Discretised Wonham filters of the HMM and the FB-HMM. The unnormalised filters are rescaled to sum to one on every step
for numerical stability, which leaves the normalised filter unchanged.
"""

import numpy as np
from scipy.linalg import expm

def discretized_filter_hmm(initial_state_probs, generator_matrices, growth_rates, cov_matrices, asset_prices, n_years,
                           n_steps, n_simulations):
    """Filter of the HMM, of shape (n_steps + 1, n_states, n_simulations)."""

    initial_state_probs = np.asarray(initial_state_probs, dtype=float)
    growth_rates = np.asarray(growth_rates, dtype=float)
    cov_matrices_inverse = np.linalg.inv(np.moveaxis(np.asarray(cov_matrices, dtype=float), 2, 0))
    time_increment = n_years / n_steps
    n_states = growth_rates.shape[1]

    log_returns = np.diff(np.log(asset_prices), axis=0)
    matrix_exponentials = expm(np.moveaxis(np.asarray(generator_matrices, dtype=float), 2, 0) * time_increment)
    quadratic_terms = np.einsum("aks,sab,bks->ks", growth_rates, cov_matrices_inverse, growth_rates)

    unnormalised_filter = np.empty((n_steps + 1, n_states, n_simulations))
    unnormalised_filter[0] = initial_state_probs
    for t in range(1, n_steps + 1):
        linear_terms = np.einsum("aks,sab,bs->ks", growth_rates, cov_matrices_inverse, log_returns[t - 1])
        log_y = linear_terms - 0.5 * quadratic_terms * time_increment
        y = np.exp(log_y - log_y.max(axis=0))  # The maximum cancels in the rescaling
        unnormalised_filter[t] = np.einsum("skj,ks->js", matrix_exponentials, unnormalised_filter[t - 1] * y)
        unnormalised_filter[t] = unnormalised_filter[t] / unnormalised_filter[t].sum(axis=0)

    return unnormalised_filter

def fb_hmm_volatilities(unnormalised_filter, volatilities):
    """Filter-weighted volatilities, the diagonal of D(p), of shape (n_assets, n_simulations)."""

    filter_probs = unnormalised_filter / unnormalised_filter.sum(axis=0)
    return np.einsum("aks,ks->as", volatilities, filter_probs)

def fb_hmm_filter_step(unnormalised_filter, log_returns, current_volatilities, matrix_exponentials, growth_rates,
                       corr_matrices_inverse, time_increment):
    """
    One step of the FB-HMM filter with Sigma_{t-1} = D(p_{t-1}) C D(p_{t-1}). Matrix exponentials have shape
    (n_simulations, n_states, n_states) and inverse correlation matrices (n_simulations, n_assets, n_assets).
    """

    scaled_growth_rates = growth_rates / current_volatilities[:, None, :]
    scaled_log_returns = log_returns / current_volatilities
    quadratic_terms = np.einsum("aks,sab,bks->ks", scaled_growth_rates, corr_matrices_inverse, scaled_growth_rates)
    linear_terms = np.einsum("aks,sab,bs->ks", scaled_growth_rates, corr_matrices_inverse, scaled_log_returns)

    log_y = linear_terms - 0.5 * quadratic_terms * time_increment
    y = np.exp(log_y - log_y.max(axis=0))  # The maximum cancels in the rescaling
    next_filter = np.einsum("skj,ks->js", matrix_exponentials, unnormalised_filter * y)

    return next_filter / next_filter.sum(axis=0)

def discretized_filter_fb_hmm(initial_state_probs, generator_matrices, growth_rates, volatilities, corr_matrices,
                              asset_prices, n_years, n_steps, n_simulations):
    """Filter of the FB-HMM, of shape (n_steps + 1, n_states, n_simulations)."""

    growth_rates = np.asarray(growth_rates, dtype=float)
    volatilities = np.asarray(volatilities, dtype=float)
    corr_matrices_inverse = np.linalg.inv(np.moveaxis(np.asarray(corr_matrices, dtype=float), 2, 0))
    time_increment = n_years / n_steps
    n_states = growth_rates.shape[1]

    log_returns = np.diff(np.log(asset_prices), axis=0)
    matrix_exponentials = expm(np.moveaxis(np.asarray(generator_matrices, dtype=float), 2, 0) * time_increment)

    unnormalised_filter = np.empty((n_steps + 1, n_states, n_simulations))
    unnormalised_filter[0] = np.asarray(initial_state_probs, dtype=float)
    for t in range(1, n_steps + 1):
        current_volatilities = fb_hmm_volatilities(unnormalised_filter[t - 1], volatilities)
        unnormalised_filter[t] = fb_hmm_filter_step(
            unnormalised_filter[t - 1], log_returns[t - 1], current_volatilities, matrix_exponentials, growth_rates,
            corr_matrices_inverse, time_increment
        )

    return unnormalised_filter

def normalised_filter(unnormalised_filter):
    """Normalises a filter of shape (n_times, n_states, n_simulations) to sum to one over the states."""

    return unnormalised_filter / unnormalised_filter.sum(axis=1, keepdims=True)
