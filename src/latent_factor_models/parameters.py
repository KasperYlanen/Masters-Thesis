"""
Parameters shared by all studies: the Markov chain, the assets, the grid of scenarios and the simulation settings.
Growth rates, volatilities and generator matrices are per year.
"""

import numpy as np

# %% Simulation

seed = 4533  # The same in all studies, so they use the same paths
n_days_per_year = 252
n_simulations = 1000
horizons = [0.5, 1, 2, 5, 10]  # Estimation windows T in years

# %% Markov Chain and Assets

n_states = 2
n_assets = 3
state_names = ["Regime 1", "Regime 2"]
initial_price = 1

# Two-regime S&P 500 estimates of Carbonneau & Godin (2021, Table 10), converted from 260 to 252 days per year
state_growth_rates = np.array([-0.2682, 0.1804]) * n_days_per_year / 260
state_volatilities = np.array([0.3328, 0.1193]) * np.sqrt(n_days_per_year / 260)
daily_transition_probs = np.array([
    [0.9645, 0.0355],
    [0.0114, 0.9886]
])
generator_matrix = (daily_transition_probs - np.eye(n_states)) * n_days_per_year
initial_state_probs = np.array([0.243, 0.757])  # Stationary distribution

# Assets: the regime values times independent U(0.5, 1.5) factors, growth rates drawn first
_parameter_rng = np.random.default_rng(4534)
asset_growth_rates = state_growth_rates * _parameter_rng.uniform(0.5, 1.5, size=(n_assets, n_states))
asset_volatilities = state_volatilities * _parameter_rng.uniform(0.5, 1.5, size=(n_assets, n_states))

correlation = 0.6
corr_matrix = np.full((n_assets, n_assets), correlation)
np.fill_diagonal(corr_matrix, 1.0)

# %% Scenarios

# kappa scales the state volatilities (FB-HMM only, 0: HMM), delta the state growth rates, around their stationary mean
kappas = [0, 0.5, 1]
deltas = [1, 2, 4]

def scenarios(model):
    """Scenarios (kappa, delta) of a model; the HMM has kappa = 0."""

    if model == "hmm":
        return [(0, delta) for delta in deltas]
    return [(kappa, delta) for kappa in kappas for delta in deltas]

def scenario_name(model, kappa, delta):
    """Plain-text name of a scenario, e.g. "FB-HMM, kappa = 1, delta = 2"."""

    if model == "hmm":
        return f"HMM, delta = {delta:g}"
    return f"FB-HMM, kappa = {kappa:g}, delta = {delta:g}"

def true_parameters(model, kappa, delta):
    """
    True (volatilities, growth_rates) of a scenario. Volatilities have shape (n_assets, n_states) in the FB-HMM and
    (n_assets, ) in the HMM (the stationary mean); growth rates have shape (n_assets, n_states).
    """

    average_volatilities = asset_volatilities @ initial_state_probs
    average_growth_rates = (asset_growth_rates @ initial_state_probs)[:, None]
    growth_rates = average_growth_rates + delta * (asset_growth_rates - average_growth_rates)

    if model == "hmm":
        return average_volatilities, growth_rates
    volatilities = average_volatilities[:, None] + kappa * (asset_volatilities - average_volatilities[:, None])
    return volatilities, growth_rates

def covariance_matrix(volatilities):
    """Covariance matrix D C D of the HMM from the volatilities of shape (n_assets, )."""

    return np.outer(volatilities, volatilities) * corr_matrix

def repeat_simulations(array, n_simulations=n_simulations):
    """Repeats an array along a new last axis of length n_simulations."""

    array = np.asarray(array)
    return np.repeat(array[..., None], n_simulations, axis=-1)

# %% Parameters per Simulation

initial_prices_sims = np.full((n_assets, n_simulations), float(initial_price))
corr_matrices_sims = repeat_simulations(corr_matrix)
generator_matrices_sims = repeat_simulations(generator_matrix)
initial_state_probs_sims = repeat_simulations(initial_state_probs)
