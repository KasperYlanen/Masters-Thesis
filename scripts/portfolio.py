"""
Portfolio regret: the investor estimates a model on the first T years of a path (the data and starting values of the
parameter estimation study) and holds its optimal portfolio over the following year. The daily regret against the oracle (the
true model, parameters and filter) is

    r_t = 0.5 d_t' A_t d_t,   d_t = pi_hat_t - pi_star_t,   A_t = (zeta0 + zeta1 + zeta2) Sigma_t,

with the true Sigma_t; the regret of a path is its mean over the test year (bp per year). Investors: the HMM and the
FB-HMM at kappa = 0, the FB-HMM at kappa > 0, and at every kappa the no-regime investor (one state; closed-form MLE,
constant portfolio). Investors of a scenario and horizon are compared on the paths where none is degenerate.
The models are estimated here, as in the parameter estimation study (about 8 hours with 12 cores). Run cell by cell
in Positron.
"""

# %% Imports
import numpy as np
import pandas as pd
from plotnine import *

from latent_factor_models.parameters import (
    seed, n_days_per_year, n_assets, n_simulations, horizons, correlation, true_parameters,
    repeat_simulations, initial_prices_sims, corr_matrices_sims, generator_matrices_sims, initial_state_probs_sims
)
from latent_factor_models.processes import fb_hmm, transition_matrices_from_generators
from latent_factor_models.filtering import (
    discretized_filter_hmm, discretized_filter_fb_hmm, normalised_filter, fb_hmm_volatilities, fb_hmm_filter_step
)
from latent_factor_models.estimation import estimate
from latent_factor_models.plotting import theme_thesis, MODEL_COLORS, show_figure, set_thesis_style

set_thesis_style()

# Preferences (zeta0, zeta1, zeta2) with Omega = Q = Sigma, and the equally weighted tracking benchmark eta
zeta = np.array([2.0, 1.0, 3.0])
eta = np.full(n_assets, 1 / n_assets)

n_test_steps = n_days_per_year
test_seed = seed + 1  # The same for all scenarios: common random numbers in the test year

INVESTORS = {"hmm": "HMM", "fb_hmm": "FB-HMM", "no_regime": "No-regime"}

def investors_of(kappa):
    return (["hmm", "fb_hmm"] if kappa == 0 else ["fb_hmm"]) + ["no_regime"]

# %% Functions: Simulation

def scenario_parameters(kappa, delta):
    """True growth rates and volatilities of shape (n_assets, n_states, n_simulations)."""

    volatilities, growth_rates = true_parameters("fb_hmm", kappa, delta)
    return repeat_simulations(growth_rates), repeat_simulations(volatilities)

def simulate_paths(kappa, delta, horizon):
    """
    Prices (n_steps + 1, n_assets, n_simulations) of the estimation window (the data of the parameter estimation
    study) followed by the test year, and the window length.
    """

    growth_rates_sims, volatilities_sims = scenario_parameters(kappa, delta)
    horizon_steps = round(horizon * n_days_per_year)
    time_increment = 1 / n_days_per_year

    # Estimation window
    prices, states, unnormalised_filter = fb_hmm(
        initial_prices_sims, generator_matrices_sims, initial_state_probs_sims, growth_rates_sims, volatilities_sims,
        corr_matrices_sims, horizon, horizon_steps, n_simulations, seed
    )

    # Test year: the chain, prices and filter continue from day T with a separate generator
    transition_matrices = transition_matrices_from_generators(generator_matrices_sims, 1, n_days_per_year)
    cum_transition_matrices = np.cumsum(transition_matrices, axis=1)
    cum_transition_matrices[:, -1, :] = 1.0
    matrix_exponentials = np.moveaxis(transition_matrices, 2, 0)
    cholesky_factors = np.linalg.cholesky(np.moveaxis(corr_matrices_sims, 2, 0))
    corr_matrices_inverse = np.linalg.inv(np.moveaxis(corr_matrices_sims, 2, 0))

    chain_rng, noise_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(test_seed).spawn(2))
    uniforms = chain_rng.uniform(0, 1, size=(n_test_steps, n_simulations))
    brownian_increments = noise_rng.normal(0, np.sqrt(time_increment), size=(n_test_steps, n_simulations, n_assets))
    simulations = np.arange(n_simulations)

    state_indices = states[-1] - 1
    log_prices = [np.log(prices[-1])]
    filters = [unnormalised_filter[-1]]
    for k in range(n_test_steps):
        current_volatilities = fb_hmm_volatilities(filters[-1], volatilities_sims)
        diffusion_increments = current_volatilities * np.einsum("sab,sb->as", cholesky_factors, brownian_increments[k])
        log_returns = growth_rates_sims[:, state_indices, simulations] * time_increment + diffusion_increments
        log_prices.append(log_prices[-1] + log_returns)
        filters.append(fb_hmm_filter_step(filters[-1], log_returns, current_volatilities, matrix_exponentials,
                                          growth_rates_sims, corr_matrices_inverse, time_increment))
        state_indices = (uniforms[k][:, None] > cum_transition_matrices[state_indices, :, simulations]).sum(axis=1)

    asset_prices = np.concatenate([prices, np.exp(np.array(log_prices[1:]))], axis=0)

    return asset_prices, horizon_steps

# %% Functions: Portfolios and Regret

def equicorrelation_matrices(correlations):
    """Equicorrelation matrices of shape (n_assets, n_assets, n_simulations)."""

    correlations = np.asarray(correlations, dtype=float)
    return (1 - correlations) * np.eye(n_assets)[:, :, None] + correlations

def stationary_distributions(generator_matrices):
    """Stationary distributions (n_states, n_simulations) from p' (G + 1 1') = 1', as in the likelihood."""

    stationary_system = np.swapaxes(np.moveaxis(generator_matrices, 2, 0) + 1.0, 1, 2)
    ones = np.ones((generator_matrices.shape[2], generator_matrices.shape[0], 1))
    return np.linalg.solve(stationary_system, ones)[:, :, 0].T

def beliefs(model, growth_rates, volatilities, corr_matrices, generator_matrices, initial_probs, asset_prices,
            horizon_steps):
    """
    The model's filter over the whole path, and its growth rate estimates (n_test_steps, n_simulations, n_assets) and
    covariances (n_test_steps, n_simulations, n_assets, n_assets) for the days of the test year.
    """

    n_steps = asset_prices.shape[0] - 1
    n_years = n_steps / n_days_per_year
    test_days = slice(horizon_steps, horizon_steps + n_test_steps)

    if model == "hmm":
        diagonals = np.moveaxis(volatilities, 1, 0)
        covariance = diagonals[:, :, None] * np.moveaxis(corr_matrices, 2, 0) * diagonals[:, None, :]
        filter_probs = normalised_filter(discretized_filter_hmm(
            initial_probs, generator_matrices, growth_rates, np.moveaxis(covariance, 0, 2), asset_prices, n_years,
            n_steps, n_simulations
        ))[test_days]
        covariances = np.broadcast_to(covariance, (n_test_steps,) + covariance.shape)
    else:
        filter_probs = normalised_filter(discretized_filter_fb_hmm(
            initial_probs, generator_matrices, growth_rates, volatilities, corr_matrices, asset_prices, n_years,
            n_steps, n_simulations
        ))[test_days]
        diagonals = np.einsum("aks,tks->tsa", volatilities, filter_probs)
        covariances = diagonals[..., :, None] * np.moveaxis(corr_matrices, 2, 0)[None] * diagonals[..., None, :]

    return np.einsum("tks,aks->tsa", filter_probs, growth_rates), covariances

def criterion_matrices(growth_estimates, covariances):
    """A = (zeta0 + zeta1 + zeta2) Sigma and B = zeta0 (gamma_hat + diag(Sigma) / 2) + zeta1 Sigma eta."""

    A = zeta.sum() * covariances
    B = zeta[0] * (growth_estimates + 0.5 * np.diagonal(covariances, axis1=-2, axis2=-1)) + zeta[1] * covariances @ eta
    return A, B

def optimal_portfolios(growth_estimates, covariances):
    """Optimal weights pi = A^{-1} (c 1 + B), with c such that the weights sum to one."""

    A, B = criterion_matrices(growth_estimates, covariances)
    A_inv_B = np.linalg.solve(A, B[..., None])[..., 0]
    A_inv_1 = np.linalg.solve(A, np.ones(B.shape)[..., None])[..., 0]
    c = (1 - A_inv_B.sum(axis=-1)) / A_inv_1.sum(axis=-1)
    return c[..., None] * A_inv_1 + A_inv_B

def daily_regrets(portfolios, oracle_portfolios, true_covariances):
    """Daily regret 0.5 d' A d with the true A, of shape (n_test_steps, n_simulations)."""

    differences = portfolios - oracle_portfolios
    return 0.5 * zeta.sum() * np.einsum("tsa,tsab,tsb->ts", differences, true_covariances, differences)

def no_regime_estimates(asset_prices, horizon_steps):
    """Closed-form MLE of the one-state model on the estimation window: mean and covariance (divisor n) per year."""

    log_returns = np.moveaxis(np.diff(np.log(asset_prices[:horizon_steps + 1]), axis=0), 2, 0)
    means = log_returns.mean(axis=1)
    residuals = log_returns - means[:, None, :]
    covariances = np.einsum("sda,sdb->sab", residuals, residuals) / horizon_steps
    time_increment = 1 / n_days_per_year
    return means / time_increment, covariances / time_increment

def investor_portfolios(investor, kappa, delta, horizon, asset_prices, horizon_steps):
    """
    The investor's portfolios over the test year and its degenerate simulations. Degenerate simulations get the true
    parameters so that the filter runs; their regret is discarded.
    """

    if investor == "no_regime":
        portfolio = optimal_portfolios(*no_regime_estimates(asset_prices, horizon_steps))
        return np.broadcast_to(portfolio, (n_test_steps,) + portfolio.shape), np.zeros(n_simulations, dtype=bool)

    growth_rates_sims, volatilities_sims = scenario_parameters(kappa, delta)
    estimates = estimate(investor, kappa, delta, horizon)
    degenerate = estimates["degenerate"]

    def keep(estimated, true):
        return np.where(degenerate.reshape((1,) * (estimated.ndim - 1) + (n_simulations,)), true, estimated)

    true_volatilities = (volatilities_sims if investor == "fb_hmm"
                         else np.einsum("aks,ks->as", volatilities_sims, initial_state_probs_sims))
    generator_matrices = keep(estimates["generator_matrices"], generator_matrices_sims)
    growth_estimates, covariances = beliefs(
        investor, keep(estimates["growth_rates"], growth_rates_sims), keep(estimates["volatilities"], true_volatilities),
        equicorrelation_matrices(keep(estimates["correlations"], np.full(n_simulations, correlation))),
        generator_matrices, stationary_distributions(generator_matrices), asset_prices, horizon_steps
    )
    return optimal_portfolios(growth_estimates, covariances), degenerate

def oracle(kappa, delta, asset_prices, horizon_steps):
    """Oracle portfolios and true covariances over the test year."""

    growth_rates_sims, volatilities_sims = scenario_parameters(kappa, delta)
    growth_estimates, covariances = beliefs("fb_hmm", growth_rates_sims, volatilities_sims, corr_matrices_sims,
                                            generator_matrices_sims, initial_state_probs_sims, asset_prices,
                                            horizon_steps)
    return optimal_portfolios(growth_estimates, covariances), covariances

def compute_regret(kappa, delta, horizon):
    """Regret (bp per year) of every investor and simulation; nan for degenerate simulations."""

    asset_prices, horizon_steps = simulate_paths(kappa, delta, horizon)
    oracle_portfolios, true_covariances = oracle(kappa, delta, asset_prices, horizon_steps)

    frames = []
    for investor in investors_of(kappa):
        portfolios, degenerate = investor_portfolios(investor, kappa, delta, horizon, asset_prices, horizon_steps)
        regrets = 1e4 * daily_regrets(portfolios, oracle_portfolios, true_covariances).mean(axis=0)
        regrets[degenerate] = np.nan
        frames.append(pd.DataFrame({"kappa": kappa, "delta": delta, "horizon": horizon, "investor": INVESTORS[investor],
                                    "simulation": np.arange(n_simulations), "regret": regrets}))
    return pd.concat(frames, ignore_index=True)

def regret_results(scenarios):
    """Regrets of the scenarios (kappa, delta) at every horizon."""

    return pd.concat([compute_regret(kappa, delta, horizon) for kappa, delta in scenarios for horizon in horizons],
                     ignore_index=True)

# %% Functions: Results

def common_results(results):
    """Regrets with nan on the paths where any investor of the scenario and horizon is degenerate."""

    common = results.groupby(["kappa", "delta", "horizon", "simulation"])["regret"].transform(lambda r: r.notna().all())
    return results.assign(regret=results["regret"].where(common))

def regret_table(results):
    """Mean regret and its standard error on the common paths, the share of paths used, and the mean on own kept paths."""

    def summarise(regrets):
        kept = regrets.dropna()
        return pd.Series({"Mean (bp/yr)": kept.mean(), "SE (bp/yr)": kept.std(ddof=1) / np.sqrt(len(kept)),
                          "Used (%)": 100 * len(kept) / len(regrets)})

    keys = ["kappa", "delta", "horizon", "investor"]
    table = common_results(results).groupby(keys)["regret"].apply(summarise).unstack()
    table["Mean, own kept (bp/yr)"] = results.groupby(keys)["regret"].mean().reindex(table.index)
    table.index.names = ["Kappa", "Delta", "T", "Model"]
    return table.round(1)

def plot_regret(results, scenarios, grid):
    """
    Mean regret on the common paths against T: a kappa x delta grid of panels if grid, else one panel per scenario
    (kappa, delta) in the given order, three per row. Hollow points where more than 10% of the paths are not common.
    """

    results = results[[(k, d) in scenarios for k, d in zip(results["kappa"], results["delta"])]]
    summary = (common_results(results).groupby(["kappa", "delta", "horizon", "investor"], as_index=False)
               .agg(regret=("regret", "mean"), excluded=("regret", lambda r: r.isna().mean())))
    summary["Hollow"] = summary["excluded"] > 0.10
    summary["Row"] = pd.Categorical([rf"$\kappa = {k:g}$" for k in summary["kappa"]],
                                    categories=[rf"$\kappa = {k:g}$" for k in sorted({k for k, _ in scenarios})])
    summary["Column"] = pd.Categorical([rf"$\delta = {d:g}$" for d in summary["delta"]],
                                       categories=[rf"$\delta = {d:g}$" for d in sorted({d for _, d in scenarios})])
    summary["Panel"] = pd.Categorical([rf"$\kappa = {k:g}$, $\delta = {d:g}$"
                                       for k, d in zip(summary["kappa"], summary["delta"])],
                                      categories=[rf"$\kappa = {k:g}$, $\delta = {d:g}$" for k, d in scenarios])
    investor_labels = [label for label in INVESTORS.values() if label in set(summary["investor"])]
    summary["investor"] = pd.Categorical(summary["investor"], categories=investor_labels)
    colors = {"HMM": MODEL_COLORS["HMM"], "FB-HMM": MODEL_COLORS["FB-HMM"], "No-regime": "#808080"}

    return (ggplot(summary, aes("horizon", "regret", color="investor"))
            + geom_line(size=0.6)
            + geom_point(summary[~summary["Hollow"]], aes(fill="investor"), size=2)
            + geom_point(summary[summary["Hollow"]], fill="white", size=2, show_legend=False)
            + (facet_grid("Row ~ Column", scales="free_y") if grid else facet_wrap("Panel", ncol=3, scales="free_y"))
            + scale_x_log10(breaks=list(horizons), labels=[f"{h:g}" for h in horizons], minor_breaks=[])
            + scale_y_continuous(labels=lambda breaks: [f"{b:,.0f}" for b in breaks])
            + scale_color_manual(values=colors, breaks=investor_labels)
            + scale_fill_manual(values=colors, breaks=investor_labels)
            + labs(x="Estimation window, $T$ (years)", y="Regret", color="", fill="", title="Regret of the Portfolio")
            + theme_thesis()
            + theme(strip_background=element_blank(), strip_text=element_text(size=10)))

# %% Regret: kappa in {0, 1} and delta in {1, 4}

main_scenarios = [(0, 1), (0, 4), (1, 1), (1, 4)]
main_results = regret_results(main_scenarios)
print(regret_table(main_results).to_string())
show_figure(plot_regret(main_results, main_scenarios, grid=True), 4.2)

# %% Regret: delta = 2 at every kappa, and kappa = 0.5 at delta = 1 and 4

extra_scenarios = [(0, 2), (0.5, 2), (1, 2), (0.5, 1), (0.5, 4)]
extra_results = regret_results(extra_scenarios)
print(regret_table(extra_results).to_string())
show_figure(plot_regret(extra_results, extra_scenarios, grid=False), 4.2)
