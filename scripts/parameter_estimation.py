"""
Parameter estimation: for every scenario and horizon T, the n_simulations paths are simulated and estimated by
numerical MLE from two starting values, the truth and a perturbation of it (scale 0.3), the HMM for every delta and
the FB-HMM for every kappa and delta. Figures and tables:
    - histograms and standard deviations of the kept estimates at delta = 4, per model and asset,
    - the share of degenerate estimates per scenario and horizon,
    - histograms of all estimates (degenerate ones included) of the HMM holding time and the FB-HMM volatilities, and
    - the multi-start analysis: the HMM at delta = 1, T = 1 estimated separately from 50 starting values (1. the
      truth, 2. the perturbation above, 3-50. perturbations with scale 1), with the degenerate estimates against the
      number of starting values R (the best of the first R).
The estimation runs in parallel on all cores and takes about 11 hours with 12 cores. Run cell by cell in Positron.
"""

# %% Imports
import numpy as np
import pandas as pd
from mizani.breaks import breaks_log
from plotnine import *

from latent_factor_models.parameters import (
    seed, n_days_per_year, n_simulations, horizons, kappas, deltas, generator_matrix, scenarios, true_parameters
)
from latent_factor_models.estimation import (
    starting_values, estimate, degenerate_reasons, VOLATILITY_BOUNDS, MAX_SWITCHING_RATE
)
from latent_factor_models.plotting import (
    MODEL_COLORS, OKABE_ITO, set_thesis_style, theme_thesis, show_figure, plot_parameter_histograms,
    plot_std_against_horizon
)

set_thesis_style()

# %% Estimation

all_estimates = {}
for model in ["hmm", "fb_hmm"]:
    for kappa, delta in scenarios(model):
        for horizon in horizons:
            all_estimates[(model, kappa, delta, horizon)] = estimate(model, kappa, delta, horizon)
            print(f"Estimated {model}, kappa = {kappa:g}, delta = {delta:g}, T = {horizon:g}", flush=True)

# %% Functions: Kept Estimates

def asset_estimates(model, kappa, delta, asset):
    """
    Kept estimates of one asset per parameter label, of shape (n_horizons, n_simulations) with nan for the degenerate
    simulations, the true values, and the share of degenerate simulations per horizon. The estimated states are sorted
    by ascending average growth rate, and so are the true values.
    """

    loaded = [all_estimates[(model, kappa, delta, horizon)] for horizon in horizons]
    degenerate = np.array([e["degenerate"] for e in loaded])
    volatilities, growth_rates = true_parameters(model, kappa, delta)
    state_order = np.argsort(growth_rates.mean(axis=0))
    i = asset - 1

    def kept(values):
        return np.where(degenerate, np.nan, np.array(values))

    estimates, true_values = {}, {}
    for k, j in enumerate(state_order):
        estimates[rf"$\gamma_{asset}({k + 1})$"] = kept([e["growth_rates"][i, k] for e in loaded])
        true_values[rf"$\gamma_{asset}({k + 1})$"] = growth_rates[i, j]
    if model == "hmm":
        estimates[rf"$\sigma_{asset}$"] = kept([e["volatilities"][i] for e in loaded])
        true_values[rf"$\sigma_{asset}$"] = volatilities[i]
    else:
        for k, j in enumerate(state_order):
            estimates[rf"$\sigma_{asset}({k + 1})$"] = kept([e["volatilities"][i, k] for e in loaded])
            true_values[rf"$\sigma_{asset}({k + 1})$"] = volatilities[i, j]

    return estimates, true_values, degenerate.mean(axis=1)

# Models of the figures at delta = 4: (model, kappa, label, colour, marker)
summary_delta = 4
summary_models = [
    ("hmm", 0, "HMM", MODEL_COLORS["HMM"], "o"),
    ("fb_hmm", 0, r"FB-HMM ($\kappa = 0$)", "#555555", "s"),
    ("fb_hmm", 0.5, r"FB-HMM ($\kappa = 0.5$)", OKABE_ITO[3], "^"),
    ("fb_hmm", 1, r"FB-HMM ($\kappa = 1$)", MODEL_COLORS["FB-HMM"], "D"),
]

# %% Figures: Histograms of the Kept Estimates

for model, kappa, _, color, _ in summary_models:
    name = "HMM" if model == "hmm" else "FB-HMM"
    scenario = (rf"$\delta = {summary_delta:g}$" if model == "hmm"
                else rf"$\kappa = {kappa:g}$, $\delta = {summary_delta:g}$")
    file_prefix = "histograms_hmm" if model == "hmm" else f"histograms_fb_hmm_k{kappa:g}"
    for asset in [1, 2, 3]:
        estimates, true_values, _ = asset_estimates(model, kappa, summary_delta, asset)
        p = plot_parameter_histograms(estimates, true_values, horizons, color, f"{name}: Estimates of Asset {asset}",
                                      f"({scenario})")
        show_figure(p, 4.2)

# %% Figures: Standard Deviation against the Horizon

# Hollow points: more than 10% of the estimates are degenerate
for asset in [1, 2, 3]:
    stds, hollow, colors, shapes = {}, {}, {}, {}
    for model, kappa, label, color, shape in summary_models:
        estimates, _, shares = asset_estimates(model, kappa, summary_delta, asset)
        colors[label], shapes[label] = color, shape
        for parameter, values in estimates.items():
            stds[(parameter, label)] = np.nanstd(values, axis=1, ddof=1)
            hollow[(parameter, label)] = shares > 0.10

    # Panels: growth rates, the HMM volatility, then the FB-HMM volatilities
    order = [rf"$\gamma_{asset}(1)$", rf"$\gamma_{asset}(2)$", rf"$\sigma_{asset}$", rf"$\sigma_{asset}(1)$",
             rf"$\sigma_{asset}(2)$"]
    stds = {key: stds[key] for parameter in order for key in stds if key[0] == parameter}

    p = plot_std_against_horizon(stds, horizons, colors, shapes, hollow,
                                 f"Standard Deviation of the Estimates of Asset {asset}",
                                 rf"($\delta = {summary_delta:g}$)")
    show_figure(p, 2.8)

# %% Table: Share of Degenerate Estimates (%)

rows = {}
for delta in deltas:
    for model, kappa in [("hmm", 0)] + [("fb_hmm", kappa) for kappa in kappas]:
        label = "HMM" if model == "hmm" else f"FB-HMM, kappa = {kappa:g}"
        rows[(f"delta = {delta:g}", label)] = {
            f"T = {h:g}": round(100 * all_estimates[(model, kappa, delta, h)]["degenerate"].mean()) for h in horizons
        }
excluded_table = pd.DataFrame(rows).T
excluded_table.index.names = ["Delta", "Model"]
print(excluded_table.to_string())

# %% Functions: Degenerate Estimates

def plot_degenerate(rows, asset, title, subtitle):
    """
    Histograms of all estimates of the HMM's shortest holding time (days) and the FB-HMM (kappa = 1) volatilities of
    an asset, one row per (delta, horizon, label) of rows, on log axes clipped at the degeneracy thresholds (the
    degenerate estimates pile up at the edges), true values dashed. Failed estimations are left out.
    """

    hmm_label = "HMM: shortest holding time (days)"
    fb_hmm_labels = [rf"FB-HMM: $\sigma_{asset}({j})$" for j in [1, 2]]
    parameter_labels = [hmm_label] + fb_hmm_labels
    holding_time_limits = (n_days_per_year / MAX_SWITCHING_RATE, 1000)

    frames = []
    for delta, horizon, row_label in rows:
        hmm = all_estimates[("hmm", 0, delta, horizon)]
        fb_hmm = all_estimates[("fb_hmm", 1, delta, horizon)]
        leaving_rates = -np.diagonal(hmm["generator_matrices"], axis1=0, axis2=1)
        values = {hmm_label: (n_days_per_year / leaving_rates.max(axis=1))[~hmm["failed"]]}
        limits = {hmm_label: holding_time_limits}
        for j, label in enumerate(fb_hmm_labels):
            values[label] = fb_hmm["volatilities"][asset - 1, j][~fb_hmm["failed"]]
            limits[label] = VOLATILITY_BOUNDS
        for label, v in values.items():
            frames.append(pd.DataFrame({"Estimate": np.clip(v, *limits[label]), "Parameter": label, "Row": row_label,
                                        "Model": "HMM" if label == hmm_label else "FB-HMM"}))

    frame = pd.concat(frames)
    frame["Parameter"] = pd.Categorical(frame["Parameter"], categories=parameter_labels)
    frame["Row"] = pd.Categorical(frame["Row"], categories=[row_label for _, _, row_label in rows])

    # True values; the volatilities sorted by ascending average growth rate, as the estimates
    volatilities, growth_rates = true_parameters("fb_hmm", 1, rows[0][0])
    state_order = np.argsort(growth_rates.mean(axis=0))
    true_frame = pd.DataFrame({
        "Parameter": pd.Categorical(parameter_labels, categories=parameter_labels),
        "Estimate": [n_days_per_year / (-np.diag(generator_matrix)).max()]
                    + [volatilities[asset - 1, state_order[j]] for j in [0, 1]]
    })

    return (ggplot(frame, aes("Estimate", fill="Model"))
            + geom_histogram(bins=40, alpha=0.8, size=0)
            + geom_vline(true_frame, aes(xintercept="Estimate"), color="black", linetype="dashed", size=0.5)
            + facet_grid("Row ~ Parameter", scales="free")
            + scale_x_log10(breaks=breaks_log(n=4), labels=lambda breaks: [f"{b:g}" for b in breaks])
            + scale_fill_manual(values=MODEL_COLORS)
            + labs(x="Estimate", y="Frequency", title=title, subtitle=subtitle)
            + theme_thesis()
            + theme(legend_position="none", strip_background=element_blank(), strip_text=element_text(size=10),
                    panel_spacing_x=0.03, plot_title=element_text(ha="center"),
                    plot_subtitle=element_text(size=11, ha="center")))

# %% Figures: Degenerate Estimates

# delta = 1 (hard to tell the regimes apart) and delta = 4 (easy) at T = 2
show_figure(
    plot_degenerate([(delta, 2, rf"$\delta = {delta:g}$") for delta in [1, 4]], 3,
                    "Estimates of the Holding Time and the Volatilities of Asset 3",
                    r"($T = 2$; FB-HMM: $\kappa = 1$)"), 3.2
)

# Every horizon at delta = 1
for asset in [1, 2, 3]:
    show_figure(
        plot_degenerate([(1, horizon, f"$T = {horizon:g}$") for horizon in horizons], asset,
                        f"Estimates of the Holding Time and the Volatilities of Asset {asset}",
                        r"($\delta = 1$; FB-HMM: $\kappa = 1$)"), 6.4
    )

# %% Multi-Start Analysis: Estimation

multi_starts = starting_values("hmm", 0, 1) + starting_values("hmm", 0, 1, 50 - 1, 1.0, seed + 1)[1:]
start_estimates = []
for r, start in enumerate(multi_starts, start=1):
    start_estimates.append(estimate("hmm", 0, 1, 1, [start]))
    print(f"Estimated starting value {r} / 50", flush=True)
starts = {key: np.stack([e[key] for e in start_estimates]) for key in start_estimates[0] if key != "degenerate"}

def best_of_first(n_starts):
    """Estimates with the highest log-likelihood among the first n_starts starting values."""

    log_likelihoods = np.where(starts["failed"][:n_starts], -np.inf, starts["log_likelihoods"][:n_starts])
    best = log_likelihoods.argmax(axis=0)
    chosen = {key: np.moveaxis(values[:n_starts], 0, -1)[..., np.arange(n_simulations), best]
              for key, values in starts.items() if key != "failed"}
    chosen["failed"] = starts["failed"][:n_starts].all(axis=0)
    return chosen

# %% Multi-Start Analysis: Table

# R = 2 must reproduce the estimates of the study
difference = np.nanmax(np.abs(best_of_first(2)["log_likelihoods"] - all_estimates[("hmm", 0, 1, 1)]["log_likelihoods"]))
print(f"R = 2 against the study: largest log-likelihood difference {difference:.2e}")

# Number of degenerate estimates per reason, and the gain in the best log-likelihood relative to R = 2
reference = best_of_first(2)["log_likelihoods"]
multi_start_rows = {}
for n_starts in [2, 3, 5, 10, 20, 50]:
    chosen = best_of_first(n_starts)
    gain = chosen["log_likelihoods"] - reference
    multi_start_rows[n_starts] = {reason: int(flags.sum()) for reason, flags in degenerate_reasons(chosen).items()}
    multi_start_rows[n_starts] |= {"Higher log-lik. than R = 2 (%)": round(100 * np.nanmean(gain > 1e-6), 1),
                                   "Mean log-lik. gain": round(np.nanmean(gain), 2)}
multi_start_table = pd.DataFrame(multi_start_rows).T
multi_start_table.index.name = "R"
print(multi_start_table.to_string())
