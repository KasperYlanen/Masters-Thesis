"""
State recovery: simulates 3 years of every scenario, runs the filter with the true parameters and classifies each
day by the most likely state. Prints the accuracy (against always predicting the stationary most likely state), the
recall and precision of each state, the number of paths where they are undefined, and the detection delays; each as
the mean over paths with 2.5% and 97.5% percentiles. The figure compares the filter of the HMM and the FB-HMM
(kappa = 1) with the true state on one path at delta = 1 and 4. Run cell by cell in Positron.
"""

# %% Imports
import numpy as np
import pandas as pd

from latent_factor_models.parameters import (
    n_days_per_year, n_states, n_simulations, state_names, initial_state_probs, scenarios, scenario_name
)
from latent_factor_models.processes import simulate_scenario
from latent_factor_models.evaluation import classification_metrics, detection_delays
from latent_factor_models.plotting import MODEL_COLORS, set_thesis_style, show_figure, plot_filter_comparison

set_thesis_style()

# %% Simulation and Filter

n_years = 3
all_scenarios = [(model, kappa, delta) for model in ["hmm", "fb_hmm"] for kappa, delta in scenarios(model)]

states, filter_probs = {}, {}
for scenario in all_scenarios:
    _, states[scenario], filter_probs[scenario] = simulate_scenario(*scenario, n_years)

# Classified states on days 1, ..., n_steps (day 0 has no observations)
classified = {scenario: probs.argmax(axis=1) + 1 for scenario, probs in filter_probs.items()}
metrics = {s: classification_metrics(classified[s][1:], states[s][1:], n_states) for s in all_scenarios}
benchmark_state = initial_state_probs.argmax() + 1
benchmark_metrics = {s: classification_metrics(np.full_like(states[s][1:], benchmark_state), states[s][1:], n_states)
                     for s in all_scenarios}

def summary(values, unit="%"):
    """Mean over the paths where defined, with 2.5% and 97.5% percentiles."""

    scale = 100 if unit == "%" else 1
    return {f"Mean ({unit})": scale * np.nanmean(values),
            f"2.5% ({unit})": scale * np.nanpercentile(values, 2.5),
            f"97.5% ({unit})": scale * np.nanpercentile(values, 97.5)}

def table(rows):
    """Table with one row per scenario and two-level columns."""

    frame = pd.DataFrame({scenario_name(*s): rows(s) for s in all_scenarios}).T
    frame.columns = pd.MultiIndex.from_tuples(frame.columns)
    return frame.round(1)

# %% Accuracy

print(table(lambda s: {
    (name, statistic): value
    for name, values in [("Accuracy", metrics[s]["Accuracy"][0]), ("Benchmark accuracy", benchmark_metrics[s]["Accuracy"][0])]
    for statistic, value in summary(values).items()
}).to_string())

# %% Recall and Precision

# Undefined values (0/0) are left out: the recall on paths that never visit the state, the precision on paths where
# the state is never classified
print(table(lambda s: {
    (f"{metric}, {state_name}", statistic): value
    for metric in ["Recall", "Precision"] for j, state_name in enumerate(state_names)
    for statistic, value in summary(metrics[s][metric][j]).items()
}).to_string())

# Number of paths where the recall or precision is undefined
print(pd.DataFrame({
    scenario_name(*s): {f"{metric}, {state_name}": int(np.isnan(metrics[s][metric][j]).sum())
                        for metric in ["Recall", "Precision"] for j, state_name in enumerate(state_names)}
    for s in all_scenarios
}).T.to_string())

# %% Detection Delay

def path_mean_delays(scenario, state):
    """Mean detection delay (days) of each path for switches into a state; nan on paths with no detected switch."""

    mean_delays = np.full(n_simulations, np.nan)
    for p in range(n_simulations):
        delays = detection_delays(classified[scenario][:, p], states[scenario][:, p], state)
        if delays.size:
            mean_delays[p] = delays.mean()
    return mean_delays

def detection_row(scenario):
    row = {}
    for j, state_name in enumerate(state_names):
        mean_delays = path_mean_delays(scenario, j + 1)
        row |= {(f"Delay, {state_name}", statistic): value for statistic, value in summary(mean_delays, "days").items()}
        row[(f"Delay, {state_name}", "Undefined (paths)")] = int(np.isnan(mean_delays).sum())
    return row

print(table(detection_row).to_string())

# %% Figure: Filter against the True State

simulation = 1
illustration_probs = {
    (rf"$\delta = {delta:g}$", column): filter_probs[(model, kappa, delta)][:, 0, simulation]
    for delta in [1, 4] for model, kappa, column in [("hmm", 0, "HMM"), ("fb_hmm", 1, "FB-HMM")]
}

show_figure(
    plot_filter_comparison(
        states[("hmm", 0, 1)][:, simulation], illustration_probs, np.arange(n_years * n_days_per_year + 1), state=1,
        state_name=state_names[0], column_colors=MODEL_COLORS,
        title=f"Filter Probability of {state_names[0]} against the True State"
    ), 3.6
)
