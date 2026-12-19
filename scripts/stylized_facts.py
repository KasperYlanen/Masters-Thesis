"""
Stylized facts: the daily log returns of Asset 3 on one simulated path over 3 years, for the HMM and the FB-HMM
(kappa = 1) at delta = 1 and 4. Run cell by cell in Positron.
"""

# %% Imports
import numpy as np

from latent_factor_models.parameters import n_days_per_year
from latent_factor_models.processes import simulate_scenario
from latent_factor_models.plotting import MODEL_COLORS, set_thesis_style, show_figure, plot_panel_paths

set_thesis_style()

# %% Figure: Daily Log Returns of Asset 3

n_years, simulation, asset = 3, 1, 3
panels = {
    (rf"$\delta = {delta:g}$", model): np.diff(np.log(simulate_scenario(*scenario, n_years)[0][:, asset - 1, simulation]))
    for delta in [1, 4] for model, scenario in [("HMM", ("hmm", 0, delta)), ("FB-HMM", ("fb_hmm", 1, delta))]
}
largest = max(np.abs(returns).max() for returns in panels.values())

show_figure(
    plot_panel_paths(panels, np.arange(1, n_years * n_days_per_year + 1), "Daily log return",
                     {key: MODEL_COLORS[key[1]] for key in panels}, (-largest, largest), "Daily Log Returns"), 3.6
)
