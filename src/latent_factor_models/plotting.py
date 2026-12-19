"""
Style of the thesis figures and the figure functions shared by the studies.
"""

import numpy as np
import pandas as pd
import matplotlib as mpl
from mizani.breaks import breaks_extended
from plotnine import *


# %% Style

TEXT_WIDTH = 6.3  # Text width of the thesis in inches

OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#D55E00",
             "#56B4E9", "#CC79A7", "#F0E442", "#000000"]
MODEL_COLORS = {"HMM": OKABE_ITO[0], "FB-HMM": OKABE_ITO[2]}

def set_thesis_style():
    """LaTeX-style math with the Computer Modern font."""

    mpl.rcParams["mathtext.fontset"] = "cm"
    mpl.rcParams["axes.unicode_minus"] = False  # cmr10 has no Unicode minus
    mpl.rcParams["axes.formatter.use_mathtext"] = True

def theme_thesis():
    """Boxed theme of all thesis figures."""

    return (theme_bw()
            + theme(dpi=600,
                    text=element_text(family="cmr10", size=11),
                    plot_title=element_text(size=12),
                    axis_title=element_text(size=11),
                    axis_text=element_text(size=10, color="black"),
                    legend_title=element_text(size=10),
                    legend_text=element_text(size=10),
                    panel_border=element_rect(color="black", fill=None, size=0.8),
                    panel_grid_major=element_line(color="#E5E5E5", size=0.4),
                    panel_grid_minor=element_blank(),
                    axis_ticks=element_line(color="black", size=0.5),
                    axis_ticks_length=-4,
                    legend_position="bottom",
                    legend_key=element_blank()))

def show_figure(p, height):
    """Shows a figure at the text width of the thesis."""

    (p + theme(figure_size=(TEXT_WIDTH, height))).show()

# %% Stylized Facts and State Recovery

def plot_panel_paths(panels, time_grid, y_label, colors, y_limits, title):
    """One path per panel in a grid; panels and colors are keyed by (row label, column label)."""

    time_grid = np.asarray(time_grid, dtype=float)
    row_labels = list(dict.fromkeys(row for row, _ in panels))
    column_labels = list(dict.fromkeys(column for _, column in panels))
    frame = pd.concat([
        pd.DataFrame({"Time": time_grid, "Value": np.asarray(values, dtype=float), "Row": row, "Column": column,
                      "Panel": f"{row} | {column}"})
        for (row, column), values in panels.items()
    ])
    frame["Row"] = pd.Categorical(frame["Row"], categories=row_labels)
    frame["Column"] = pd.Categorical(frame["Column"], categories=column_labels)

    return (ggplot(frame, aes("Time", "Value", color="Panel"))
            + geom_hline(yintercept=0, color="black", size=0.3)
            + geom_line(size=0.3)
            + facet_grid("Row ~ Column", scales="fixed")
            + scale_color_manual(values={f"{row} | {column}": color for (row, column), color in colors.items()})
            + coord_cartesian(ylim=y_limits)
            + labs(x="Day", y=y_label, title=title)
            + theme_thesis()
            + theme(legend_position="none", strip_background=element_blank(), strip_text=element_text(size=10),
                    plot_title=element_text(ha="center")))

def plot_filter_comparison(true_states, filter_probs, time_grid, state, state_name, column_colors, title):
    """
    Filter probability of a state (lines) against the days the true chain is in it (shaded), one panel per
    (row label, column label) key of filter_probs, all on the same true path.
    """

    time_grid = np.asarray(time_grid, dtype=float)
    row_labels = list(dict.fromkeys(row for row, _ in filter_probs))
    column_labels = list(dict.fromkeys(column for _, column in filter_probs))
    line_labels = {column: f"Filter probability, {column}" for column in column_labels}

    def categorical(frame):
        frame["Row"] = pd.Categorical(frame["Row"], categories=row_labels)
        frame["Column"] = pd.Categorical(frame["Column"], categories=column_labels)
        return frame

    probability_frame = categorical(pd.concat([
        pd.DataFrame({"Time": time_grid, "Probability": probs, "Row": row, "Column": column,
                      "Series": line_labels[column]})
        for (row, column), probs in filter_probs.items()
    ]))

    # Spells of the state, from their first day to the first day after them
    in_state = np.asarray(true_states) == state
    starts = np.flatnonzero(in_state & ~np.concatenate([[False], in_state[:-1]]))
    ends = np.minimum(np.flatnonzero(in_state & ~np.concatenate([in_state[1:], [False]])) + 1, time_grid.size - 1)
    spell_frame = categorical(pd.concat([
        pd.DataFrame({"Start": time_grid[starts], "End": time_grid[ends], "Row": row, "Column": column})
        for row, column in filter_probs
    ]))

    return (ggplot()
            + geom_rect(spell_frame, aes(xmin="Start", xmax="End", ymin=0, ymax=1, fill="'shade'"), alpha=0.25)
            + geom_hline(yintercept=0.5, color="black", linetype="dashed", size=0.4)
            + geom_line(probability_frame, aes("Time", "Probability", color="Series"), size=0.4)
            + facet_grid("Row ~ Column")
            + scale_fill_manual(values={"shade": "grey"}, labels=[f"True {state_name}"])
            + scale_color_manual(values={line_labels[c]: column_colors[c] for c in column_labels},
                                 breaks=list(line_labels.values()))
            + scale_y_continuous(limits=(0, 1), breaks=[0, 0.5, 1])
            + labs(x="Day", y=f"Probability of {state_name}", fill="", color="", title=title)
            + theme_thesis()
            + theme(strip_background=element_blank(), strip_text=element_text(size=10)))

# %% Parameter Estimation

def _log_breaks(limits):
    """Breaks of a log axis at 1, 2, 5 (or 1, 1.5, 2, 3, 5, 7) times powers of ten, at least three if possible."""

    lower, upper = limits
    decades = range(int(np.floor(np.log10(lower))), int(np.ceil(np.log10(upper))) + 1)
    for mantissas in [(1, 2, 5), (1, 1.5, 2, 3, 5, 7)]:
        breaks = [m * 10.0 ** d for d in decades for m in mantissas if lower <= m * 10.0 ** d <= upper]
        if len(breaks) >= 3:
            return breaks

    rounded = [float(f"{p:.2g}") for p in np.geomspace(lower, upper, 5)[1:-1]]
    breaks = sorted({r for r in rounded if lower <= r <= upper})
    return breaks if breaks else [float(np.sqrt(lower * upper))]

def plot_parameter_histograms(estimates, true_values, horizons, color, title, subtitle, trim=0.005):
    """
    Histograms of the estimates of each parameter (columns) per horizon (rows), true values dashed. estimates holds
    arrays of shape (n_horizons, n_simulations) per parameter label; the x-axis of a column covers its central
    1 - 2 trim of the estimates.
    """

    horizon_labels = [f"$T = {h:g}$" for h in horizons]
    parameter_labels = list(estimates)

    frames = []
    for parameter in parameter_labels:
        values = np.asarray(estimates[parameter], dtype=float)
        lower, upper = np.nanquantile(values, [trim, 1 - trim])
        for h, horizon_label in enumerate(horizon_labels):
            v = values[h][~np.isnan(values[h])]
            frames.append(pd.DataFrame({"Estimate": v[(v >= lower) & (v <= upper)], "Horizon": horizon_label,
                                        "Parameter": parameter}))
    frame = pd.concat(frames)
    frame["Horizon"] = pd.Categorical(frame["Horizon"], categories=horizon_labels)
    frame["Parameter"] = pd.Categorical(frame["Parameter"], categories=parameter_labels)
    true_frame = pd.DataFrame({
        "Parameter": pd.Categorical(parameter_labels, categories=parameter_labels),
        "Estimate": [float(true_values[parameter]) for parameter in parameter_labels]
    })

    return (ggplot(frame, aes("Estimate"))
            + geom_histogram(bins=40, fill=color, alpha=0.8, size=0)
            + geom_vline(true_frame, aes(xintercept="Estimate"), color="black", linetype="dashed", size=0.5)
            + facet_grid("Horizon ~ Parameter", scales="free")
            + scale_x_continuous(breaks=breaks_extended(n=4))
            + labs(x="Estimate", y="Frequency", title=title, subtitle=subtitle)
            + theme_thesis()
            + theme(strip_background=element_blank(), strip_text=element_text(size=10), panel_spacing_x=0.03,
                    plot_title=element_text(ha="center"), plot_subtitle=element_text(size=11, ha="center")))

def plot_std_against_horizon(stds, horizons, colors, shapes, hollow, title, subtitle):
    """
    Standard deviation of the estimates against the horizon on log-log axes, one panel per parameter and one line per
    series (keys (panel, series) of stds), with a dashed T^(-1/2) reference; hollow points where hollow is True.
    """

    horizons = np.asarray(horizons, dtype=float)
    panel_labels = list(dict.fromkeys(panel for panel, _ in stds))
    series_labels = list(dict.fromkeys(series for _, series in stds))

    frame = pd.concat([
        pd.DataFrame({"Horizon": horizons, "Std": np.asarray(values, dtype=float), "Panel": panel, "Series": series,
                      "Hollow": np.asarray(hollow[(panel, series)], dtype=bool)})
        for (panel, series), values in stds.items()
    ])
    frame["Panel"] = pd.Categorical(frame["Panel"], categories=panel_labels)
    frame["Series"] = pd.Categorical(frame["Series"], categories=series_labels)

    # Reference c T^(-1/2) through the mean of the series at the longest horizon
    reference = pd.concat([
        pd.DataFrame({
            "Horizon": horizons,
            "Std": frame.loc[(frame["Panel"] == panel) & (frame["Horizon"] == horizons[-1]), "Std"].mean()
                   * np.sqrt(horizons[-1] / horizons),
            "Panel": panel
        })
        for panel in panel_labels
    ])
    reference["Panel"] = pd.Categorical(reference["Panel"], categories=panel_labels)

    return (ggplot(frame, aes("Horizon", "Std", color="Series", linetype="Series", shape="Series"))
            + geom_line(reference, aes("Horizon", "Std"), color="#999999", linetype="dashed", size=0.5,
                        inherit_aes=False)
            + geom_line(size=0.6)
            + geom_point(frame[~frame["Hollow"]], aes(fill="Series"), size=2)
            + geom_point(frame[frame["Hollow"]], fill="white", size=2, show_legend=False)
            + facet_wrap("Panel", nrow=1, scales="free_y")
            + scale_x_log10(breaks=list(horizons), labels=[f"{h:g}" for h in horizons], minor_breaks=[])
            + scale_y_log10(breaks=_log_breaks)
            + scale_color_manual(values=colors, breaks=series_labels)
            + scale_fill_manual(values=colors, breaks=series_labels)
            + scale_linetype_manual(values={series: "solid" for series in series_labels}, breaks=series_labels)
            + scale_shape_manual(values=shapes, breaks=series_labels)
            + labs(x="Horizon, $T$ (years)", y="Standard deviation", color="", fill="", linetype="", shape="",
                   title=title, subtitle=subtitle)
            + theme_thesis()
            + theme(strip_background=element_blank(), strip_text=element_text(size=10),
                    plot_title=element_text(ha="center"), plot_subtitle=element_text(size=11, ha="center")))
