"""
Classification metrics of the filter.
"""

import numpy as np

# %% State Recovery

def classification_metrics(classified_states, true_states, n_states):
    """
    Accuracy, recall and precision of each state (as the positive class) per path, each of shape
    (n_states, n_simulations); nan where the denominator is zero.
    """

    state_labels = np.arange(1, n_states + 1)[:, None, None]
    is_classified = classified_states[None] == state_labels
    is_true = true_states[None] == state_labels

    true_positives = (is_classified & is_true).sum(axis=1)
    false_positives = (is_classified & ~is_true).sum(axis=1)
    false_negatives = (~is_classified & is_true).sum(axis=1)
    true_negatives = (~is_classified & ~is_true).sum(axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "Accuracy": (true_positives + true_negatives) / classified_states.shape[0],
            "Recall": true_positives / (true_positives + false_negatives),
            "Precision": true_positives / (true_positives + false_positives)
        }

def detection_delays(classified_states, true_states, state):
    """
    Detection delays (days) of the switches of one path into a state: the days from the switch until the filter first
    classifies the state, within the spell. Spells running at day 0, undetected spells and spells still undetected
    at the end are left out.
    """

    in_state = true_states == state
    signals = classified_states == state
    starts = np.flatnonzero(in_state[1:] & ~in_state[:-1]) + 1
    exits = np.flatnonzero(~in_state[1:] & in_state[:-1]) + 1

    delays = []
    for start in starts:
        later_exits = exits[exits > start]
        end = later_exits[0] if later_exits.size else len(in_state)
        spell_signals = np.flatnonzero(signals[start:end])
        if spell_signals.size:
            delays.append(spell_signals[0])

    return np.array(delays, dtype=float)
