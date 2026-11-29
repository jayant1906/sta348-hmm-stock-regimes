from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_results import create_plot_figures


def save_all_results(
    *,
    true_states,
    predicted_states,
    simulated_returns,
    classification_accuracy,
    best_log_likelihood,
    state_confusion_matrix,
    true_transition_matrix,
    estimated_transition_matrix,
    estimated_means,
    estimated_variances,
    state_names,
    true_means,
    true_variances,
    results_dir,
    figures_dir,
):
    """Save all simulation CSV files and figures to disk."""
    results_dir = Path(results_dir)
    figures_dir = Path(figures_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    _save_csv_results(
        results_dir=results_dir,
        true_states=true_states,
        predicted_states=predicted_states,
        simulated_returns=simulated_returns,
        classification_accuracy=classification_accuracy,
        best_log_likelihood=best_log_likelihood,
        state_confusion_matrix=state_confusion_matrix,
        true_transition_matrix=true_transition_matrix,
        estimated_transition_matrix=estimated_transition_matrix,
        estimated_means=estimated_means,
        estimated_variances=estimated_variances,
        state_names=state_names,
        true_means=true_means,
        true_variances=true_variances,
    )

    figures = create_plot_figures(
        true_states=true_states,
        predicted_states=predicted_states,
        simulated_returns=simulated_returns,
        state_confusion_matrix=state_confusion_matrix,
        true_transition_matrix=true_transition_matrix,
        estimated_transition_matrix=estimated_transition_matrix,
        state_names=state_names,
    )

    for figure, filename in figures:
        figure.savefig(figures_dir / filename, dpi=150)
        plt.close(figure)


def _save_csv_results(
    *,
    results_dir,
    true_states,
    predicted_states,
    simulated_returns,
    classification_accuracy,
    best_log_likelihood,
    state_confusion_matrix,
    true_transition_matrix,
    estimated_transition_matrix,
    estimated_means,
    estimated_variances,
    state_names,
    true_means,
    true_variances,
):
    results = pd.DataFrame({
        "true_state": true_states,
        "predicted_state": predicted_states,
        "simulated_return": simulated_returns,
    })
    results.to_csv(results_dir / "simulated_results.csv", index=False)

    parameter_results = pd.DataFrame({
        "state": [state_names[state] for state in range(len(state_names))],
        "true_mean": true_means,
        "estimated_mean": estimated_means,
        "true_variance": true_variances,
        "estimated_variance": estimated_variances,
    })
    parameter_results.to_csv(results_dir / "parameter_results.csv", index=False)

    np.savetxt(
        results_dir / "true_transition_matrix.csv",
        true_transition_matrix,
        delimiter=",",
    )
    np.savetxt(
        results_dir / "estimated_transition_matrix.csv",
        estimated_transition_matrix,
        delimiter=",",
    )
    np.savetxt(
        results_dir / "confusion_matrix.csv",
        state_confusion_matrix,
        delimiter=",",
        fmt="%d",
    )

    pd.DataFrame({
        "metric": ["classification_accuracy", "log_likelihood"],
        "value": [classification_accuracy, best_log_likelihood],
    }).to_csv(results_dir / "metrics.csv", index=False)
