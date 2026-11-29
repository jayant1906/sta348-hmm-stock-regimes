import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def create_plot_figures(
    true_states,
    predicted_states,
    simulated_returns,
    state_confusion_matrix,
    true_transition_matrix,
    estimated_transition_matrix,
    state_names,
):
    """Create simulation figures without saving them to disk."""
    num_states = len(state_names)
    time = np.arange(len(simulated_returns))
    colors = ["tab:green", "tab:red", "tab:gray"]
    labels = list(state_names.values())
    figures = []

    figure = plt.figure(figsize=(12, 4))
    for state in range(num_states):
        mask = true_states == state
        plt.scatter(time[mask], simulated_returns[mask], s=8,
                    color=colors[state], label=state_names[state])
    plt.xlabel("Observation")
    plt.ylabel("Return")
    plt.legend()
    figure.suptitle("Simulated Returns by True Regime")
    figures.append((figure, "returns_by_true_regime.png"))

    figure = plt.figure(figsize=(12, 4))
    for state in range(num_states):
        mask = predicted_states == state
        plt.scatter(time[mask], simulated_returns[mask], s=8,
                    color=colors[state], label=state_names[state])
    plt.xlabel("Observation")
    plt.ylabel("Return")
    plt.legend()
    figure.suptitle("Simulated Returns by Predicted Regime")
    figures.append((figure, "returns_by_predicted_regime.png"))

    figure = plt.figure(figsize=(12, 3))
    plt.step(time, true_states, where="post", label="True", linewidth=1)
    plt.step(time, predicted_states, where="post", label="Predicted",
             linewidth=1, alpha=0.8)
    plt.yticks(range(num_states), labels)
    plt.xlabel("Observation")
    plt.ylabel("Regime")
    plt.legend()
    figure.suptitle("True vs. Predicted Regimes")
    figures.append((figure, "true_vs_predicted_states.png"))

    figure = plt.figure(figsize=(5, 4))
    plt.imshow(state_confusion_matrix, cmap="Blues")
    plt.colorbar(label="Count")
    plt.xticks(range(num_states), labels)
    plt.yticks(range(num_states), labels)
    plt.xlabel("Predicted regime")
    plt.ylabel("True regime")
    for row in range(num_states):
        for column in range(num_states):
            plt.text(column, row, state_confusion_matrix[row, column],
                     ha="center", va="center")
    figure.suptitle("Confusion Matrix")
    figures.append((figure, "confusion_matrix.png"))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for axis, matrix, title in zip(
        axes,
        [true_transition_matrix, estimated_transition_matrix],
        ["True Transition Matrix", "Estimated Transition Matrix"],
    ):
        image = axis.imshow(matrix, cmap="viridis", vmin=0, vmax=1)
        axis.set_title(title)
        axis.set_xticks(range(num_states), labels)
        axis.set_yticks(range(num_states), labels)
        for row in range(num_states):
            for column in range(num_states):
                axis.text(column, row, f"{matrix[row, column]:.2f}",
                          ha="center", va="center", color="white")
    fig.colorbar(image, ax=axes, label="Probability")
    figures.append((fig, "transition_matrices.png"))

    for figure, _ in figures:
        if figure is not fig:
            figure.tight_layout()

    return figures
