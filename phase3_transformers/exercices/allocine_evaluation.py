"""Metrics and reporting for the Allocine classification-pipeline comparison."""

from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def classification_metrics(labels, predictions) -> dict:
    """Return balanced binary-classification metrics and a confusion matrix."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        average="macro",
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }


def save_comparison_figure(results: dict, output_path: Path) -> None:
    """Plot model metrics and the CamemBERT confusion matrix."""
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metric_names = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    labels = ["Accuracy", "Precision", "Recall", "F1"]
    bow_values = [
        results["pipelines"]["bow_logistic_regression"][name]
        for name in metric_names
    ]
    camembert_values = [
        results["pipelines"]["camembert_classifier"][name]
        for name in metric_names
    ]
    matrix = np.asarray(
        results["pipelines"]["camembert_classifier"]["confusion_matrix"]
    )

    fig, (metrics_ax, matrix_ax) = plt.subplots(1, 2, figsize=(10.5, 4.8))
    positions = np.arange(len(labels))
    width = 0.36
    metrics_ax.bar(
        positions - width / 2,
        bow_values,
        width,
        label="BoW + regression logistique",
    )
    metrics_ax.bar(
        positions + width / 2,
        camembert_values,
        width,
        label="Classifieur CamemBERT fine-tune",
        color="#15803D",
    )
    metrics_ax.set_xticks(positions, labels)
    metrics_ax.set_ylim(0, 1.05)
    metrics_ax.set_ylabel("Score")
    metrics_ax.set_title("Metriques sur le test final")
    metrics_ax.grid(axis="y", alpha=0.25)
    metrics_ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        frameon=False,
    )

    image = matrix_ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, int(matrix.max())))
    fig.colorbar(image, ax=matrix_ax, fraction=0.046, pad=0.04)
    matrix_ax.set_xticks([0, 1], labels=["Negatif", "Positif"])
    matrix_ax.set_yticks([0, 1], labels=["Negatif", "Positif"])
    matrix_ax.set_xlabel("Classe predite")
    matrix_ax.set_ylabel("Classe reelle")
    matrix_ax.set_title("Classifieur CamemBERT")
    for row in range(2):
        for column in range(2):
            value = int(matrix[row, column])
            color = "white" if value > matrix.max() / 2 else "#111827"
            matrix_ax.text(column, row, str(value), ha="center", va="center", color=color)

    config = results["configuration"]
    fig.suptitle(
        "Comparaison de pipelines sur le dataset reel Allocine",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.5,
        0.91,
        (
            f"Train {config['train_size']} | validation {config['validation_size']} "
            f"| test {config['test_size']} | seed {config['seed']}"
        ),
        ha="center",
        color="#4B5563",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    fig.savefig(output_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
