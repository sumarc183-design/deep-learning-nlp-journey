"""Fonctions d'evaluation pour les modeles Transformers."""

from sklearn.metrics import accuracy_score, f1_score


def classification_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    """Calcule des metriques simples pour une classification."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
    }

