"""Utilities for exporting and plotting Hugging Face training history."""

from pathlib import Path


def extract_training_history(log_history: list[dict]) -> list[dict]:
    """Merge training and evaluation logs into one record per epoch."""
    records: dict[float, dict] = {}

    for entry in log_history:
        if "epoch" not in entry:
            continue

        epoch_value = float(entry["epoch"])
        epoch = int(epoch_value) if epoch_value.is_integer() else epoch_value
        record = records.setdefault(epoch_value, {"epoch": epoch})

        if "loss" in entry:
            record["train_loss"] = float(entry["loss"])
        if "eval_loss" in entry:
            record["eval_loss"] = float(entry["eval_loss"])
        if "eval_accuracy" in entry:
            record["eval_accuracy"] = float(entry["eval_accuracy"])
        if "learning_rate" in entry:
            record["learning_rate"] = float(entry["learning_rate"])

    return [records[key] for key in sorted(records)]


def save_training_curve(
    history: list[dict],
    output_path: Path,
    *,
    model_name: str,
    seed: int,
) -> None:
    """Save loss and accuracy curves from normalized epoch records."""
    if not history:
        raise ValueError("Training history is empty")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [record["epoch"] for record in history]

    fig, (loss_ax, accuracy_ax) = plt.subplots(
        2,
        1,
        figsize=(8.2, 6.6),
        sharex=True,
        gridspec_kw={"height_ratios": [2, 1]},
    )

    train_points = [
        (record["epoch"], record["train_loss"])
        for record in history
        if "train_loss" in record
    ]
    eval_points = [
        (record["epoch"], record["eval_loss"])
        for record in history
        if "eval_loss" in record
    ]
    accuracy_points = [
        (record["epoch"], record["eval_accuracy"])
        for record in history
        if "eval_accuracy" in record
    ]

    if train_points:
        loss_ax.plot(*zip(*train_points), marker="o", label="Loss entrainement")
    if eval_points:
        loss_ax.plot(*zip(*eval_points), marker="o", label="Loss validation")
    if accuracy_points:
        accuracy_ax.plot(
            *zip(*accuracy_points),
            marker="o",
            color="#15803D",
            label="Accuracy validation",
        )

    loss_ax.set_ylabel("Loss")
    loss_ax.legend(loc="best")
    loss_ax.grid(alpha=0.25)
    accuracy_ax.set_xlabel("Epoch")
    accuracy_ax.set_ylabel("Accuracy")
    accuracy_ax.set_ylim(-0.02, 1.05)
    tick_stride = max(1, len(epochs) // 10)
    accuracy_ax.set_xticks(epochs[::tick_stride])
    accuracy_ax.grid(alpha=0.25)
    accuracy_ax.legend(loc="best")

    fig.suptitle("Courbes d'apprentissage - CamemBERT", fontsize=16, weight="bold")
    fig.text(
        0.5,
        0.925,
        f"Modele : {model_name} | seed {seed} | {len(history)} epochs journalisees",
        ha="center",
        color="#4B5563",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(output_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
