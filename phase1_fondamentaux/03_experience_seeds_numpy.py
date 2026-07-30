"""Compare la stabilite du reseau XOR sur plusieurs seeds."""

import argparse
import json
from pathlib import Path

import numpy as np


X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
Y = np.array([[0], [1], [1], [0]], dtype=float)
DEFAULT_SEEDS = [1, 7, 21, 42, 99]


def sigmoid(values):
    return 1 / (1 + np.exp(-values))


def binary_cross_entropy(y_true, y_pred):
    clipped = np.clip(y_pred, 1e-8, 1 - 1e-8)
    return float(
        -np.mean(y_true * np.log(clipped) + (1 - y_true) * np.log(1 - clipped))
    )


def train_xor(seed: int, epochs: int = 5000, learning_rate: float = 1.0) -> dict:
    rng = np.random.default_rng(seed)
    w1 = rng.standard_normal((2, 4)) * 0.5
    b1 = np.zeros((1, 4))
    w2 = rng.standard_normal((4, 1)) * 0.5
    b2 = np.zeros((1, 1))

    loss = 0.0
    for _ in range(epochs):
        a1 = sigmoid(X @ w1 + b1)
        predictions = sigmoid(a1 @ w2 + b2)
        loss = binary_cross_entropy(Y, predictions)

        dz2 = predictions - Y
        dw2 = (a1.T @ dz2) / len(X)
        db2 = np.mean(dz2, axis=0, keepdims=True)
        dz1 = (dz2 @ w2.T) * a1 * (1 - a1)
        dw1 = (X.T @ dz1) / len(X)
        db1 = np.mean(dz1, axis=0, keepdims=True)

        w1 -= learning_rate * dw1
        b1 -= learning_rate * db1
        w2 -= learning_rate * dw2
        b2 -= learning_rate * db2

    final_predictions = sigmoid(sigmoid(X @ w1 + b1) @ w2 + b2)
    accuracy = float(np.mean((final_predictions >= 0.5) == Y))
    return {
        "seed": seed,
        "final_loss": round(loss, 6),
        "accuracy": round(accuracy, 4),
    }


def summarize(results: list[dict]) -> dict:
    losses = np.array([result["final_loss"] for result in results])
    accuracies = np.array([result["accuracy"] for result in results])
    return {
        "seed_count": len(results),
        "mean_final_loss": round(float(losses.mean()), 6),
        "std_final_loss": round(float(losses.std()), 6),
        "min_final_loss": round(float(losses.min()), 6),
        "max_final_loss": round(float(losses.max()), 6),
        "mean_accuracy": round(float(accuracies.mean()), 4),
        "successful_runs": int(np.sum(accuracies == 1.0)),
    }


def save_figure(results: list[dict], output_path: Path) -> None:
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [str(result["seed"]) for result in results]
    losses = [result["final_loss"] for result in results]

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bars = ax.bar(labels, losses, color="#2563EB", edgecolor="#1E3A8A")
    ax.set_xlabel("Seed")
    ax.set_ylabel("Loss finale")
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.bar_label(bars, labels=[f"{loss:.4f}" for loss in losses], padding=4)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    left = ax.get_position().x0
    fig.suptitle(
        "Stabilite du reseau XOR selon la seed",
        x=left,
        y=0.97,
        ha="left",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        left,
        0.89,
        "Meme architecture et memes hyperparametres, seule l'initialisation change",
        color="#4B5563",
        fontsize=10,
    )
    fig.savefig(output_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--epochs", type=int, default=5000)
    parser.add_argument("--learning-rate", type=float, default=1.0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--save-figure", type=Path)
    args = parser.parse_args()

    results = [
        train_xor(seed, epochs=args.epochs, learning_rate=args.learning_rate)
        for seed in args.seeds
    ]
    summary = summarize(results)

    print("Seed | Loss finale | Accuracy")
    print("-----|-------------|---------")
    for result in results:
        print(
            f"{result['seed']:4d} | {result['final_loss']:11.6f} | "
            f"{result['accuracy']:.1%}"
        )

    print("\nResume")
    print(f"Loss moyenne       : {summary['mean_final_loss']:.6f}")
    print(f"Ecart-type loss    : {summary['std_final_loss']:.6f}")
    print(f"Accuracy moyenne   : {summary['mean_accuracy']:.1%}")
    print(
        "Convergences 100%  : "
        f"{summary['successful_runs']}/{summary['seed_count']}"
    )

    payload = {
        "configuration": {
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "hidden_units": 4,
        },
        "summary": summary,
        "results": results,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Resultats ecrits dans : {args.output}")

    if args.save_figure:
        save_figure(results, args.save_figure)
        print(f"Figure enregistree dans : {args.save_figure}")


if __name__ == "__main__":
    main()
