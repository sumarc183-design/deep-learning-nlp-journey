"""Evaluation reproductible du retrieval TF-IDF + FAISS, sans cle API."""

import argparse
import importlib
import json
import sys
from pathlib import Path


PHASE_DIR = Path(__file__).resolve().parent
EXERCISES_DIR = PHASE_DIR / "exercices"
EVAL_DATASET_PATH = PHASE_DIR / "eval_dataset.jsonl"
DEFAULT_OUTPUT_PATH = PHASE_DIR.parent / "reports" / "rag_retrieval_metrics.json"

sys.path.insert(0, str(EXERCISES_DIR))
rag = importlib.import_module("01_rag_sans_cle_api")


def retrieval_metrics(
    retrieved_sources: list[str],
    expected_sources: list[str],
    k: int,
) -> dict[str, float]:
    top_sources = list(dict.fromkeys(retrieved_sources))[:k]
    expected = set(expected_sources)
    hits = expected.intersection(top_sources)

    precision = len(hits) / k if k else 0.0
    recall = len(hits) / len(expected) if expected else 0.0
    first_relevant_rank = next(
        (rank for rank, source in enumerate(top_sources, start=1) if source in expected),
        None,
    )
    reciprocal_rank = 1.0 / first_relevant_rank if first_relevant_rank else 0.0
    return {
        f"precision_at_{k}": round(precision, 4),
        f"recall_at_{k}": round(recall, 4),
        "reciprocal_rank": round(reciprocal_rank, 4),
    }


def load_dataset() -> list[dict]:
    with EVAL_DATASET_PATH.open(encoding="utf-8") as dataset_file:
        return [json.loads(line) for line in dataset_file if line.strip()]


def evaluate(k: int = 3) -> dict:
    details = []
    for example in load_dataset():
        results = rag.rechercher(example["question"], k=k)
        retrieved_sources = [result["source"] for result in results]
        metrics = retrieval_metrics(
            retrieved_sources,
            example["expected_sources"],
            k,
        )
        details.append({
            "question": example["question"],
            "expected_sources": example["expected_sources"],
            "retrieved_sources": retrieved_sources,
            **metrics,
        })

    precision_key = f"precision_at_{k}"
    recall_key = f"recall_at_{k}"
    count = len(details)
    summary = {
        "question_count": count,
        "k": k,
        f"mean_{precision_key}": round(sum(item[precision_key] for item in details) / count, 4),
        f"mean_{recall_key}": round(sum(item[recall_key] for item in details) / count, 4),
        "mrr": round(sum(item["reciprocal_rank"] for item in details) / count, 4),
    }
    return {"summary": summary, "details": details}


def save_metrics_figure(summary: dict, output_path: Path) -> None:
    """Sauvegarde un graphique construit avec les metriques calculees."""
    import matplotlib.pyplot as plt

    k = summary["k"]
    labels = [f"Precision@{k}", f"Recall@{k}", "MRR"]
    values = [
        summary[f"mean_precision_at_{k}"],
        summary[f"mean_recall_at_{k}"],
        summary["mrr"],
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bars = ax.barh(labels, values, color="#2563EB", edgecolor="#1E3A8A")
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Score")
    ax.grid(axis="x", color="#E5E7EB", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.bar_label(bars, labels=[f"{value:.3f}" for value in values], padding=5)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    left = ax.get_position().x0
    fig.suptitle(
        "Metriques de retrieval RAG offline",
        x=left,
        y=0.97,
        ha="left",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        left,
        0.89,
        f"{summary['question_count']} questions annotees, top-k = {k}",
        color="#4B5563",
        fontsize=10,
    )
    fig.savefig(output_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Figure enregistree dans : {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--no-write", action="store_true")
    parser.add_argument("--save-figure", type=Path)
    args = parser.parse_args()

    evaluation = evaluate(k=args.top_k)
    summary = evaluation["summary"]
    print(f"Questions evaluees : {summary['question_count']}")
    print(f"Precision@{args.top_k} moyenne : {summary[f'mean_precision_at_{args.top_k}']:.3f}")
    print(f"Recall@{args.top_k} moyenne : {summary[f'mean_recall_at_{args.top_k}']:.3f}")
    print(f"MRR : {summary['mrr']:.3f}")

    if args.save_figure:
        save_metrics_figure(summary, args.save_figure)

    if not args.no_write:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(evaluation, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Resultats ecrits dans : {args.output}")


if __name__ == "__main__":
    main()
