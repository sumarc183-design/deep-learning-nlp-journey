"""Evalue l'acceptation et le refus du RAG local, sans cle API."""

import argparse
import importlib
import json
from pathlib import Path
import sys


PHASE_DIR = Path(__file__).resolve().parent
EXERCISES_DIR = PHASE_DIR / "exercices"
IN_SCOPE_PATH = PHASE_DIR / "eval_dataset.jsonl"
OUT_OF_SCOPE_PATH = PHASE_DIR / "refusal_eval_dataset.jsonl"
DEFAULT_OUTPUT_PATH = PHASE_DIR.parent / "reports" / "rag_refusal_metrics.json"
DEFAULT_THRESHOLD = 0.16

sys.path.insert(0, str(EXERCISES_DIR))
rag = importlib.import_module("01_rag_sans_cle_api")


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as dataset_file:
        return [json.loads(line) for line in dataset_file if line.strip()]


def predict_refusal(question: str, threshold: float) -> tuple[bool, float, str]:
    results = rag.rechercher(question, k=3)
    answer = rag.generer_reponse_sans_llm(results, seuil_score=threshold)
    refused = "pas assez d'information" in answer
    top_score = results[0]["score"] if results else 0.0
    top_source = results[0]["source"] if results else ""
    return refused, float(top_score), top_source


def evaluate(threshold: float = DEFAULT_THRESHOLD) -> dict:
    details = []

    for example in load_jsonl(IN_SCOPE_PATH):
        refused, top_score, top_source = predict_refusal(example["question"], threshold)
        details.append({
            "question": example["question"],
            "scope": "in_scope",
            "expected_decision": "accept",
            "predicted_decision": "refuse" if refused else "accept",
            "top_score": round(top_score, 4),
            "top_source": top_source,
            "correct": not refused,
        })

    for example in load_jsonl(OUT_OF_SCOPE_PATH):
        refused, top_score, top_source = predict_refusal(example["question"], threshold)
        details.append({
            "question": example["question"],
            "scope": "out_of_scope",
            "expected_decision": "refuse",
            "predicted_decision": "refuse" if refused else "accept",
            "top_score": round(top_score, 4),
            "top_source": top_source,
            "correct": refused,
        })

    in_scope = [item for item in details if item["scope"] == "in_scope"]
    out_of_scope = [item for item in details if item["scope"] == "out_of_scope"]
    acceptance_rate = sum(item["correct"] for item in in_scope) / len(in_scope)
    refusal_rate = sum(item["correct"] for item in out_of_scope) / len(out_of_scope)
    balanced_accuracy = (acceptance_rate + refusal_rate) / 2

    summary = {
        "threshold": threshold,
        "in_scope_count": len(in_scope),
        "out_of_scope_count": len(out_of_scope),
        "in_scope_acceptance_rate": round(acceptance_rate, 4),
        "out_of_scope_refusal_rate": round(refusal_rate, 4),
        "balanced_accuracy": round(balanced_accuracy, 4),
        "false_refusal_count": sum(not item["correct"] for item in in_scope),
        "false_acceptance_count": sum(not item["correct"] for item in out_of_scope),
    }
    return {"summary": summary, "details": details}


def save_figure(summary: dict, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = ["Acceptation\nvalide", "Refus\nhors corpus", "Balanced\naccuracy"]
    values = [
        summary["in_scope_acceptance_rate"],
        summary["out_of_scope_refusal_rate"],
        summary["balanced_accuracy"],
    ]

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bars = ax.bar(labels, values, color="#2563EB", edgecolor="#1E3A8A")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Taux")
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.bar_label(bars, labels=[f"{value:.3f}" for value in values], padding=4)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    left = ax.get_position().x0
    fig.suptitle(
        "Evaluation du refus RAG",
        x=left,
        y=0.97,
        ha="left",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        left,
        0.89,
        f"Seuil TF-IDF = {summary['threshold']:.2f}",
        color="#4B5563",
        fontsize=10,
    )
    fig.savefig(output_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--save-figure", type=Path)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()

    evaluation = evaluate(threshold=args.threshold)
    summary = evaluation["summary"]
    print(f"Questions dans le corpus : {summary['in_scope_count']}")
    print(f"Questions hors corpus    : {summary['out_of_scope_count']}")
    print(f"Seuil de refus           : {summary['threshold']:.2f}")
    print(f"Acceptation valide       : {summary['in_scope_acceptance_rate']:.3f}")
    print(f"Refus hors corpus        : {summary['out_of_scope_refusal_rate']:.3f}")
    print(f"Balanced accuracy        : {summary['balanced_accuracy']:.3f}")
    print(f"Faux refus               : {summary['false_refusal_count']}")
    print(f"Fausses acceptations     : {summary['false_acceptance_count']}")

    if not args.no_write:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(evaluation, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Resultats ecrits dans : {args.output}")

    if args.save_figure:
        save_figure(summary, args.save_figure)
        print(f"Figure enregistree dans : {args.save_figure}")


if __name__ == "__main__":
    main()
