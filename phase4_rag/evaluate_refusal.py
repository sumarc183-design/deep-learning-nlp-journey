"""Evaluates acceptance and refusal of the local RAG, without an API key.

Four question sets, all in French:

- eval_dataset.jsonl: 24 answerable questions (expected: accept);
- refusal_eval_dataset.jsonl: 10 questions far from the corpus (refuse);
- hard_refusal_dataset.jsonl: 42 harder questions, split in two halves:
  near-scope questions that the corpus cannot answer ("how many parameters
  does CamemBERT have?"), paraphrases of answerable questions, and questions
  that need two sources;
- fresh_refusal_dataset.jsonl: 36 questions of the same three kinds, written
  on 7 December 2026 from the corpus alone and frozen before the engine was
  run on them. They are only measured: no rule may be adjusted on them.

The first two sets and the calibration half of the hard set choose the
minimum coverage of the support check. The test half is only measured.
Rule fixed in advance: the highest coverage that keeps at least 90% of the
answerable calibration questions accepted, so that the demo does not refuse
valid questions too often.

Caveat: the list of generic question words in local_rag.py was written
while reading the missing terms of the whole hard set, test half included.
The test figures are therefore indicative, on 21 questions; the fresh set was
written afterwards, by an author who knew the rules of the engine.
"""

import argparse
import json
from pathlib import Path
import sys


PHASE_DIR = Path(__file__).resolve().parent
IN_SCOPE_PATH = PHASE_DIR / "eval_dataset.jsonl"
OUT_OF_SCOPE_PATH = PHASE_DIR / "refusal_eval_dataset.jsonl"
HARD_PATH = PHASE_DIR / "hard_refusal_dataset.jsonl"
FRESH_PATH = PHASE_DIR / "fresh_refusal_dataset.jsonl"
DEFAULT_OUTPUT_PATH = PHASE_DIR.parent / "reports" / "rag_refusal_metrics.json"
DEFAULT_THRESHOLD = 0.16
MIN_CALIBRATION_ACCEPTANCE = 0.90
COVERAGE_GRID = [round(step / 20, 2) for step in range(0, 21)]

sys.path.insert(0, str(PHASE_DIR.parent))
from phase4_rag.src.lexical import environment
from phase4_rag.src.local_rag import DEFAULT_MIN_COVERAGE, build_default_rag


rag = build_default_rag()


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as dataset_file:
        return [json.loads(line) for line in dataset_file if line.strip()]


def load_questions() -> list[dict]:
    """All questions with their expected decision, category and split."""
    questions = [
        {**example, "expected": "accept", "category": "in_scope", "split": "calibration"}
        for example in load_jsonl(IN_SCOPE_PATH)
    ]
    questions += [
        {**example, "expected": "refuse", "category": "out_of_scope", "split": "calibration"}
        for example in load_jsonl(OUT_OF_SCOPE_PATH)
    ]
    questions += load_jsonl(HARD_PATH)
    questions += load_jsonl(FRESH_PATH)
    return questions


def decide(example: dict, threshold: float, min_coverage: float) -> dict:
    response = rag.repondre(
        example["question"], k=3, seuil_score=threshold, min_coverage=min_coverage
    )
    accepted = not response["refused"]
    expected_sources = example.get("expected_sources", [])
    return {
        "question": example["question"],
        "category": example["category"],
        "split": example["split"],
        "expected_decision": example["expected"],
        "predicted_decision": "accept" if accepted else "refuse",
        "status": response["status"],
        "top_score": round(response["best_score"], 4),
        "top_source": response["documents"][0]["source"] if response["documents"] else "",
        "coverage": response["coverage"],
        "missing_terms": response["missing_terms"],
        "used_sources": response["used_sources"],
        "correct": accepted == (example["expected"] == "accept"),
        # For accepted answerable questions: every expected source is among
        # the sources the answer is built from.
        "sources_supported": (
            all(source in response["used_sources"] for source in expected_sources)
            if accepted and expected_sources else None
        ),
    }


def rates(details: list[dict]) -> dict:
    answerable = [item for item in details if item["expected_decision"] == "accept"]
    unanswerable = [item for item in details if item["expected_decision"] == "refuse"]
    acceptance = sum(item["correct"] for item in answerable) / len(answerable) if answerable else None
    refusal = sum(item["correct"] for item in unanswerable) / len(unanswerable) if unanswerable else None
    known = [value for value in (acceptance, refusal) if value is not None]
    supported = [item["sources_supported"] for item in answerable if item["sources_supported"] is not None]
    return {
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "acceptance_rate": None if acceptance is None else round(acceptance, 4),
        "refusal_rate": None if refusal is None else round(refusal, 4),
        "balanced_accuracy": round(sum(known) / len(known), 4) if known else None,
        "accepted_with_all_expected_sources": f"{sum(supported)}/{len(supported)}",
    }


def calibrate_min_coverage(questions: list[dict], threshold: float) -> tuple[float, list[dict]]:
    """Highest coverage keeping the calibration acceptance at 90% or more."""
    calibration = [example for example in questions if example["split"] == "calibration"]
    curve = []
    for coverage in COVERAGE_GRID:
        summary = rates([decide(example, threshold, coverage) for example in calibration])
        curve.append({"min_coverage": coverage, **summary})
    eligible = [
        point["min_coverage"] for point in curve
        if point["acceptance_rate"] >= MIN_CALIBRATION_ACCEPTANCE
    ]
    return max(eligible), curve


def evaluate(threshold: float = DEFAULT_THRESHOLD, min_coverage: float | None = None) -> dict:
    questions = load_questions()
    chosen, curve = calibrate_min_coverage(questions, threshold)
    if min_coverage is None:
        min_coverage = chosen
    details = [decide(example, threshold, min_coverage) for example in questions]

    original = [item for item in details if item["category"] in ("in_scope", "out_of_scope")]
    in_scope = [item for item in original if item["category"] == "in_scope"]
    out_of_scope = [item for item in original if item["category"] == "out_of_scope"]
    acceptance_rate = sum(item["correct"] for item in in_scope) / len(in_scope)
    refusal_rate = sum(item["correct"] for item in out_of_scope) / len(out_of_scope)

    summary = {
        "threshold": threshold,
        "min_coverage": min_coverage,
        "calibrated_min_coverage": chosen,
        "in_scope_count": len(in_scope),
        "out_of_scope_count": len(out_of_scope),
        "in_scope_acceptance_rate": round(acceptance_rate, 4),
        "out_of_scope_refusal_rate": round(refusal_rate, 4),
        "balanced_accuracy": round((acceptance_rate + refusal_rate) / 2, 4),
        "false_refusal_count": sum(not item["correct"] for item in in_scope),
        "false_acceptance_count": sum(not item["correct"] for item in out_of_scope),
    }
    hard = [item for item in details if item["category"] not in ("in_scope", "out_of_scope")]
    by_split = {
        split: rates([item for item in details if item["split"] == split])
        for split in ("calibration", "test", "fresh")
    }
    by_category = {
        f"{split}/{category}": rates([
            item for item in hard if item["split"] == split and item["category"] == category
        ])
        for split in ("calibration", "test", "fresh")
        for category in ("near_scope_unanswerable", "paraphrase", "multi_source")
    }
    without_support_check = {
        split: rates([decide(example, threshold, 0.0)
                      for example in questions if example["split"] == split])
        for split in ("test", "fresh")
    }
    return {
        "summary": summary,
        "environment": environment(),
        "hard_questions": {
            "selection_rule": (
                "highest min_coverage with calibration acceptance >= "
                f"{MIN_CALIBRATION_ACCEPTANCE:.2f}"
            ),
            "by_split": by_split,
            "by_category": by_category,
            "test_without_support_check": without_support_check["test"],
            "fresh_without_support_check": without_support_check["fresh"],
            "calibration_curve": curve,
            "caveat": (
                "The generic question words were chosen while reading the "
                "missing terms of the whole hard set; test figures are indicative."
            ),
        },
        "details": details,
    }


def save_figure(evaluation: dict, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    summary = evaluation["summary"]
    test = evaluation["hard_questions"]["by_split"]["test"]
    before = evaluation["hard_questions"]["test_without_support_check"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [
        "Original set\nacceptance",
        "Original set\nrefusal",
        "Hard test\nacceptance",
        "Hard test\nrefusal",
    ]
    values = [
        summary["in_scope_acceptance_rate"],
        summary["out_of_scope_refusal_rate"],
        test["acceptance_rate"],
        test["refusal_rate"],
    ]
    baseline = [None, None, before["acceptance_rate"], before["refusal_rate"]]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.bar(labels, values, color="#2563EB", edgecolor="#1E3A8A", label="With support check")
    for position, value in enumerate(baseline):
        if value is not None:
            ax.hlines(value, position - 0.4, position + 0.4, colors="#B45309",
                      linestyles="--", linewidth=2,
                      label="Score threshold only" if position == 2 else None)
            ax.annotate(f"before: {value:.2f}", (position + 0.4, value),
                        xytext=(4, 4), textcoords="offset points",
                        color="#B45309", fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Rate")
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.bar_label(bars, labels=[f"{value:.2f}" for value in values], padding=4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    left = ax.get_position().x0
    fig.suptitle("RAG refusal evaluation", x=left, y=0.97, ha="left", fontsize=16, weight="bold")
    fig.text(
        left,
        0.89,
        f"TF-IDF threshold {summary['threshold']:.2f} · minimum coverage "
        f"{summary['min_coverage']:.2f} · hard test: {test['answerable_count']} answerable, "
        f"{test['unanswerable_count']} near-scope without answer",
        color="#4B5563",
        fontsize=10,
    )
    fig.savefig(output_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--min-coverage", type=float)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--save-figure", type=Path)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()

    evaluation = evaluate(threshold=args.threshold, min_coverage=args.min_coverage)
    summary = evaluation["summary"]
    hard = evaluation["hard_questions"]
    print(f"Refusal threshold            : {summary['threshold']:.2f}")
    print(f"Minimum coverage (calibrated): {summary['calibrated_min_coverage']:.2f}"
          f" (engine default {DEFAULT_MIN_COVERAGE:.2f})")
    print(f"Original set acceptance      : {summary['in_scope_acceptance_rate']:.3f}"
          f" ({summary['in_scope_count']} questions)")
    print(f"Original set refusal         : {summary['out_of_scope_refusal_rate']:.3f}"
          f" ({summary['out_of_scope_count']} questions)")
    for split, label in (("calibration", "Calibration (all sets)"), ("test", "Hard test half"), ("fresh", "Fresh set")):
        values = hard["by_split"][split]
        print(f"{label:<29}: acceptance {values['acceptance_rate']:.3f}"
              f" · refusal {values['refusal_rate']:.3f}")
    before = hard["test_without_support_check"]
    print(f"Hard test, score only        : acceptance {before['acceptance_rate']:.3f}"
          f" · refusal {before['refusal_rate']:.3f}")

    if not args.no_write:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(evaluation, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Results written to: {args.output}")

    if args.save_figure:
        save_figure(evaluation, args.save_figure)
        print(f"Figure saved to: {args.save_figure}")


if __name__ == "__main__":
    main()
