"""How stable is the CamemBERT gain over BoW + logistic regression on Allocine?

The published comparison (02_comparer_bow_camembert_allocine.py) is one run:
200 training reviews, one seed, 200 test reviews. This study repeats it with
several seeds and two training sizes, on one fixed and larger test sample,
and keeps everything needed to recompute the figures:

- pinned Hugging Face revisions of the dataset and the model;
- the dataset row indices of every training, validation and test example;
- the prediction of both models for every test example;
- a paired bootstrap interval of the accuracy difference for each run.

The first 200 test reviews are the same as in the published comparison
(same shuffle, seed 42). Each seed changes both the training sample and the
training randomness, so the study cannot tell their effects apart. The
bootstrap interval of a run covers the choice of the test reviews only; the
standard deviation between runs covers the sample and the training.

Results of finished runs are kept in reports/allocine_seed_study_runs/ so that
an interrupted study resumes. Each file records its configuration and the
fingerprints of its splits: a file from another configuration is refused.

CPU is enough, but slow: about 15 to 25 minutes per run with 200 training
reviews and 50 to 75 minutes with 1,000 (max_length 128, 3 epochs).
The `seconds` field is wall-clock time: the run with 1,000 reviews and
seed 42 includes a pause of the computer and is not a training time.
Run: python phase3_transformers/exercices/03_allocine_seed_study.py
"""

import argparse
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
from datasets import Dataset, load_dataset
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
import torch
import transformers
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

from allocine_evaluation import (
    classification_metrics,
    load_compatible_run,
    paired_bootstrap_difference,
    rows_fingerprint,
    save_seed_study_figure,
)


sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
DATASET_NAME = "tblard/allocine"
DATASET_REVISION = "a4654f4896408912913a62ace89614879a549287"
MODEL_NAME = "almanach/camembert-base"
MODEL_REVISION = "a75967561c78f2aa81cc41045378d3b4ee25af9e"
SPLIT_SEED = 42
LEARNING_RATE = 2e-5
TRAIN_BATCH_SIZE = 4
# Published study: fewer seeds with 1,000 reviews, as each run is slow on CPU.
PUBLISHED_PLAN = {200: [42, 43, 44, 45, 46], 1000: [42, 43, 44]}


def with_row_index(split):
    return split.add_column("row", list(range(len(split))))


def fixed_sample(split, size: int, seed: int):
    return with_row_index(split).shuffle(seed=seed).select(range(size))


def run_bow(train, test, seed: int) -> np.ndarray:
    vectorizer = CountVectorizer(max_features=20_000)
    model = LogisticRegression(max_iter=1000, random_state=seed)
    model.fit(vectorizer.fit_transform(train["review"]), train["label"])
    return model.predict(vectorizer.transform(test["review"]))


def run_camembert(train, validation, test, *, seed, epochs, max_length, work_dir):
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, revision=MODEL_REVISION, num_labels=2
    )

    def prepare(split):
        prepared = Dataset.from_dict({"text": split["review"], "label": split["label"]})
        return prepared.map(
            lambda batch: tokenizer(
                batch["text"], padding="max_length", truncation=True, max_length=max_length
            ),
            batched=True,
        )

    args = TrainingArguments(
        output_dir=str(work_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=16,
        learning_rate=LEARNING_RATE,
        eval_strategy="no",
        save_strategy="no",
        logging_strategy="no",
        report_to="none",
        seed=seed,
        data_seed=seed,
        disable_tqdm=True,
    )
    trainer = Trainer(model=model, args=args, train_dataset=prepare(train))
    trainer.train()
    validation_logits = trainer.predict(prepare(validation)).predictions
    test_logits = trainer.predict(prepare(test)).predictions
    validation_accuracy = float(
        (np.argmax(validation_logits, axis=-1) == np.asarray(validation["label"])).mean()
    )
    return np.argmax(test_logits, axis=-1), validation_accuracy


def summarise(runs: list[dict]) -> dict:
    summary = {}
    for size in sorted({run["train_size"] for run in runs}):
        selected = [run for run in runs if run["train_size"] == size]
        differences = np.array([run["paired_bootstrap"]["difference"] for run in selected])
        bow = np.array([run["bow_accuracy"] for run in selected])
        camembert = np.array([run["camembert_accuracy"] for run in selected])
        summary[str(size)] = {
            "runs": len(selected),
            "bow_accuracy_mean": round(float(bow.mean()), 4),
            "bow_accuracy_std": round(float(bow.std(ddof=1)), 4) if len(selected) > 1 else None,
            "camembert_accuracy_mean": round(float(camembert.mean()), 4),
            "camembert_accuracy_std": (
                round(float(camembert.std(ddof=1)), 4) if len(selected) > 1 else None
            ),
            "difference_mean": round(float(differences.mean()), 4),
            "difference_std": round(float(differences.std(ddof=1)), 4) if len(selected) > 1 else None,
            "difference_min": round(float(differences.min()), 4),
            "difference_max": round(float(differences.max()), 4),
            "runs_with_ci_above_zero": int(
                sum(run["paired_bootstrap"]["ci95_low"] > 0 for run in selected)
            ),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-sizes", type=int, nargs="+",
                        help="with --seeds: run this grid instead of the published plan")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--max-validation", type=int, default=100)
    parser.add_argument("--max-test", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "reports" / "allocine_seed_study_runs")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "allocine_seed_study.json")
    parser.add_argument("--save-figure", type=Path,
                        default=ROOT / "reports" / "figures" / "allocine_seed_study.png")
    parser.add_argument("--work-dir", type=Path, default=Path("resultats_allocine_seed_study"))
    args = parser.parse_args()
    if (args.train_sizes is None) != (args.seeds is None):
        parser.error("--train-sizes and --seeds go together")
    plan = PUBLISHED_PLAN if args.seeds is None else {s: args.seeds for s in args.train_sizes}

    dataset = load_dataset(DATASET_NAME, revision=DATASET_REVISION)
    validation = fixed_sample(dataset["validation"], args.max_validation, SPLIT_SEED)
    test = fixed_sample(dataset["test"], args.max_test, SPLIT_SEED)
    test_labels = np.asarray(test["label"])
    args.runs_dir.mkdir(parents=True, exist_ok=True)

    common_identity = {
        "dataset": f"{DATASET_NAME}@{DATASET_REVISION}",
        "model": f"{MODEL_NAME}@{MODEL_REVISION}",
        "epochs": args.epochs,
        "max_length": args.max_length,
        "learning_rate": LEARNING_RATE,
        "train_batch_size": TRAIN_BATCH_SIZE,
        "validation_rows_sha256": rows_fingerprint(validation["row"]),
        "test_rows_sha256": rows_fingerprint(test["row"]),
    }

    runs = []  # only the sizes and seeds of the plan, never the rest of the folder
    for size, seeds in plan.items():
        for seed in seeds:
            run_path = args.runs_dir / f"train{size}_seed{seed}.json"
            train = fixed_sample(dataset["train"], size, seed)
            identity = {**common_identity, "train_size": size, "seed": seed,
                        "train_rows_sha256": rows_fingerprint(train["row"])}
            run = load_compatible_run(run_path, identity)
            if run is not None:
                print(f"train={size} seed={seed}: already done")
                runs.append(run)
                continue
            started = time.time()
            bow_predictions = run_bow(train, test, seed)
            camembert_predictions, validation_accuracy = run_camembert(
                train, validation, test,
                seed=seed, epochs=args.epochs, max_length=args.max_length,
                work_dir=args.work_dir,
            )
            run = {
                "train_size": size,
                "seed": seed,
                "identity": identity,
                "train_rows": [int(row) for row in train["row"]],
                "bow_accuracy": round(float((bow_predictions == test_labels).mean()), 4),
                "camembert_accuracy": round(
                    float((camembert_predictions == test_labels).mean()), 4
                ),
                "camembert_validation_accuracy": round(validation_accuracy, 4),
                "bow_metrics_test": classification_metrics(test_labels, bow_predictions),
                "camembert_metrics_test": classification_metrics(
                    test_labels, camembert_predictions
                ),
                "paired_bootstrap": paired_bootstrap_difference(
                    test_labels, bow_predictions, camembert_predictions, seed=seed
                ),
                "first_200_test": {
                    "bow_accuracy": round(float((bow_predictions[:200] == test_labels[:200]).mean()), 4),
                    "camembert_accuracy": round(
                        float((camembert_predictions[:200] == test_labels[:200]).mean()), 4
                    ),
                },
                "bow_predictions": [int(value) for value in bow_predictions],
                "camembert_predictions": [int(value) for value in camembert_predictions],
                "seconds": round(time.time() - started, 1),
            }
            run_path.write_text(json.dumps(run), encoding="utf-8")
            runs.append(run)
            print(
                f"train={size} seed={seed}: BoW {run['bow_accuracy']:.3f} · "
                f"CamemBERT {run['camembert_accuracy']:.3f} · "
                f"difference {run['paired_bootstrap']['difference']:+.3f} "
                f"[{run['paired_bootstrap']['ci95_low']:+.3f}, "
                f"{run['paired_bootstrap']['ci95_high']:+.3f}] · {run['seconds']:.0f} s",
                flush=True,
            )

    report = {
        "configuration": {
            "dataset": DATASET_NAME,
            "dataset_revision": DATASET_REVISION,
            "model": MODEL_NAME,
            "model_revision": MODEL_REVISION,
            "split_seed": SPLIT_SEED,
            "validation_size": len(validation),
            "test_size": len(test),
            "epochs": args.epochs,
            "max_length": args.max_length,
            "learning_rate": LEARNING_RATE,
            "train_batch_size": TRAIN_BATCH_SIZE,
            "seed_changes": "training sample and training randomness",
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
        },
        "test_rows": [int(row) for row in test["row"]],
        "test_labels": [int(value) for value in test_labels],
        "validation_rows": [int(row) for row in validation["row"]],
        "summary_by_train_size": summarise(runs),
        "runs": [
            {key: value for key, value in run.items()
             if key not in ("bow_predictions", "camembert_predictions", "train_rows")}
            for run in runs
        ],
        "predictions_and_rows": f"{args.runs_dir.relative_to(ROOT).as_posix()}/",
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    save_seed_study_figure(report, args.save_figure)
    print(json.dumps(report["summary_by_train_size"], indent=2))


if __name__ == "__main__":
    main()
