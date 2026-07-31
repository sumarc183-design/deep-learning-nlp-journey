"""Compare a BoW/logistic pipeline and a fine-tuned CamemBERT classifier."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from datasets import Dataset, load_dataset
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

from allocine_evaluation import classification_metrics, save_comparison_figure


sys.stdout.reconfigure(encoding="utf-8")

SEED = 42
MODEL_NAME = "camembert-base"


def _select(split, size: int, name: str):
    if size < 1:
        raise ValueError(f"--max-{name} doit etre superieur a zero")
    if size > len(split):
        raise ValueError(
            f"--max-{name}={size} depasse les {len(split)} exemples disponibles"
        )
    return split.shuffle(seed=SEED).select(range(size))


def charger_allocine(max_train: int, max_validation: int, max_test: int):
    """Load deterministic, separate train, validation and test samples."""
    dataset = load_dataset("tblard/allocine")
    train = _select(dataset["train"], max_train, "train")
    validation = _select(dataset["validation"], max_validation, "validation")
    test = _select(dataset["test"], max_test, "test")
    return train, validation, test


def evaluer_pipeline_bow(train, test):
    vectorizer = CountVectorizer(max_features=20_000)
    train_vectors = vectorizer.fit_transform(train["review"])
    test_vectors = vectorizer.transform(test["review"])
    model = LogisticRegression(max_iter=1000, random_state=SEED)
    model.fit(train_vectors, train["label"])
    predictions = model.predict(test_vectors)
    return classification_metrics(test["label"], predictions), len(vectorizer.vocabulary_)


def evaluer_camembert(
    train,
    validation,
    test,
    *,
    epochs: int,
    max_length: int,
    output_dir: Path,
):
    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    def prepare(split):
        prepared = Dataset.from_dict({"text": split["review"], "label": split["label"]})
        return prepared.map(
            lambda batch: tokenizer(
                batch["text"],
                padding="max_length",
                truncation=True,
                max_length=max_length,
            ),
            batched=True,
        )

    train_dataset = prepare(train)
    validation_dataset = prepare(validation)
    test_dataset = prepare(test)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        return {"accuracy": float((predictions == labels).mean())}

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        learning_rate=2e-5,
        eval_strategy="epoch",
        save_strategy="no",
        logging_strategy="epoch",
        report_to="none",
        seed=SEED,
        data_seed=SEED,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    validation_metrics = trainer.evaluate()
    prediction_output = trainer.predict(test_dataset, metric_key_prefix="test")
    predictions = np.argmax(prediction_output.predictions, axis=-1)
    test_metrics = classification_metrics(test["label"], predictions)
    return {
        "validation_accuracy": float(validation_metrics["eval_accuracy"]),
        **test_metrics,
    }


def rounded_metrics(metrics: dict) -> dict:
    return {
        key: [[int(value) for value in row] for row in value]
        if key == "confusion_matrix"
        else round(float(value), 4)
        for key, value in metrics.items()
    }


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compare le pipeline BoW + regression logistique au classifieur "
            "CamemBERT fine-tune sur des splits Allocine distincts."
        )
    )
    parser.add_argument("--max-train", type=int, default=200)
    parser.add_argument("--max-validation", type=int, default=100)
    parser.add_argument("--max-test", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--output-dir", type=Path, default=Path("resultats_finetuning_allocine"))
    parser.add_argument("--metrics-output", type=Path)
    parser.add_argument("--save-figure", type=Path)
    args = parser.parse_args()

    print("--- Chargement du dataset reel Allocine ---")
    train, validation, test = charger_allocine(
        args.max_train,
        args.max_validation,
        args.max_test,
    )
    print(f"Exemples train      : {len(train)}")
    print(f"Exemples validation : {len(validation)}")
    print(f"Exemples test final : {len(test)}")

    print("\n--- Pipeline de reference : BoW + regression logistique ---")
    bow_metrics, vocabulary_size = evaluer_pipeline_bow(train, test)
    print(f"Taille vocabulaire : {vocabulary_size}")
    print(f"Accuracy pipeline BoW + LR : {bow_metrics['accuracy']:.2%}")
    print(f"F1 macro pipeline BoW + LR : {bow_metrics['f1_macro']:.3f}")

    print("\n--- Classifieur Transformer : CamemBERT fine-tune ---")
    camembert_metrics = evaluer_camembert(
        train,
        validation,
        test,
        epochs=args.epochs,
        max_length=args.max_length,
        output_dir=args.output_dir,
    )
    print(f"Accuracy validation CamemBERT : {camembert_metrics['validation_accuracy']:.2%}")
    print(f"Accuracy test CamemBERT       : {camembert_metrics['accuracy']:.2%}")
    print(f"F1 macro test CamemBERT       : {camembert_metrics['f1_macro']:.3f}")

    results = {
        "configuration": {
            "dataset": "tblard/allocine",
            "model": MODEL_NAME,
            "seed": SEED,
            "train_size": len(train),
            "validation_size": len(validation),
            "test_size": len(test),
            "epochs": args.epochs,
            "max_length": args.max_length,
            "vocabulary_size": vocabulary_size,
        },
        "pipelines": {
            "bow_logistic_regression": rounded_metrics(bow_metrics),
            "camembert_classifier": rounded_metrics(camembert_metrics),
        },
    }

    if args.metrics_output:
        args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_output.write_text(
            json.dumps(results, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Metriques ecrites dans : {args.metrics_output}")

    if args.save_figure:
        save_comparison_figure(results, args.save_figure)
        print(f"Figure enregistree dans : {args.save_figure}")


if __name__ == "__main__":
    main()
