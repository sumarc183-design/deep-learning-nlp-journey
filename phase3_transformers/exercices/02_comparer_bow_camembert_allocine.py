"""
Exercice 2 - Comparer Bag of Words et CamemBERT sur Allocine.

Objectif roadmap :
Comparer un modele classique de la Phase 2 avec un Transformer fine-tune.

Attention :
CamemBERT est beaucoup plus lourd que la regression logistique. Commence avec
peu d'exemples, puis augmente progressivement si ta machine suit.
"""

import argparse
import sys

import numpy as np
from datasets import Dataset, load_dataset
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

sys.stdout.reconfigure(encoding="utf-8")

SEED = 42


def charger_allocine(max_train, max_test):
    dataset = load_dataset("tblard/allocine")
    train = dataset["train"].shuffle(seed=SEED).select(range(max_train))
    test = dataset["test"].shuffle(seed=SEED).select(range(max_test))
    return train["review"], train["label"], test["review"], test["label"]


def evaluer_bow(X_train, y_train, X_test, y_test):
    vectorizer = CountVectorizer(max_features=20_000)
    X_train_bow = vectorizer.fit_transform(X_train)
    X_test_bow = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000, random_state=SEED)
    model.fit(X_train_bow, y_train)

    predictions = model.predict(X_test_bow)
    return accuracy_score(y_test, predictions), len(vectorizer.vocabulary_)


def evaluer_camembert(X_train, y_train, X_test, y_test, epochs):
    set_seed(SEED)
    nom_modele = "camembert-base"
    tokenizer = AutoTokenizer.from_pretrained(nom_modele)
    model = AutoModelForSequenceClassification.from_pretrained(nom_modele, num_labels=2)

    train_dataset = Dataset.from_dict({"text": X_train, "label": y_train})
    test_dataset = Dataset.from_dict({"text": X_test, "label": y_test})

    def tokenize(batch):
        return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=128)

    train_dataset = train_dataset.map(tokenize, batched=True)
    test_dataset = test_dataset.map(tokenize, batched=True)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        return {"accuracy": (predictions == labels).mean()}

    training_args = TrainingArguments(
        output_dir="./resultats_finetuning_allocine",
        num_train_epochs=epochs,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        learning_rate=2e-5,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=10,
        report_to="none",
        seed=SEED,
        data_seed=SEED,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    resultats = trainer.evaluate()
    return resultats["eval_accuracy"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-train", type=int, default=100)
    parser.add_argument("--max-test", type=int, default=50)
    # 1 epoch laisse la tete de classification (neuve) bloquee sous le hasard,
    # meme bug que dans phase3_transformers/src/02_fine_tuning_camembert.py
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument(
        "--skip-camembert",
        action="store_true",
        help="Lance seulement la baseline Bag of Words.",
    )
    args = parser.parse_args()

    print("--- Chargement du dataset Allocine ---")
    X_train, y_train, X_test, y_test = charger_allocine(args.max_train, args.max_test)
    print(f"Exemples train : {len(X_train)}")
    print(f"Exemples test  : {len(X_test)}")

    print("\n--- Baseline Phase 2 : Bag of Words + Logistic Regression ---")
    bow_accuracy, vocab_size = evaluer_bow(X_train, y_train, X_test, y_test)
    print(f"Taille vocabulaire : {vocab_size}")
    print(f"Accuracy BoW       : {bow_accuracy:.2%}")

    if args.skip_camembert:
        print("\nCamemBERT ignore avec --skip-camembert.")
        return

    print("\n--- Transformer Phase 3 : fine-tuning CamemBERT ---")
    camembert_accuracy = evaluer_camembert(X_train, y_train, X_test, y_test, args.epochs)
    print(f"Accuracy CamemBERT : {camembert_accuracy:.2%}")

    print("\n--- Comparaison ---")
    print(f"Bag of Words : {bow_accuracy:.2%}")
    print(f"CamemBERT    : {camembert_accuracy:.2%}")

    print(
        "\nA retenir : CamemBERT comprend mieux la langue, mais il est beaucoup "
        "plus lourd. Sur peu de donnees et peu d'epochs, une baseline simple "
        "peut parfois rester tres competitive."
    )


if __name__ == "__main__":
    main()
