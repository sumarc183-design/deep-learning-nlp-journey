"""
Exercise 1 - Replace the small corpus with a real dataset.

Dataset used: tblard/allocine (film reviews in French).

Goal:
Take the Bag of Words + logistic regression pipeline again, but with a real
corpus much larger than the 20 teaching sentences of dataset.py.

Suggested command to start with:
    python phase2_nlp_classique/exercices/01_bow_allocine_dataset.py --max-train 100 --max-test 50

Then increase progressively:
    python phase2_nlp_classique/exercices/01_bow_allocine_dataset.py --max-train 5000 --max-test 1000
"""

import argparse
import sys

from datasets import load_dataset
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

sys.stdout.reconfigure(encoding="utf-8")


def charger_allocine(max_train, max_test):
    dataset = load_dataset("tblard/allocine")

    train = dataset["train"].shuffle(seed=42).select(range(max_train))
    test = dataset["test"].shuffle(seed=42).select(range(max_test))

    X_train = train["review"]
    y_train = train["label"]
    X_test = test["review"]
    y_test = test["label"]

    return X_train, y_train, X_test, y_test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-train", type=int, default=5000)
    parser.add_argument("--max-test", type=int, default=1000)
    args = parser.parse_args()

    print("--- Loading the Allocine dataset ---")
    X_train, y_train, X_test, y_test = charger_allocine(args.max_train, args.max_test)

    print(f"Train examples: {len(X_train)}")
    print(f"Test examples : {len(X_test)}")
    print("\nSample review:")
    print(X_train[0][:500].replace("\n", " "))
    print(f"Label: {y_train[0]} ({'positive' if y_train[0] == 1 else 'negative'})")

    vectorizer = CountVectorizer(max_features=20_000)
    X_train_bow = vectorizer.fit_transform(X_train)
    X_test_bow = vectorizer.transform(X_test)

    print(f"\nVocabulary size kept: {len(vectorizer.vocabulary_)} words")
    print(f"X_train_bow shape: {X_train_bow.shape}")

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_bow, y_train)

    predictions = model.predict(X_test_bow)
    accuracy = accuracy_score(y_test, predictions)

    print("\n--- Results on Allocine ---")
    print(f"Accuracy: {accuracy:.2%}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, target_names=["negative", "positive"]))

    mots = vectorizer.get_feature_names_out()
    poids = model.coef_[0]
    indices_tries = poids.argsort()

    print("Words most associated with NEGATIVE:")
    for i in indices_tries[:10]:
        print(f"  {mots[i]:20s} weight={poids[i]:.3f}")

    print("\nWords most associated with POSITIVE:")
    for i in indices_tries[-10:]:
        print(f"  {mots[i]:20s} weight={poids[i]:.3f}")

    print("\nYour turn: increase --max-train and --max-test, then compare the accuracy.")


if __name__ == "__main__":
    main()
