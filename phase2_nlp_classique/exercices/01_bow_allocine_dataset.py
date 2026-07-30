"""
Exercice 1 - Remplacer le petit corpus par un vrai dataset.

Dataset utilise : tblard/allocine (avis de films en francais).

Objectif :
Reprendre la baseline Bag of Words + regression logistique, mais avec un
vrai corpus beaucoup plus grand que les 20 phrases pedagogiques de dataset.py.

Commande conseillee pour commencer :
    python phase2_nlp_classique/exercices/01_bow_allocine_dataset.py --max-train 100 --max-test 50

Puis augmente progressivement :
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

    print("--- Chargement du dataset Allocine ---")
    X_train, y_train, X_test, y_test = charger_allocine(args.max_train, args.max_test)

    print(f"Exemples train : {len(X_train)}")
    print(f"Exemples test  : {len(X_test)}")
    print("\nExemple d'avis :")
    print(X_train[0][:500].replace("\n", " "))
    print(f"Label : {y_train[0]} ({'positif' if y_train[0] == 1 else 'negatif'})")

    vectorizer = CountVectorizer(max_features=20_000)
    X_train_bow = vectorizer.fit_transform(X_train)
    X_test_bow = vectorizer.transform(X_test)

    print(f"\nTaille du vocabulaire garde : {len(vectorizer.vocabulary_)} mots")
    print(f"Forme de X_train_bow : {X_train_bow.shape}")

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_bow, y_train)

    predictions = model.predict(X_test_bow)
    accuracy = accuracy_score(y_test, predictions)

    print("\n--- Resultats sur Allocine ---")
    print(f"Accuracy : {accuracy:.2%}")
    print("\nRapport de classification :")
    print(classification_report(y_test, predictions, target_names=["negatif", "positif"]))

    mots = vectorizer.get_feature_names_out()
    poids = model.coef_[0]
    indices_tries = poids.argsort()

    print("Mots les plus associes au NEGATIF :")
    for i in indices_tries[:10]:
        print(f"  {mots[i]:20s} poids={poids[i]:.3f}")

    print("\nMots les plus associes au POSITIF :")
    for i in indices_tries[-10:]:
        print(f"  {mots[i]:20s} poids={poids[i]:.3f}")

    print("\nA toi de jouer : augmente --max-train et --max-test, puis compare l'accuracy.")


if __name__ == "__main__":
    main()
