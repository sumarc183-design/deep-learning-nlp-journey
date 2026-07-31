"""
Exercice 2 - Comparer unigrams et bigrams.

Probleme :
La representation Bag of Words avec unigrammes encode les mots separement.
Donc "pas bon" contient le mot "bon", qui peut pousser vers positif.

Solution classique :
Ajouter des bigrams, c'est-a-dire des groupes de 2 mots consecutifs.
Le modele peut alors apprendre que "pas bon" est negatif.
"""

import sys

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

sys.stdout.reconfigure(encoding="utf-8")

PHRASES = [
    "ce film est bon",
    "ce film est excellent",
    "ce film est vraiment bon",
    "un film agreable et bien joue",
    "je recommande ce film",
    "ce film est mauvais",
    "ce film est nul",
    "ce film est vraiment mauvais",
    "un film ennuyeux et mal joue",
    "je deconseille ce film",
    "ce film n est pas bon",
    "ce film n est pas excellent",
    "je ne recommande pas ce film",
]

LABELS = [
    1,
    1,
    1,
    1,
    1,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
]

PHRASES_TEST = [
    "ce film est bon",
    "ce film n est pas bon",
    "je recommande ce film",
    "je ne recommande pas ce film",
]


def entrainer_et_afficher(nom, vectorizer):
    X_train = vectorizer.fit_transform(PHRASES)
    X_test = vectorizer.transform(PHRASES_TEST)

    model = LogisticRegression(random_state=42)
    model.fit(X_train, LABELS)
    predictions = model.predict(X_test)
    scores = model.predict_proba(X_test)[:, 1]

    print(f"\n--- {nom} ---")
    print(f"Taille vocabulaire : {len(vectorizer.vocabulary_)}")
    print("Exemples de vocabulaire :")
    print(list(vectorizer.vocabulary_.keys())[:20])

    print("\nPredictions :")
    for phrase, pred, score in zip(PHRASES_TEST, predictions, scores):
        sentiment = "positif" if pred == 1 else "negatif"
        print(f"'{phrase}' -> {sentiment} (score positif: {score:.3f})")


entrainer_et_afficher(
    "Unigrams seulement",
    CountVectorizer(ngram_range=(1, 1)),
)

entrainer_et_afficher(
    "Unigrams + bigrams",
    CountVectorizer(ngram_range=(1, 2)),
)

print(
    "\nA retenir : les bigrams ajoutent des expressions comme 'pas bon' "
    "ou 'ne recommande', ce qui aide le modele a mieux gerer la negation."
)
