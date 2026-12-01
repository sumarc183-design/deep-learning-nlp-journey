"""
Exercise 2 - Compare unigrams and bigrams.

Problem:
The Bag of Words representation with unigrams encodes words separately.
So "pas bon" (not good) contains the word "bon" (good), which can push
towards positive.

Classic solution:
Add bigrams, i.e. groups of 2 consecutive words.
The model can then learn that "pas bon" is negative.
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
    print(f"Vocabulary size: {len(vectorizer.vocabulary_)}")
    print("Vocabulary examples:")
    print(list(vectorizer.vocabulary_.keys())[:20])

    print("\nPredictions:")
    for phrase, pred, score in zip(PHRASES_TEST, predictions, scores):
        sentiment = "positive" if pred == 1 else "negative"
        print(f"'{phrase}' -> {sentiment} (positive score: {score:.3f})")


entrainer_et_afficher(
    "Unigrams seulement",
    CountVectorizer(ngram_range=(1, 1)),
)

entrainer_et_afficher(
    "Unigrams + bigrams",
    CountVectorizer(ngram_range=(1, 2)),
)

print(
    "\nKey takeaway: bigrams add expressions such as 'pas bon' (not good) "
    "or 'ne recommande' (do not recommend), which helps the model handle negation better."
)
