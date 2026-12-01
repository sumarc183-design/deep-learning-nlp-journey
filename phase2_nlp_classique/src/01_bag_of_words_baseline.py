"""
PHASE 2 - Step 1: "Bag of words" baseline + logistic regression
======================================================================

Before bringing out the heavy artillery (embeddings, LSTM), we set a simple
BASELINE. It is a golden rule in data science: always start with the
simplest possible pipeline, to have a point of comparison.
Here, BoW is the representation and logistic regression is the model.
If your LSTM classifier does not do better than this baseline, it is worth
asking why before going further.

Bag of words (BoW) = each sentence is represented by a vector that only
counts the presence/frequency of each word, WITHOUT taking order or meaning
into account. It is crude but often surprisingly effective.
"""

import sys

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from dataset import PHRASES, LABELS, PHRASES_TEST, LABELS_TEST

# Force UTF-8 output: avoids a crash on the Windows console (cp1252)
# because of the ✓/✗ symbols used below.
sys.stdout.reconfigure(encoding="utf-8")

# ============================================================
# 1. VECTORISATION (bag of words)
# ============================================================
# CountVectorizer turns each sentence into a word count vector.
# Example: "je suis content" -> [0, 1, 1, 1, 0, 0, ...] (1 if the word appears)
vectorizer = CountVectorizer()
X_train = vectorizer.fit_transform(PHRASES)  # learns the vocabulary + transforms
X_test = vectorizer.transform(PHRASES_TEST)   # transforms with the SAME vocabulary

print(f"Learnt vocabulary size: {len(vectorizer.vocabulary_)} words")
print(f"Vocabulary sample: {list(vectorizer.vocabulary_.keys())[:10]}")
print(f"\nX_train shape: {X_train.shape}  (n_sentences x vocabulary_size)")

# Let us see what the first sentence looks like once vectorised
print(f"\nSentence: '{PHRASES[0]}'")
print(f"BoW vector (dense): {X_train[0].toarray()}")

# ============================================================
# 2. CLASSIFIER TRAINING
# ============================================================
# A simple logistic regression: it learns one weight per word,
# showing how much that word "pushes" towards positive or negative.
model = LogisticRegression(random_state=42)
model.fit(X_train, LABELS)

# ============================================================
# 3. EVALUATION
# ============================================================
predictions = model.predict(X_test)
accuracy = accuracy_score(LABELS_TEST, predictions)

print(f"\n--- Results on the test set ---")
for phrase, pred, vrai in zip(PHRASES_TEST, predictions, LABELS_TEST):
    statut = "✓" if pred == vrai else "✗"
    print(f"{statut} '{phrase}' -> predicted: {pred} | true: {vrai}")

print(f"\nAccuracy: {accuracy:.2%}")

# ============================================================
# 4. INTERPRETABILITY: which words weigh the most?
# ============================================================
# Advantage of logistic regression: we can look at the weights
# and understand WHAT the model has learnt (unlike an LSTM classifier,
# which is more of a black box).
mots = vectorizer.get_feature_names_out()
poids = model.coef_[0]

# The most "positive" (high weight) and "negative" (low weight) words
indices_tries = poids.argsort()
print("\nWords most associated with NEGATIVE:")
for i in indices_tries[:5]:
    print(f"  {mots[i]:15s} weight={poids[i]:.3f}")

print("\nWords most associated with POSITIVE:")
for i in indices_tries[-5:]:
    print(f"  {mots[i]:15s} weight={poids[i]:.3f}")
