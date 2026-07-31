"""
PHASE 2 - Étape 1 : Baseline "bag of words" + régression logistique
======================================================================

Avant de sortir l'artillerie lourde (embeddings, LSTM), on établit une
BASELINE simple. C'est une règle d'or en data science : toujours commencer
par le pipeline le plus simple possible, pour avoir un point de comparaison.
Ici, BoW est la representation et la regression logistique est le modele.
Si ton classifieur LSTM ne fait pas mieux que cette baseline, ça vaut le coup de se
demander pourquoi avant d'aller plus loin.

Bag of words (BoW) = on représente chaque phrase par un vecteur qui compte
juste la présence/fréquence de chaque mot, SANS tenir compte de l'ordre
ni du sens. C'est brutal mais souvent étonnamment efficace.
"""

import sys

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from dataset import PHRASES, LABELS, PHRASES_TEST, LABELS_TEST

# Force l'UTF-8 en sortie : évite un crash sur console Windows (cp1252) à
# cause des symboles ✓/✗ utilisés plus bas.
sys.stdout.reconfigure(encoding="utf-8")

# ============================================================
# 1. VECTORISATION (bag of words)
# ============================================================
# CountVectorizer transforme chaque phrase en un vecteur de comptage de mots.
# Exemple : "je suis content" -> [0, 1, 1, 1, 0, 0, ...] (1 si le mot apparaît)
vectorizer = CountVectorizer()
X_train = vectorizer.fit_transform(PHRASES)  # apprend le vocabulaire + transforme
X_test = vectorizer.transform(PHRASES_TEST)   # transforme avec le MÊME vocabulaire

print(f"Taille du vocabulaire appris : {len(vectorizer.vocabulary_)} mots")
print(f"Exemple de vocabulaire : {list(vectorizer.vocabulary_.keys())[:10]}")
print(f"\nForme de X_train : {X_train.shape}  (nb_phrases x taille_vocabulaire)")

# Regardons à quoi ressemble la première phrase une fois vectorisée
print(f"\nPhrase : '{PHRASES[0]}'")
print(f"Vecteur BoW (dense) : {X_train[0].toarray()}")

# ============================================================
# 2. ENTRAÎNEMENT DU CLASSIFIEUR
# ============================================================
# Une simple régression logistique : elle apprend un poids par mot,
# indiquant à quel point ce mot "pousse" vers positif ou négatif.
model = LogisticRegression(random_state=42)
model.fit(X_train, LABELS)

# ============================================================
# 3. ÉVALUATION
# ============================================================
predictions = model.predict(X_test)
accuracy = accuracy_score(LABELS_TEST, predictions)

print(f"\n--- Résultats sur le jeu de test ---")
for phrase, pred, vrai in zip(PHRASES_TEST, predictions, LABELS_TEST):
    statut = "✓" if pred == vrai else "✗"
    print(f"{statut} '{phrase}' -> prédit: {pred} | vrai: {vrai}")

print(f"\nAccuracy : {accuracy:.2%}")

# ============================================================
# 4. INTERPRÉTABILITÉ : quels mots pèsent le plus ?
# ============================================================
# Avantage de la régression logistique : on peut regarder les poids
# et comprendre CE QUE le modèle a appris (contrairement à un classifieur LSTM,
# qui est plus une boîte noire).
mots = vectorizer.get_feature_names_out()
poids = model.coef_[0]

# Les mots les plus "positifs" (poids élevé) et "négatifs" (poids bas)
indices_tries = poids.argsort()
print("\nMots les plus associés au NÉGATIF :")
for i in indices_tries[:5]:
    print(f"  {mots[i]:15s} poids={poids[i]:.3f}")

print("\nMots les plus associés au POSITIF :")
for i in indices_tries[-5:]:
    print(f"  {mots[i]:15s} poids={poids[i]:.3f}")
