"""
PHASE 3 - Étape 1 : Le mécanisme d'attention, codé à la main
================================================================

C'est LE mécanisme qui a révolutionné le NLP (papier "Attention is All
You Need", 2017) et qui est au cœur de tous les Transformers (BERT, GPT,
LLaMA, etc.).

Rappel du problème avec le LSTM (Phase 2) : il compresse TOUTE la phrase
dans un seul état caché final. Pour des phrases longues, l'info du début
peut se "diluer". L'attention résout ça autrement : pour chaque mot,
le modèle regarde DIRECTEMENT tous les autres mots de la phrase et décide
lesquels sont importants pour comprendre celui-ci.

Exemple intuitif : dans "le chat que le chien a poursuivi était noir",
pour bien comprendre "était", le modèle doit "prêter attention" à "chat"
(le sujet), même si "chien" et "poursuivi" sont plus proches dans la phrase.
"""

import numpy as np

np.random.seed(42)

# ============================================================
# 1. INTUITION : Query, Key, Value
# ============================================================
# Chaque mot génère 3 vecteurs (via des poids appris) :
#   - Query (Q)  : "qu'est-ce que je cherche ?"
#   - Key (K)    : "qu'est-ce que je représente ?" (pour être trouvé par les autres)
#   - Value (V)  : "quelle information je transmets si on m'a trouvé pertinent ?"
#
# Analogie : une recherche dans une bibliothèque.
#   - Ta Query = ta question de recherche
#   - Chaque livre a une Key = son résumé/mots-clés
#   - Si Query et Key correspondent bien (produit scalaire élevé),
#     tu récupères la Value = le contenu du livre

# Phrase jouet : 4 mots, chacun déjà représenté par un embedding de dim 4
# (dans un vrai modèle, ce serait dim=768 ou plus, et appris)
mots = ["le", "chat", "dort", "bien"]
embedding_dim = 4

# Embeddings fictifs (normalement appris, ici on les fixe pour l'exemple)
X = np.random.randn(len(mots), embedding_dim)
print("Embeddings d'entrée (4 mots x 4 dimensions) :")
print(X)

# ============================================================
# 2. PROJECTIONS Q, K, V
# ============================================================
# Dans un vrai Transformer, W_Q, W_K, W_V sont des poids APPRIS pendant
# l'entraînement (comme les W1, W2 de la Phase 1). Ici on les initialise
# aléatoirement pour illustrer uniquement le calcul.
W_Q = np.random.randn(embedding_dim, embedding_dim) * 0.5
W_K = np.random.randn(embedding_dim, embedding_dim) * 0.5
W_V = np.random.randn(embedding_dim, embedding_dim) * 0.5

Q = X @ W_Q  # (4, 4)
K = X @ W_K  # (4, 4)
V = X @ W_V  # (4, 4)

print(f"\nQ, K, V ont chacun la forme : {Q.shape}")

# ============================================================
# 3. SCORES D'ATTENTION (scaled dot-product attention)
# ============================================================
# Formule du papier original : Attention(Q,K,V) = softmax(QK^T / sqrt(d)) V
#
# QK^T : produit scalaire entre chaque Query et chaque Key
#        -> mesure à quel point chaque mot est "pertinent" pour chaque autre
# / sqrt(d) : normalisation pour stabiliser les gradients (évite des scores
#             trop grands qui saturent le softmax)
# softmax : transforme les scores en probabilités (qui somment à 1 par ligne)
def softmax(x, axis=-1):
    x_max = np.max(x, axis=axis, keepdims=True)
    e_x = np.exp(x - x_max)  # stabilité numérique
    return e_x / np.sum(e_x, axis=axis, keepdims=True)


scores_bruts = Q @ K.T  # (4, 4) : scores_bruts[i][j] = pertinence du mot j pour le mot i
scores_normalises = scores_bruts / np.sqrt(embedding_dim)
poids_attention = softmax(scores_normalises, axis=-1)

print("\n--- Matrice des poids d'attention (4x4) ---")
print("Ligne i = pour le mot i, combien d'attention il porte à chaque mot j")
print("(chaque ligne somme à 1.0)\n")
header = "         " + "".join(f"{m:>8s}" for m in mots)
print(header)
for i, mot in enumerate(mots):
    ligne = "".join(f"{poids_attention[i][j]:8.3f}" for j in range(len(mots)))
    print(f"{mot:>8s} {ligne}")

# ============================================================
# 4. SORTIE FINALE : moyenne pondérée des Values
# ============================================================
sortie = poids_attention @ V  # (4, 4)

print(f"\nSortie finale (chaque mot est maintenant un mélange pondéré "
      f"des Values de tous les mots) :")
print(sortie)

print("""
--- Ce qu'il faut retenir ---
1. Chaque mot ne se contente plus de "son" embedding initial : sa nouvelle
   représentation est une COMBINAISON de tous les mots de la phrase,
   pondérée par leur pertinence mutuelle.
2. Contrairement au LSTM qui traite les mots un par un dans l'ordre,
   l'attention regarde TOUS les mots EN MÊME TEMPS (parallélisable
   -> beaucoup plus rapide à entraîner sur GPU).
3. Dans un vrai Transformer :
   - On répète ce mécanisme plusieurs fois en parallèle ("multi-head attention"),
     chaque "tête" apprenant à capturer un type de relation différent
   - On empile plusieurs couches de ce type
   - W_Q, W_K, W_V sont appris par backpropagation, exactement comme
     les poids de la Phase 1
""")
