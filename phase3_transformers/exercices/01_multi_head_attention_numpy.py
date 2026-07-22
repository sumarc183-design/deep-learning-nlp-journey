"""
Exercice 1 - Multi-head attention en NumPy.

Une seule tete d'attention apprend une seule maniere de regarder la phrase.
Avec plusieurs tetes, le modele peut apprendre plusieurs relations en
parallele, puis concatener leurs informations.
"""

import numpy as np

np.random.seed(42)

mots = ["le", "chat", "dort", "bien"]
seq_len = len(mots)
embedding_dim = 4
n_heads = 4
head_dim = embedding_dim // n_heads

if embedding_dim % n_heads != 0:
    raise ValueError("embedding_dim doit etre divisible par n_heads")

X = np.random.randn(seq_len, embedding_dim)


def softmax(x, axis=-1):
    x_max = np.max(x, axis=axis, keepdims=True)
    e_x = np.exp(x - x_max)
    return e_x / np.sum(e_x, axis=axis, keepdims=True)


def attention_tete(X, head_index):
    """
    Calcule une tete d'attention.

    Chaque tete a ses propres matrices W_Q, W_K, W_V.
    C'est ce qui permet a chaque tete de produire des poids differents.
    """
    W_Q = np.random.randn(embedding_dim, head_dim) * 0.5
    W_K = np.random.randn(embedding_dim, head_dim) * 0.5
    W_V = np.random.randn(embedding_dim, head_dim) * 0.5

    Q = X @ W_Q
    K = X @ W_K
    V = X @ W_V

    scores = (Q @ K.T) / np.sqrt(head_dim)
    poids_attention = softmax(scores, axis=-1)
    sortie = poids_attention @ V

    return sortie, poids_attention


print("Embeddings d'entree :")
print(X)

sorties_tetes = []
poids_par_tete = []

for head_index in range(n_heads):
    sortie, poids_attention = attention_tete(X, head_index)
    sorties_tetes.append(sortie)
    poids_par_tete.append(poids_attention)

    print(f"\n--- Tete d'attention {head_index + 1} ---")
    header = "         " + "".join(f"{m:>8s}" for m in mots)
    print(header)
    for i, mot in enumerate(mots):
        ligne = "".join(f"{poids_attention[i][j]:8.3f}" for j in range(seq_len))
        print(f"{mot:>8s} {ligne}")

sortie_concatenee = np.concatenate(sorties_tetes, axis=1)

print("\n--- Sortie concatenee des tetes ---")
print(f"Forme : {sortie_concatenee.shape}")
print(sortie_concatenee)

# Dans un vrai Transformer, on applique ensuite souvent une projection finale W_O.
W_O = np.random.randn(embedding_dim, embedding_dim) * 0.5
sortie_finale = sortie_concatenee @ W_O

print("\n--- Sortie apres projection finale W_O ---")
print(f"Forme : {sortie_finale.shape}")
print(sortie_finale)

print("""
--- Ce qu'il faut retenir ---
1. Chaque tete a ses propres poids W_Q, W_K, W_V.
2. Chaque tete peut donc produire une matrice d'attention differente.
3. On concatene les sorties des tetes pour recuperer toutes les informations.
4. La projection finale W_O melange les informations des tetes.

A toi de jouer :
- change n_heads de 2 a 4 ;
- observe la taille de head_dim ;
- verifie que la sortie finale garde la forme (4 mots x 4 dimensions).
""")
