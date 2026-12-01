"""
Exercise 1 - Multi-head attention in NumPy.

A single attention head learns a single way of looking at the sentence.
With several heads, the model can learn several relations in parallel,
then concatenate their information.
"""

import numpy as np

np.random.seed(42)

mots = ["le", "chat", "dort", "bien"]
seq_len = len(mots)
embedding_dim = 4
n_heads = 4
head_dim = embedding_dim // n_heads

if embedding_dim % n_heads != 0:
    raise ValueError("embedding_dim must be divisible by n_heads")

X = np.random.randn(seq_len, embedding_dim)


def softmax(x, axis=-1):
    x_max = np.max(x, axis=axis, keepdims=True)
    e_x = np.exp(x - x_max)
    return e_x / np.sum(e_x, axis=axis, keepdims=True)


def attention_tete(X, head_index):
    """
    Computes one attention head.

    Each head has its own W_Q, W_K, W_V matrices.
    This is what lets each head produce different weights.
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


print("Input embeddings:")
print(X)

sorties_tetes = []
poids_par_tete = []

for head_index in range(n_heads):
    sortie, poids_attention = attention_tete(X, head_index)
    sorties_tetes.append(sortie)
    poids_par_tete.append(poids_attention)

    print(f"\n--- Attention head {head_index + 1} ---")
    header = "         " + "".join(f"{m:>8s}" for m in mots)
    print(header)
    for i, mot in enumerate(mots):
        ligne = "".join(f"{poids_attention[i][j]:8.3f}" for j in range(seq_len))
        print(f"{mot:>8s} {ligne}")

sortie_concatenee = np.concatenate(sorties_tetes, axis=1)

print("\n--- Concatenated output of the heads ---")
print(f"Shape: {sortie_concatenee.shape}")
print(sortie_concatenee)

# In a real Transformer, a final W_O projection is often applied next.
W_O = np.random.randn(embedding_dim, embedding_dim) * 0.5
sortie_finale = sortie_concatenee @ W_O

print("\n--- Output after the final W_O projection ---")
print(f"Shape: {sortie_finale.shape}")
print(sortie_finale)

print("""
--- Key takeaways ---
1. Each head has its own W_Q, W_K, W_V weights.
2. Each head can therefore produce a different attention matrix.
3. The outputs of the heads are concatenated to keep all the information.
4. The final W_O projection mixes the information of the heads.

Your turn:
- change n_heads from 2 to 4;
- look at the size of head_dim;
- check that the final output keeps the shape (4 words x 4 dimensions).
""")
