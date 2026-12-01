"""
PHASE 3 - Step 1: The attention mechanism, coded by hand
================================================================

This is THE mechanism that revolutionised NLP (the "Attention is All You
Need" paper, 2017) and that sits at the heart of every Transformer (BERT,
GPT, LLaMA, etc.).

Reminder of the problem with the LSTM (Phase 2): it compresses the WHOLE
sentence into a single final hidden state. For long sentences, the
information from the start can get "diluted". Attention solves this
differently: for each word, the model looks DIRECTLY at all the other words
of the sentence and decides which ones matter to understand it.

Intuitive example: in "le chat que le chien a poursuivi était noir" (the
cat that the dog chased was black), to understand "était" (was), the model
must "pay attention" to "chat" (cat, the subject), even though "chien" (dog)
and "poursuivi" (chased) are closer in the sentence.
"""

import numpy as np

np.random.seed(42)

# ============================================================
# 1. INTUITION : Query, Key, Value
# ============================================================
# Each word generates 3 vectors (through learnt weights):
#   - Query (Q)  : "what am I looking for?"
#   - Key (K)    : "what do I represent?" (to be found by the others)
#   - Value (V)  : "what information do I pass on if I am found relevant?"
#
# Analogy: a search in a library.
#   - Your Query = your search question
#   - Each book has a Key = its summary/keywords
#   - If Query and Key match well (high dot product),
#     you get the Value = the content of the book

# Toy sentence: 4 words, each already represented by a dim-4 embedding
# (in a real model, it would be dim=768 or more, and learnt)
mots = ["le", "chat", "dort", "bien"]
embedding_dim = 4

# Made-up embeddings (normally learnt, fixed here for the example)
X = np.random.randn(len(mots), embedding_dim)
print("Input embeddings (4 words x 4 dimensions):")
print(X)

# ============================================================
# 2. PROJECTIONS Q, K, V
# ============================================================
# In a real Transformer, W_Q, W_K, W_V are weights LEARNT during
# training (like W1, W2 in Phase 1). Here they are initialised
# randomly only to illustrate the computation.
W_Q = np.random.randn(embedding_dim, embedding_dim) * 0.5
W_K = np.random.randn(embedding_dim, embedding_dim) * 0.5
W_V = np.random.randn(embedding_dim, embedding_dim) * 0.5

Q = X @ W_Q  # (4, 4)
K = X @ W_K  # (4, 4)
V = X @ W_V  # (4, 4)

print(f"\nQ, K, V each have the shape: {Q.shape}")

# ============================================================
# 3. ATTENTION SCORES (scaled dot-product attention)
# ============================================================
# Formula from the original paper: Attention(Q,K,V) = softmax(QK^T / sqrt(d)) V
#
# QK^T: dot product between each Query and each Key
#        -> measures how "relevant" each word is for every other
# / sqrt(d): scaling to stabilise the gradients (avoids scores
#             so large that they saturate the softmax)
# softmax: turns the scores into probabilities (summing to 1 per row)
def softmax(x, axis=-1):
    x_max = np.max(x, axis=axis, keepdims=True)
    e_x = np.exp(x - x_max)  # numerical stability
    return e_x / np.sum(e_x, axis=axis, keepdims=True)


scores_bruts = Q @ K.T  # (4, 4): raw_scores[i][j] = relevance of word j for word i
scores_normalises = scores_bruts / np.sqrt(embedding_dim)
poids_attention = softmax(scores_normalises, axis=-1)

print("\n--- Attention weight matrix (4x4) ---")
print("Row i = for word i, how much attention it pays to each word j")
print("(each row sums to 1.0)\n")
header = "         " + "".join(f"{m:>8s}" for m in mots)
print(header)
for i, mot in enumerate(mots):
    ligne = "".join(f"{poids_attention[i][j]:8.3f}" for j in range(len(mots)))
    print(f"{mot:>8s} {ligne}")

# ============================================================
# 4. FINAL OUTPUT: weighted average of the Values
# ============================================================
sortie = poids_attention @ V  # (4, 4)

print(f"\nFinal output (each word is now a weighted mix "
      f"of the Values of all the words):")
print(sortie)

print("""
--- Key takeaways ---
1. Each word no longer relies on "its" initial embedding alone: its new
   representation is a COMBINATION of all the words of the sentence,
   weighted by their mutual relevance.
2. Unlike the LSTM, which processes words one by one in order, attention
   looks at ALL the words AT THE SAME TIME (parallelisable
   -> much faster to train on GPU).
3. In a real Transformer:
   - This mechanism is repeated several times in parallel ("multi-head
     attention"), each "head" learning to capture a different kind of relation
   - Several layers of this kind are stacked
   - W_Q, W_K, W_V are learnt by backpropagation, exactly like the
     weights of Phase 1
""")
