"""
PHASE 2 - Step 2: Understanding word embeddings
=====================================================

Problem with bag-of-words (step 1): each word is treated as totally
independent from the others. For the model, "excellent" and "parfait"
(perfect) have NOTHING in common, although they are semantically close.

An embedding solves this: each word becomes a VECTOR of numbers
(e.g. 8, 16, 300 dimensions...) learnt so that words with close meanings
have close vectors (measured by cosine similarity).

Here, we train embeddings FROM SCRATCH on our small corpus to see the
mechanism clearly. In practice (Phase 3), we will use embeddings already
pre-trained on billions of words (through Transformers), much richer than
what can be learnt from 20 sentences.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import PHRASES

torch.manual_seed(42)

# ============================================================
# 1. BUILDING THE VOCABULARY
# ============================================================
# Split each sentence into words (naive tokenisation: just a split)
tokens_par_phrase = [phrase.split() for phrase in PHRASES]
tous_les_mots = sorted(set(mot for phrase in tokens_par_phrase for mot in phrase))

# Map each word to an integer index (the vocabulary)
PAD_INDEX = 0
UNK_INDEX = 1
mot_vers_indice = {mot: i + 2 for i, mot in enumerate(tous_les_mots)}
indice_vers_mot = {i: mot for mot, i in mot_vers_indice.items()}

vocab_size = len(mot_vers_indice) + 2
print(f"Vocabulary size: {vocab_size} unique words")

# ============================================================
# 2. THE EMBEDDING LAYER
# ============================================================
# nn.Embedding is essentially a BIG TABLE (matrix):
# one row per vocabulary word, and each row is a vector
# of `embedding_dim` numbers, initialised randomly then LEARNT
# during training (like any network weight).
embedding_dim = 8
embedding = nn.Embedding(
    num_embeddings=vocab_size,
    embedding_dim=embedding_dim,
    padding_idx=PAD_INDEX,
)

# Look at the vector associated with the word "excellent" BEFORE any training
# (at this stage it is random noise, with no meaning yet)
idx_excellent = mot_vers_indice["excellent"]
print(f"\nInitial (random) vector for 'excellent':")
print(embedding(torch.tensor([idx_excellent])))

# ============================================================
# 3. TRAINING THE EMBEDDINGS IN A REAL NETWORK
# ============================================================
# We build a small classification network that uses this
# embedding layer. By training it on the sentiment task,
# the embeddings progressively capture meaning: the words
# used in similar contexts (positive / negative) will
# move closer in the vector space.
class ClassifieurAvecEmbeddings(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim=16):
        super().__init__()
        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=PAD_INDEX,
        )
        self.fc1 = nn.Linear(embedding_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        # x: indices of the words in the sentence, shape (batch, max_length)
        emb = self.embedding(x)              # (batch, longueur, embedding_dim)
        mask = (x != PAD_INDEX).unsqueeze(-1)
        token_count = mask.sum(dim=1).clamp(min=1)
        emb_moyenne = (emb * mask).sum(dim=1) / token_count
        # This is masked mean pooling, not the Word2Vec CBOW model.
        h = F.relu(self.fc1(emb_moyenne))
        out = torch.sigmoid(self.fc2(h))
        return out


def phrase_vers_indices(phrase, longueur_max=6):
    """Converts a sentence into a list of indices, padded with 0."""
    mots = phrase.split()
    indices = [mot_vers_indice.get(m, UNK_INDEX) for m in mots]
    indices = indices[:longueur_max]
    indices += [PAD_INDEX] * (longueur_max - len(indices))
    return indices


from dataset import LABELS

longueur_max = max(len(p.split()) for p in PHRASES)
X = torch.tensor([phrase_vers_indices(p, longueur_max) for p in PHRASES])
y = torch.tensor(LABELS, dtype=torch.float32).unsqueeze(1)

model = ClassifieurAvecEmbeddings(vocab_size, embedding_dim)
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

print("\n--- Training the classifier with embeddings ---")
for epoch in range(300):
    y_pred = model(X)
    loss = criterion(y_pred, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if epoch % 50 == 0:
        print(f"Epoch {epoch:3d} | Loss : {loss.item():.4f}")

# ============================================================
# 4. CHECK THAT THE EMBEDDINGS HAVE LEARNT MEANING
# ============================================================
# Compute the cosine similarity between pairs of words.
# We expect words with the same polarity (positive/positive or
# negative/negative) to be closer than words with opposite polarity.
def similarite_cosinus(mot1, mot2):
    v1 = model.embedding(torch.tensor([mot_vers_indice[mot1]]))
    v2 = model.embedding(torch.tensor([mot_vers_indice[mot2]]))
    return F.cosine_similarity(v1, v2).item()

print("\n--- Similarities after training ---")
paires = [
    ("excellent", "parfait"),      # two positive words -> should be close
    ("décevant", "mauvais"),       # two negative words -> should be close
    ("excellent", "décevant"),     # positive vs negative -> should be further apart
    ("bon", "mauvais"),
]
for mot1, mot2 in paires:
    sim = similarite_cosinus(mot1, mot2)
    print(f"similarity('{mot1}', '{mot2}') = {sim:.3f}")

print("""
Teaching note: with only 20 training sentences, the embeddings will not
have a meaning as clear-cut as with a real corpus of millions of sentences.
The goal here is to understand the MECHANISM (a table of vectors adjusted
by gradient descent), not to get production-quality embeddings.
""")
