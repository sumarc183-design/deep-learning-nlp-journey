"""
PHASE 2 - Step 3: Text classification with an LSTM
============================================================

Limitation of the previous step: we took the AVERAGE of the sentence's
embeddings, which completely ignores word ORDER. For "pas mauvais" vs
"mauvais pas" (absurd but illustrative), an average sees no difference.

The LSTM (Long Short-Term Memory) is a RECURRENT layer architecture: it
reads the sentence word by word, in order, keeping a "hidden state" that
sums up what it has understood so far. This lets it capture:
- word order
- long-range dependencies (e.g. a negation at the start of the sentence
  that reverses the meaning of the end of the sentence)

It is the architecture that dominated NLP before Transformers arrived
(which we will see in Phase 3).
"""

import sys

import torch
import torch.nn as nn

from dataset import PHRASES, LABELS, PHRASES_TEST, LABELS_TEST

# Force UTF-8 output: avoids a crash on the Windows console (cp1252)
# because of the ✓/✗ symbols used below.
sys.stdout.reconfigure(encoding="utf-8")

torch.manual_seed(42)

# ============================================================
# 1. VOCABULARY AND TOKENISATION (identical to step 2)
# ============================================================
tokens_par_phrase = [phrase.split() for phrase in PHRASES]
tous_les_mots = sorted(set(mot for phrase in tokens_par_phrase for mot in phrase))
mot_vers_indice = {mot: i + 1 for i, mot in enumerate(tous_les_mots)}  # 0 reserved for padding
vocab_size = len(mot_vers_indice) + 1

longueur_max = max(len(p.split()) for p in PHRASES)


def phrase_vers_indices(phrase, longueur_max):
    mots = phrase.split()
    indices = [mot_vers_indice.get(m, 0) for m in mots]
    indices = indices[:longueur_max]
    indices += [0] * (longueur_max - len(indices))
    return indices


X_train = torch.tensor([phrase_vers_indices(p, longueur_max) for p in PHRASES])
y_train = torch.tensor(LABELS, dtype=torch.float32).unsqueeze(1)
X_test = torch.tensor([phrase_vers_indices(p, longueur_max) for p in PHRASES_TEST])
y_test = torch.tensor(LABELS_TEST, dtype=torch.float32).unsqueeze(1)

# ============================================================
# 2. THE LSTM MODEL
# ============================================================
class LSTMClassifieur(nn.Module):
    def __init__(self, vocab_size, embedding_dim=16, hidden_dim=32):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)

        # nn.LSTM reads the sequence word by word and produces:
        # - an output at each time step (not used here)
        # - a final hidden state (h_n) that sums up the WHOLE sentence
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)

        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        emb = self.embedding(x)                    # (batch, seq_len, embedding_dim)
        _, (h_n, c_n) = self.lstm(emb)
        # h_n: last hidden state, shape (1, batch, hidden_dim)
        # It is a "summary" of the whole sentence, built by reading it
        # word by word, in order.
        h_final = h_n.squeeze(0)                    # (batch, hidden_dim)
        out = torch.sigmoid(self.fc(h_final))
        return out


model = LSTMClassifieur(vocab_size)
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# ============================================================
# 3. TRAINING
# ============================================================
print("--- LSTM training ---")
for epoch in range(200):
    model.train()
    y_pred = model(X_train)
    loss = criterion(y_pred, y_train)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if epoch % 40 == 0:
        print(f"Epoch {epoch:3d} | Loss : {loss.item():.4f}")

# ============================================================
# 4. EVALUATION
# ============================================================
model.eval()
with torch.no_grad():
    predictions = model(X_test)

print("\n--- Results on the test set ---")
correct = 0
for phrase, pred, vrai in zip(PHRASES_TEST, predictions, LABELS_TEST):
    pred_label = round(pred.item())
    statut = "✓" if pred_label == vrai else "✗"
    correct += (pred_label == vrai)
    print(f"{statut} '{phrase}' -> predicted: {pred_label} (score: {pred.item():.3f}) | true: {vrai}")

print(f"\nAccuracy: {correct / len(LABELS_TEST):.2%}")

print("""
Note: on such a small corpus (20 sentences), the LSTM has no real advantage
over the bag-of-words baseline - it even needs MORE data to learn well
(more parameters to fit). This is an important point to remember: model
complexity must match the size of the data. The advantage of the LSTM (and
even more of Transformers in Phase 3) shows on REAL large corpora, where
word order and long dependencies really matter.
""")
