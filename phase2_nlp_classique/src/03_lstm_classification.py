"""
PHASE 2 - Étape 3 : Classification de texte avec un LSTM
============================================================

Limite de l'étape précédente : on faisait la MOYENNE des embeddings de
la phrase, ce qui ignore complètement l'ORDRE des mots. Pour "pas mauvais"
vs "mauvais pas" (absurde mais illustratif), une moyenne ne voit aucune
différence.

Le LSTM (Long Short-Term Memory) est une architecture de couche RECURRENTE :
il lit la phrase mot par mot, dans l'ordre, en maintenant un "état caché"
qui résume ce qu'il a compris jusqu'ici. Ça lui permet de capturer :
- l'ordre des mots
- des dépendances à longue distance (ex: une négation en début de phrase
  qui inverse le sens de la fin de la phrase)

C'est l'architecture qui a dominé le NLP avant l'arrivée des Transformers
(qu'on verra en Phase 3).
"""

import sys

import torch
import torch.nn as nn

from dataset import PHRASES, LABELS, PHRASES_TEST, LABELS_TEST

# Force l'UTF-8 en sortie : évite un crash sur console Windows (cp1252) à
# cause des symboles ✓/✗ utilisés plus bas.
sys.stdout.reconfigure(encoding="utf-8")

torch.manual_seed(42)

# ============================================================
# 1. VOCABULAIRE ET TOKENISATION (identique à l'étape 2)
# ============================================================
tokens_par_phrase = [phrase.split() for phrase in PHRASES]
tous_les_mots = sorted(set(mot for phrase in tokens_par_phrase for mot in phrase))
mot_vers_indice = {mot: i + 1 for i, mot in enumerate(tous_les_mots)}  # 0 réservé au padding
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
# 2. LE MODÈLE LSTM
# ============================================================
class LSTMClassifieur(nn.Module):
    def __init__(self, vocab_size, embedding_dim=16, hidden_dim=32):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)

        # nn.LSTM lit la séquence mot par mot et produit :
        # - une sortie à chaque pas de temps (qu'on n'utilise pas ici)
        # - un état caché final (h_n) qui résume TOUTE la phrase
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)

        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        emb = self.embedding(x)                    # (batch, seq_len, embedding_dim)
        _, (h_n, c_n) = self.lstm(emb)
        # h_n : dernier état caché, shape (1, batch, hidden_dim)
        # C'est un "résumé" de toute la phrase, construit en la lisant
        # mot par mot dans l'ordre.
        h_final = h_n.squeeze(0)                    # (batch, hidden_dim)
        out = torch.sigmoid(self.fc(h_final))
        return out


model = LSTMClassifieur(vocab_size)
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# ============================================================
# 3. ENTRAÎNEMENT
# ============================================================
print("--- Entraînement du LSTM ---")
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
# 4. ÉVALUATION
# ============================================================
model.eval()
with torch.no_grad():
    predictions = model(X_test)

print("\n--- Résultats sur le jeu de test ---")
correct = 0
for phrase, pred, vrai in zip(PHRASES_TEST, predictions, LABELS_TEST):
    pred_label = round(pred.item())
    statut = "✓" if pred_label == vrai else "✗"
    correct += (pred_label == vrai)
    print(f"{statut} '{phrase}' -> prédit: {pred_label} (score: {pred.item():.3f}) | vrai: {vrai}")

print(f"\nAccuracy : {correct / len(LABELS_TEST):.2%}")

print("""
Note : sur un corpus aussi petit (20 phrases), le LSTM n'a pas vraiment
d'avantage sur la baseline bag-of-words — il a même besoin de PLUS de
données pour bien apprendre (plus de paramètres à ajuster). C'est un
point important à retenir : la complexité du modèle doit être adaptée
à la taille des données. L'avantage du LSTM (et encore plus des
Transformers en Phase 3) se révèle sur de VRAIS corpus volumineux, où
l'ordre des mots et les dépendances longues comptent vraiment.
""")
