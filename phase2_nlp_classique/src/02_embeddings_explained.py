"""
PHASE 2 - Étape 2 : Comprendre les Word Embeddings
=====================================================

Problème avec le bag-of-words (étape 1) : chaque mot est traité comme
totalement indépendant des autres. Pour le modèle, "excellent" et
"parfait" n'ont RIEN en commun, alors que sémantiquement ils sont proches.

Un embedding résout ça : chaque mot devient un VECTEUR de nombres
(ex: 8, 16, 300 dimensions...) appris de telle sorte que des mots au
sens proche aient des vecteurs proches (mesuré par similarité cosinus).

Ici, on entraîne des embeddings DE ZÉRO sur notre petit corpus pour bien
voir le mécanisme. En pratique (Phase 3), on utilisera des embeddings
déjà pré-entraînés sur des milliards de mots (via les Transformers),
bien plus riches que ce qu'on peut apprendre sur 20 phrases.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import PHRASES

torch.manual_seed(42)

# ============================================================
# 1. CONSTRUCTION DU VOCABULAIRE
# ============================================================
# On découpe chaque phrase en mots (tokenisation naïve : juste un split)
tokens_par_phrase = [phrase.split() for phrase in PHRASES]
tous_les_mots = sorted(set(mot for phrase in tokens_par_phrase for mot in phrase))

# On associe un indice entier à chaque mot (le vocabulaire)
PAD_INDEX = 0
UNK_INDEX = 1
mot_vers_indice = {mot: i + 2 for i, mot in enumerate(tous_les_mots)}
indice_vers_mot = {i: mot for mot, i in mot_vers_indice.items()}

vocab_size = len(mot_vers_indice) + 2
print(f"Taille du vocabulaire : {vocab_size} mots uniques")

# ============================================================
# 2. LA COUCHE D'EMBEDDING
# ============================================================
# nn.Embedding est essentiellement une GRANDE TABLE (matrice) :
# une ligne par mot du vocabulaire, et chaque ligne est un vecteur
# de `embedding_dim` nombres, initialisés aléatoirement puis APPRIS
# pendant l'entraînement (comme n'importe quel poids de réseau).
embedding_dim = 8
embedding = nn.Embedding(
    num_embeddings=vocab_size,
    embedding_dim=embedding_dim,
    padding_idx=PAD_INDEX,
)

# Regardons le vecteur associé au mot "excellent" AVANT tout entraînement
# (à ce stade, c'est du bruit aléatoire, pas encore de sens)
idx_excellent = mot_vers_indice["excellent"]
print(f"\nVecteur initial (aléatoire) pour 'excellent' :")
print(embedding(torch.tensor([idx_excellent])))

# ============================================================
# 3. ENTRAÎNER LES EMBEDDINGS DANS UN VRAI RÉSEAU
# ============================================================
# On construit un petit réseau de classification qui utilise cette
# couche d'embedding. En l'entraînant sur la tâche de sentiment,
# les embeddings vont progressivement capturer du sens : les mots
# utilisés dans des contextes similaires (positifs / négatifs) vont
# se rapprocher dans l'espace vectoriel.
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
        # x : indices des mots dans la phrase, shape (batch, longueur_max)
        emb = self.embedding(x)              # (batch, longueur, embedding_dim)
        mask = (x != PAD_INDEX).unsqueeze(-1)
        token_count = mask.sum(dim=1).clamp(min=1)
        emb_moyenne = (emb * mask).sum(dim=1) / token_count
        # Il s'agit d'un mean pooling masque, pas du modele Word2Vec CBOW.
        h = F.relu(self.fc1(emb_moyenne))
        out = torch.sigmoid(self.fc2(h))
        return out


def phrase_vers_indices(phrase, longueur_max=6):
    """Convertit une phrase en liste d'indices, complétée avec du padding (0)."""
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

print("\n--- Entraînement du classifieur avec embeddings ---")
for epoch in range(300):
    y_pred = model(X)
    loss = criterion(y_pred, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if epoch % 50 == 0:
        print(f"Epoch {epoch:3d} | Loss : {loss.item():.4f}")

# ============================================================
# 4. VÉRIFIER QUE LES EMBEDDINGS ONT APPRIS DU SENS
# ============================================================
# On calcule la similarité cosinus entre paires de mots.
# On s'attend à ce que des mots de même polarité (positif/positif ou
# négatif/négatif) soient plus proches que des mots de polarité opposée.
def similarite_cosinus(mot1, mot2):
    v1 = model.embedding(torch.tensor([mot_vers_indice[mot1]]))
    v2 = model.embedding(torch.tensor([mot_vers_indice[mot2]]))
    return F.cosine_similarity(v1, v2).item()

print("\n--- Similarités après entraînement ---")
paires = [
    ("excellent", "parfait"),      # deux mots positifs -> devrait être proche
    ("décevant", "mauvais"),       # deux mots négatifs -> devrait être proche
    ("excellent", "décevant"),     # positif vs négatif -> devrait être + éloigné
    ("bon", "mauvais"),
]
for mot1, mot2 in paires:
    sim = similarite_cosinus(mot1, mot2)
    print(f"similarité('{mot1}', '{mot2}') = {sim:.3f}")

print("""
Note pédagogique : avec seulement 20 phrases d'entraînement, les embeddings
n'auront pas un sens aussi net qu'avec un vrai corpus de millions de phrases.
Le but ici est de comprendre le MÉCANISME (une table de vecteurs qui s'ajuste
par gradient descent), pas d'obtenir des embeddings de qualité production.
""")
