"""
PHASE 1 - Étape 2 : Le même réseau, mais en PyTorch
=====================================================

Compare ce fichier au précédent (01_reseau_from_scratch_numpy.py).
Tout ce qu'on a codé à la main (forward, backward, gradients, mise à jour
des poids) est fait automatiquement par PyTorch via l'autograd.

L'idée n'est PAS "PyTorch c'est mieux", mais : "maintenant je sais
EXACTEMENT ce que ces quelques lignes font en interne".
"""

import torch
import torch.nn as nn

torch.manual_seed(42)

# ============================================================
# 1. LES DONNÉES (identique à la version NumPy)
# ============================================================
X = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
y = torch.tensor([[0.], [1.], [1.], [0.]])

# ============================================================
# 2. LE MODÈLE
# ============================================================
# Équivalent EXACT de : W1, b1, sigmoid, W2, b2, sigmoid
# nn.Linear fait automatiquement (X @ W + b), avec W et b initialisés
# et suivis par l'autograd (le système qui calcule les gradients pour nous)
class ReseauXOR(nn.Module):
    def __init__(self, n_input=2, n_hidden=4, n_output=1):
        super().__init__()
        self.couche1 = nn.Linear(n_input, n_hidden)   # équivalent W1, b1
        self.couche2 = nn.Linear(n_hidden, n_output)  # équivalent W2, b2
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # EXACTEMENT la même séquence que la fonction forward() en NumPy
        z1 = self.couche1(x)
        a1 = self.sigmoid(z1)
        z2 = self.couche2(a1)
        a2 = self.sigmoid(z2)
        return a2


model = ReseauXOR()

# ============================================================
# 3. LOSS ET OPTIMISEUR
# ============================================================
# BCELoss = exactement notre binary_cross_entropy codée à la main
criterion = nn.BCELoss()

# SGD = Stochastic Gradient Descent = exactement notre boucle
# "W -= learning_rate * gradient"
optimizer = torch.optim.SGD(model.parameters(), lr=1.0)

# ============================================================
# 4. ENTRAÎNEMENT
# ============================================================
n_epochs = 5000

print("--- Début de l'entraînement (PyTorch) ---")
for epoch in range(n_epochs):
    # 1. Forward pass
    y_pred = model(X)

    # 2. Calcul de la loss
    loss = criterion(y_pred, y)

    # 3. Backward pass — LA GRANDE DIFFÉRENCE avec NumPy :
    #    loss.backward() calcule TOUS les gradients automatiquement
    #    (c'est l'équivalent de notre fonction backward() codée à la main)
    optimizer.zero_grad()  # on remet les gradients à zéro avant de les recalculer
    loss.backward()

    # 4. Mise à jour des poids — équivalent de nos lignes "W -= lr * dW"
    optimizer.step()

    if epoch % 1000 == 0:
        print(f"Epoch {epoch:5d} | Loss : {loss.item():.4f}")

print(f"Epoch {n_epochs:5d} | Loss finale : {loss.item():.4f}")

# ============================================================
# 5. VÉRIFICATION
# ============================================================
with torch.no_grad():  # pas besoin de calculer les gradients pour juste prédire
    y_pred_final = model(X)

print("\n--- Résultats finaux ---")
for i in range(len(X)):
    pred = y_pred_final[i][0].item()
    print(f"Entrée {X[i].tolist()} -> Prédit : {pred:.4f} "
          f"(arrondi: {round(pred)}) | Vrai : {int(y[i][0].item())}")

# ============================================================
# CORRESPONDANCE RÉCAPITULATIVE NumPy <-> PyTorch
# ============================================================
"""
| Concept                  | NumPy (manuel)                | PyTorch (automatique)        |
|---------------------------|-------------------------------|-------------------------------|
| Poids/biais                | np.random.randn, np.zeros    | nn.Linear(...)                |
| Forward pass                | fonction forward() codée main | model(X) / self.forward(x)   |
| Sigmoid                     | fonction sigmoid() codée main | nn.Sigmoid()                  |
| Loss                        | binary_cross_entropy() codée  | nn.BCELoss()                   |
| Calcul des gradients (backprop) | fonction backward() codée main | loss.backward() (autograd) |
| Mise à jour des poids       | W -= lr * dW (boucle manuelle) | optimizer.step()             |
"""
