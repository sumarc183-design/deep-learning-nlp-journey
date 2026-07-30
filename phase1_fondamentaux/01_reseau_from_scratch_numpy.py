"""
PHASE 1 - Étape 1 : Réseau de neurones from scratch avec NumPy
================================================================

Objectif : comprendre CE QUI SE PASSE VRAIMENT dans un réseau de neurones,
sans la magie de PyTorch/TensorFlow. On va coder à la main :
    1. Le forward pass (propagation avant)
    2. La fonction de coût (loss)
    3. Le backward pass (rétropropagation / backprop)
    4. La descente de gradient

Tâche : classification binaire simple (XOR) - un problème classique
qui NÉCESSITE une couche cachée (un modèle linéaire seul ne peut pas
résoudre XOR, c'est un excellent exemple pédagogique).
"""

import argparse
from pathlib import Path

import numpy as np

np.random.seed(42)

# ============================================================
# 1. LES DONNÉES
# ============================================================
# Le problème XOR : sortie = 1 si les deux entrées sont différentes
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
])
y = np.array([[0], [1], [1], [0]])  # XOR(0,0)=0, XOR(0,1)=1, etc.

print("Données d'entrée (X) :")
print(X)
print("Cibles (y) :")
print(y)

# ============================================================
# 2. ARCHITECTURE DU RÉSEAU
# ============================================================
# 2 entrées -> 4 neurones cachés (avec sigmoid) -> 1 sortie (avec sigmoid)
n_input = 2
n_hidden = 4
n_output = 1

# Initialisation des poids et biais
# W1 : poids entre la couche d'entrée et la couche cachée
# b1 : biais de la couche cachée
# W2 : poids entre la couche cachée et la sortie
# b2 : biais de la sortie
W1 = np.random.randn(n_input, n_hidden) * 0.5
b1 = np.zeros((1, n_hidden))
W2 = np.random.randn(n_hidden, n_output) * 0.5
b2 = np.zeros((1, n_output))


# ============================================================
# 3. FONCTIONS D'ACTIVATION
# ============================================================
def sigmoid(z):
    """Fonction sigmoïde : écrase n'importe quelle valeur entre 0 et 1."""
    return 1 / (1 + np.exp(-z))


def sigmoid_derivative(a):
    """
    Dérivée de la sigmoïde, exprimée en fonction de la SORTIE a=sigmoid(z).
    C'est une astuce classique : sigmoid'(z) = sigmoid(z) * (1 - sigmoid(z))
    Ça évite de recalculer sigmoid(z) pendant la backprop.
    """
    return a * (1 - a)


# ============================================================
# 4. FORWARD PASS (propagation avant)
# ============================================================
def forward(X, W1, b1, W2, b2):
    """
    Calcule la sortie du réseau étape par étape.

    z1 = X . W1 + b1     -> combinaison linéaire (couche cachée)
    a1 = sigmoid(z1)      -> activation non-linéaire (couche cachée)
    z2 = a1 . W2 + b2     -> combinaison linéaire (couche de sortie)
    a2 = sigmoid(z2)      -> activation non-linéaire (sortie finale)
    """
    z1 = X @ W1 + b1
    a1 = sigmoid(z1)
    z2 = a1 @ W2 + b2
    a2 = sigmoid(z2)
    # On garde tout en mémoire (le "cache"), on en aura besoin pour la backprop
    cache = {"z1": z1, "a1": a1, "z2": z2, "a2": a2}
    return a2, cache


# ============================================================
# 5. FONCTION DE COÛT (loss)
# ============================================================
def binary_cross_entropy(y_true, y_pred):
    """
    Mesure à quel point les prédictions sont "loin" de la vérité.
    Plus la prédiction est proche de la vraie valeur, plus la loss est basse.
    epsilon évite le log(0) qui donnerait une erreur.
    """
    epsilon = 1e-8
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    loss = -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
    return loss


# ============================================================
# 6. BACKWARD PASS (rétropropagation)
# ============================================================
# C'est LE cœur du deep learning : on calcule comment chaque poids
# a contribué à l'erreur, en remontant du dernier layer vers le premier
# (via la règle de dérivation en chaîne / "chain rule").
def backward(X, y, cache, W2):
    m = X.shape[0]  # nombre d'exemples
    a1, a2 = cache["a1"], cache["a2"]

    # --- Gradient de la couche de sortie ---
    # Pour BCE + sigmoid, la dérivée se simplifie magnifiquement en (a2 - y)
    dz2 = a2 - y
    dW2 = (a1.T @ dz2) / m
    db2 = np.sum(dz2, axis=0, keepdims=True) / m

    # --- Gradient de la couche cachée (chain rule) ---
    da1 = dz2 @ W2.T
    dz1 = da1 * sigmoid_derivative(a1)
    dW1 = (X.T @ dz1) / m
    db1 = np.sum(dz1, axis=0, keepdims=True) / m

    grads = {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2}
    return grads


# ============================================================
# 7. ENTRAÎNEMENT (descente de gradient)
# ============================================================
learning_rate = 1.0
n_epochs = 5000

print("\n--- Début de l'entraînement ---")
loss_history = []
for epoch in range(n_epochs):
    # 1. Forward pass : on calcule la prédiction actuelle
    y_pred, cache = forward(X, W1, b1, W2, b2)

    # 2. On calcule la loss (juste pour l'affichage/suivi)
    loss = binary_cross_entropy(y, y_pred)
    loss_history.append(loss)

    # 3. Backward pass : on calcule les gradients
    grads = backward(X, y, cache, W2)

    # 4. Mise à jour des poids : on descend dans la direction opposée au gradient
    #    (le gradient indique la direction de plus forte MONTÉE de l'erreur,
    #    donc on soustrait pour aller vers le minimum)
    W1 -= learning_rate * grads["dW1"]
    b1 -= learning_rate * grads["db1"]
    W2 -= learning_rate * grads["dW2"]
    b2 -= learning_rate * grads["db2"]

    if epoch % 1000 == 0:
        print(f"Epoch {epoch:5d} | Loss : {loss:.4f}")

print(f"Epoch {n_epochs:5d} | Loss finale : {loss:.4f}")

# ============================================================
# 8. VÉRIFICATION DES RÉSULTATS
# ============================================================
y_pred_final, _ = forward(X, W1, b1, W2, b2)
print("\n--- Résultats finaux ---")
for i in range(len(X)):
    print(f"Entrée {X[i]} -> Prédit : {y_pred_final[i][0]:.4f} "
          f"(arrondi: {round(y_pred_final[i][0])}) | Vrai : {y[i][0]}")


def save_loss_figure(losses, output_path):
    """Sauvegarde la courbe issue de l'entrainement qui vient de s'executer."""
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = np.arange(1, len(losses) + 1)

    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(epochs, losses, color="#2563EB", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    left = ax.get_position().x0
    fig.suptitle(
        "Courbe de loss - reseau XOR",
        x=left,
        y=0.97,
        ha="left",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        left,
        0.89,
        "Binary cross-entropy sur 5 000 epochs, seed 42",
        color="#4B5563",
        fontsize=10,
    )
    fig.savefig(output_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Figure enregistree dans : {output_path}")


parser = argparse.ArgumentParser(description="Entraine un reseau NumPy sur XOR.")
parser.add_argument("--save-figure", type=Path)
args = parser.parse_args()
if args.save_figure:
    save_loss_figure(loss_history, args.save_figure)
