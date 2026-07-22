"""
Exercice 1 - Adapter le reseau NumPy a AND / OR / XOR.

Le but est de changer les donnees, pas toute l'architecture.
Commence par modifier seulement PROBLEME.
"""

import numpy as np

np.random.seed(42)

# Change cette ligne : "OR", "AND" ou "XOR"
PROBLEME = "XOR"

X = np.array(
    [
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1],
    ]
)

if PROBLEME == "AND":
    y = np.array([[0], [0], [0], [1]])
elif PROBLEME == "OR":
    y = np.array([[0], [1], [1], [1]])
elif PROBLEME == "XOR":
    y = np.array([[0], [1], [1], [0]])
else:
    raise ValueError('PROBLEME doit valoir "AND", "OR" ou "XOR"')


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def sigmoid_derivative(a):
    return a * (1 - a)


def binary_cross_entropy(y_true, y_pred):
    epsilon = 1e-8
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


def forward(X, W1, b1, W2, b2):
    z1 = X @ W1 + b1
    a1 = sigmoid(z1)
    z2 = a1 @ W2 + b2
    a2 = sigmoid(z2)
    return a2, {"a1": a1, "a2": a2}


def backward(X, y, cache, W2):
    m = X.shape[0]
    a1 = cache["a1"]
    a2 = cache["a2"]

    dz2 = a2 - y
    dW2 = (a1.T @ dz2) / m
    db2 = np.sum(dz2, axis=0, keepdims=True) / m

    da1 = dz2 @ W2.T
    dz1 = da1 * sigmoid_derivative(a1)
    dW1 = (X.T @ dz1) / m
    db1 = np.sum(dz1, axis=0, keepdims=True) / m

    return {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2}


n_input = 2
n_hidden = 4
n_output = 1

W1 = np.random.randn(n_input, n_hidden) * 0.5
b1 = np.zeros((1, n_hidden))
W2 = np.random.randn(n_hidden, n_output) * 0.5
b2 = np.zeros((1, n_output))

learning_rate = 1.0
n_epochs = 5000

print(f"--- Entrainement du probleme {PROBLEME} ---")
for epoch in range(n_epochs):
    y_pred, cache = forward(X, W1, b1, W2, b2)
    loss = binary_cross_entropy(y, y_pred)
    grads = backward(X, y, cache, W2)

    W1 -= learning_rate * grads["dW1"]
    b1 -= learning_rate * grads["db1"]
    W2 -= learning_rate * grads["dW2"]
    b2 -= learning_rate * grads["db2"]

    if epoch % 1000 == 0:
        print(f"Epoch {epoch:5d} | Loss : {loss:.4f}")

y_pred_final, _ = forward(X, W1, b1, W2, b2)

print(f"Epoch {n_epochs:5d} | Loss finale : {loss:.4f}")
print("\n--- Resultats finaux ---")
for i in range(len(X)):
    pred = y_pred_final[i][0]
    print(f"Entree {X[i]} -> predit : {pred:.4f} (arrondi: {round(pred)}) | vrai : {y[i][0]}")

print("\nA toi de jouer : change PROBLEME en AND, puis en XOR.")
