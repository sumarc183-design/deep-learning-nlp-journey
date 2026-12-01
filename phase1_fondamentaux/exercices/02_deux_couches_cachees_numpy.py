"""
Exercise 2 - Add a second hidden layer in NumPy.

Architecture:
    2 inputs -> hidden layer 1 -> hidden layer 2 -> output

We take XOR again, then add the W2/b2 weights for the second hidden layer
and W3/b3 for the output.
"""

import numpy as np

np.random.seed(42)

X = np.array(
    [
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1],
    ]
)
y = np.array([[0], [1], [1], [0]])


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def sigmoid_derivative(a):
    return a * (1 - a)


def binary_cross_entropy(y_true, y_pred):
    epsilon = 1e-8
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


def forward(X, W1, b1, W2, b2, W3, b3):
    z1 = X @ W1 + b1
    a1 = sigmoid(z1)

    z2 = a1 @ W2 + b2
    a2 = sigmoid(z2)

    z3 = a2 @ W3 + b3
    a3 = sigmoid(z3)

    return a3, {"a1": a1, "a2": a2, "a3": a3}


def backward(X, y, cache, W2, W3):
    m = X.shape[0]
    a1 = cache["a1"]
    a2 = cache["a2"]
    a3 = cache["a3"]

    # Output layer
    dz3 = a3 - y
    dW3 = (a2.T @ dz3) / m
    db3 = np.sum(dz3, axis=0, keepdims=True) / m

    # Second hidden layer
    da2 = dz3 @ W3.T
    dz2 = da2 * sigmoid_derivative(a2)
    dW2 = (a1.T @ dz2) / m
    db2 = np.sum(dz2, axis=0, keepdims=True) / m

    # First hidden layer
    da1 = dz2 @ W2.T
    dz1 = da1 * sigmoid_derivative(a1)
    dW1 = (X.T @ dz1) / m
    db1 = np.sum(dz1, axis=0, keepdims=True) / m

    return {
        "dW1": dW1,
        "db1": db1,
        "dW2": dW2,
        "db2": db2,
        "dW3": dW3,
        "db3": db3,
    }


n_input = 2
n_hidden1 = 4
n_hidden2 = 4
n_output = 1

W1 = np.random.randn(n_input, n_hidden1) * 0.5
b1 = np.zeros((1, n_hidden1))
W2 = np.random.randn(n_hidden1, n_hidden2) * 0.5
b2 = np.zeros((1, n_hidden2))
W3 = np.random.randn(n_hidden2, n_output) * 0.5
b3 = np.zeros((1, n_output))

learning_rate = 1
n_epochs = 8000

print("--- XOR training with two hidden layers ---")
for epoch in range(n_epochs):
    y_pred, cache = forward(X, W1, b1, W2, b2, W3, b3)
    loss = binary_cross_entropy(y, y_pred)
    grads = backward(X, y, cache, W2, W3)

    W1 -= learning_rate * grads["dW1"]
    b1 -= learning_rate * grads["db1"]
    W2 -= learning_rate * grads["dW2"]
    b2 -= learning_rate * grads["db2"]
    W3 -= learning_rate * grads["dW3"]
    b3 -= learning_rate * grads["db3"]

    if epoch % 1000 == 0:
        print(f"Epoch {epoch:5d} | Loss : {loss:.4f}")

y_pred_final, _ = forward(X, W1, b1, W2, b2, W3, b3)

print(f"Epoch {n_epochs:5d} | Final loss: {loss:.4f}")
print("\n--- Final results ---")
for i in range(len(X)):
    pred = y_pred_final[i][0]
    print(f"Input {X[i]} -> predicted: {pred:.4f} (rounded: {round(pred)}) | true: {y[i][0]}")

print("\nYour turn: change n_hidden1, n_hidden2, learning_rate or n_epochs.")
