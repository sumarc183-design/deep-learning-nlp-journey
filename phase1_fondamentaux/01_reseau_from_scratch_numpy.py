"""
PHASE 1 - Step 1: Neural network from scratch with NumPy
================================================================

Goal: understand WHAT REALLY HAPPENS inside a neural network, without the
magic of PyTorch/TensorFlow. We code by hand:
    1. The forward pass
    2. The cost function (loss)
    3. The backward pass (backpropagation / backprop)
    4. Gradient descent

Task: simple binary classification (XOR) - a classic problem that NEEDS a
hidden layer (a linear model alone cannot solve XOR, which makes it an
excellent teaching example).
"""

import argparse
from pathlib import Path

import numpy as np

np.random.seed(42)

# ============================================================
# 1. THE DATA
# ============================================================
# The XOR problem: output = 1 if the two inputs are different
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
])
y = np.array([[0], [1], [1], [0]])  # XOR(0,0)=0, XOR(0,1)=1, etc.

print("Input data (X):")
print(X)
print("Targets (y):")
print(y)

# ============================================================
# 2. NETWORK ARCHITECTURE
# ============================================================
# 2 inputs -> 4 hidden neurons (with sigmoid) -> 1 output (with sigmoid)
n_input = 2
n_hidden = 4
n_output = 1

# Weight and bias initialisation
# W1: weights between the input layer and the hidden layer
# b1: hidden layer bias
# W2: weights between the hidden layer and the output
# b2: output bias
W1 = np.random.randn(n_input, n_hidden) * 0.5
b1 = np.zeros((1, n_hidden))
W2 = np.random.randn(n_hidden, n_output) * 0.5
b2 = np.zeros((1, n_output))


# ============================================================
# 3. FONCTIONS D'ACTIVATION
# ============================================================
def sigmoid(z):
    """Sigmoid function: squashes any value between 0 and 1."""
    return 1 / (1 + np.exp(-z))


def sigmoid_derivative(a):
    """
    Derivative of the sigmoid, expressed in terms of the OUTPUT a=sigmoid(z).
    It is a classic trick: sigmoid'(z) = sigmoid(z) * (1 - sigmoid(z))
    It avoids recomputing sigmoid(z) during backprop.
    """
    return a * (1 - a)


# ============================================================
# 4. FORWARD PASS
# ============================================================
def forward(X, W1, b1, W2, b2):
    """
    Computes the network output step by step.

    z1 = X . W1 + b1     -> linear combination (hidden layer)
    a1 = sigmoid(z1)      -> non-linear activation (hidden layer)
    z2 = a1 . W2 + b2     -> linear combination (output layer)
    a2 = sigmoid(z2)      -> non-linear activation (final output)
    """
    z1 = X @ W1 + b1
    a1 = sigmoid(z1)
    z2 = a1 @ W2 + b2
    a2 = sigmoid(z2)
    # Keep everything in memory (the "cache"), backprop will need it
    cache = {"z1": z1, "a1": a1, "z2": z2, "a2": a2}
    return a2, cache


# ============================================================
# 5. COST FUNCTION (loss)
# ============================================================
def binary_cross_entropy(y_true, y_pred):
    """
    Measures how "far" the predictions are from the truth.
    The closer the prediction is to the true value, the lower the loss.
    epsilon avoids log(0), which would raise an error.
    """
    epsilon = 1e-8
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    loss = -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
    return loss


# ============================================================
# 6. BACKWARD PASS (backpropagation)
# ============================================================
# This is THE heart of deep learning: we compute how much each weight
# contributed to the error, going back from the last layer to the first
# (through the chain rule).
def backward(X, y, cache, W2):
    m = X.shape[0]  # number of examples
    a1, a2 = cache["a1"], cache["a2"]

    # --- Output layer gradient ---
    # For BCE + sigmoid, the derivative simplifies beautifully into (a2 - y)
    dz2 = a2 - y
    dW2 = (a1.T @ dz2) / m
    db2 = np.sum(dz2, axis=0, keepdims=True) / m

    # --- Hidden layer gradient (chain rule) ---
    da1 = dz2 @ W2.T
    dz1 = da1 * sigmoid_derivative(a1)
    dW1 = (X.T @ dz1) / m
    db1 = np.sum(dz1, axis=0, keepdims=True) / m

    grads = {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2}
    return grads


# ============================================================
# 7. TRAINING (gradient descent)
# ============================================================
learning_rate = 1.0
n_epochs = 5000

print("\n--- Training start ---")
loss_history = []
for epoch in range(n_epochs):
    # 1. Forward pass: compute the current prediction
    y_pred, cache = forward(X, W1, b1, W2, b2)

    # 2. Compute the loss (only for display/tracking)
    loss = binary_cross_entropy(y, y_pred)
    loss_history.append(loss)

    # 3. Backward pass: compute the gradients
    grads = backward(X, y, cache, W2)

    # 4. Weight update: step in the direction opposite to the gradient
    #    (the gradient points to the direction of steepest INCREASE of the error,
    #    so we subtract to move towards the minimum)
    W1 -= learning_rate * grads["dW1"]
    b1 -= learning_rate * grads["db1"]
    W2 -= learning_rate * grads["dW2"]
    b2 -= learning_rate * grads["db2"]

    if epoch % 1000 == 0:
        print(f"Epoch {epoch:5d} | Loss : {loss:.4f}")

print(f"Epoch {n_epochs:5d} | Final loss: {loss:.4f}")

# ============================================================
# 8. CHECKING THE RESULTS
# ============================================================
y_pred_final, _ = forward(X, W1, b1, W2, b2)
print("\n--- Final results ---")
for i in range(len(X)):
    print(f"Input {X[i]} -> Predicted: {y_pred_final[i][0]:.4f} "
          f"(rounded: {round(y_pred_final[i][0])}) | True: {y[i][0]}")


def save_loss_figure(losses, output_path):
    """Saves the curve from the training run that just finished."""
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
        "Loss curve - XOR network",
        x=left,
        y=0.97,
        ha="left",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        left,
        0.89,
        "Binary cross-entropy over 5,000 epochs, seed 42",
        color="#4B5563",
        fontsize=10,
    )
    fig.savefig(output_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Figure saved to: {output_path}")


parser = argparse.ArgumentParser(description="Trains a NumPy network on XOR.")
parser.add_argument("--save-figure", type=Path)
args = parser.parse_args()
if args.save_figure:
    save_loss_figure(loss_history, args.save_figure)
