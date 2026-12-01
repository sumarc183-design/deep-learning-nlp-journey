"""
PHASE 1 - Step 2: The same network, but in PyTorch
=====================================================

Compare this file with the previous one (01_reseau_from_scratch_numpy.py).
Everything we coded by hand (forward, backward, gradients, weight update)
is done automatically by PyTorch through autograd.

The idea is NOT "PyTorch is better", but: "now I know EXACTLY what these few
lines do internally".
"""

import torch
import torch.nn as nn

torch.manual_seed(42)

# ============================================================
# 1. THE DATA (identical to the NumPy version)
# ============================================================
X = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
y = torch.tensor([[0.], [1.], [1.], [0.]])

# ============================================================
# 2. THE MODEL
# ============================================================
# EXACT equivalent of: W1, b1, sigmoid, W2, b2, sigmoid
# nn.Linear automatically computes (X @ W + b), with W and b initialised
# and tracked by autograd (the system that computes the gradients for us)
class ReseauXOR(nn.Module):
    def __init__(self, n_input=2, n_hidden=4, n_output=1):
        super().__init__()
        self.couche1 = nn.Linear(n_input, n_hidden)   # equivalent to W1, b1
        self.couche2 = nn.Linear(n_hidden, n_output)  # equivalent to W2, b2
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # EXACTLY the same sequence as the forward() function in NumPy
        z1 = self.couche1(x)
        a1 = self.sigmoid(z1)
        z2 = self.couche2(a1)
        a2 = self.sigmoid(z2)
        return a2


model = ReseauXOR()

# ============================================================
# 3. LOSS AND OPTIMISER
# ============================================================
# BCELoss = exactly our hand-coded binary_cross_entropy
criterion = nn.BCELoss()

# SGD = Stochastic Gradient Descent = exactly our loop
# "W -= learning_rate * gradient"
optimizer = torch.optim.SGD(model.parameters(), lr=1.0)

# ============================================================
# 4. TRAINING
# ============================================================
n_epochs = 5000

print("--- Training start (PyTorch) ---")
for epoch in range(n_epochs):
    # 1. Forward pass
    y_pred = model(X)

    # 2. Compute the loss
    loss = criterion(y_pred, y)

    # 3. Backward pass - THE BIG DIFFERENCE from NumPy:
    #    loss.backward() computes ALL the gradients automatically
    #    (it is the equivalent of our hand-coded backward() function)
    optimizer.zero_grad()  # reset the gradients to zero before recomputing them
    loss.backward()

    # 4. Weight update - equivalent to our "W -= lr * dW" lines
    optimizer.step()

    if epoch % 1000 == 0:
        print(f"Epoch {epoch:5d} | Loss : {loss.item():.4f}")

print(f"Epoch {n_epochs:5d} | Final loss: {loss.item():.4f}")

# ============================================================
# 5. CHECK
# ============================================================
with torch.no_grad():  # no need to compute gradients just to predict
    y_pred_final = model(X)

print("\n--- Final results ---")
for i in range(len(X)):
    pred = y_pred_final[i][0].item()
    print(f"Input {X[i].tolist()} -> Predicted: {pred:.4f} "
          f"(rounded: {round(pred)}) | True: {int(y[i][0].item())}")

# ============================================================
# SUMMARY OF CORRESPONDENCES NumPy <-> PyTorch
# ============================================================
"""
| Concept                  | NumPy (manual)                | PyTorch (automatic)          |
|---------------------------|-------------------------------|-------------------------------|
| Weights/biases             | np.random.randn, np.zeros    | nn.Linear(...)                |
| Forward pass                | hand-coded forward()          | model(X) / self.forward(x)   |
| Sigmoid                     | hand-coded sigmoid()          | nn.Sigmoid()                  |
| Loss                        | hand-coded binary_cross_entropy() | nn.BCELoss()              |
| Gradient computation (backprop) | hand-coded backward()     | loss.backward() (autograd) |
| Weight update               | W -= lr * dW (manual loop)    | optimizer.step()             |
"""
