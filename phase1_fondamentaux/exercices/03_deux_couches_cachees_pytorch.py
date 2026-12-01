"""
Exercise 3 - Add a second hidden layer with PyTorch.

Goal:
Compare with the NumPy exercise `02_deux_couches_cachees_numpy.py`.

Here, backpropagation is no longer coded by hand:
    - loss.backward() computes the gradients
    - optimizer.step() updates the weights
"""

import torch
import torch.nn as nn

torch.manual_seed(42)

X = torch.tensor(
    [
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
    ]
)
y = torch.tensor([[0.0], [1.0], [1.0], [0.0]])


class ReseauXORDeuxCouches(nn.Module):
    def __init__(self, n_input=2, n_hidden1=4, n_hidden2=4, n_output=1):
        super().__init__()
        self.couche1 = nn.Linear(n_input, n_hidden1)
        self.couche2 = nn.Linear(n_hidden1, n_hidden2)
        self.couche3 = nn.Linear(n_hidden2, n_output)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.sigmoid(self.couche1(x))
        x = self.sigmoid(self.couche2(x))
        x = self.sigmoid(self.couche3(x))
        return x


model = ReseauXORDeuxCouches(n_hidden1=4, n_hidden2=4)

criterion = nn.BCELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=1.0)

n_epochs = 8000

print("--- XOR training with two hidden layers (PyTorch) ---")
for epoch in range(n_epochs):
    y_pred = model(X)
    loss = criterion(y_pred, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 1000 == 0:
        print(f"Epoch {epoch:5d} | Loss : {loss.item():.4f}")

print(f"Epoch {n_epochs:5d} | Final loss: {loss.item():.4f}")

with torch.no_grad():
    y_pred_final = model(X)

print("\n--- Final results ---")
for i in range(len(X)):
    pred = y_pred_final[i][0].item()
    print(
        f"Input {X[i].tolist()} -> predicted: {pred:.4f} "
        f"(rounded: {round(pred)}) | true: {int(y[i][0].item())}"
    )

print("\nYour turn: change n_hidden1, n_hidden2 or the optimiser's lr.")
