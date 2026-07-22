"""
Exercice 3 - Ajouter une deuxieme couche cachee avec PyTorch.

Objectif :
Comparer avec l'exercice NumPy `02_deux_couches_cachees_numpy.py`.

Ici, on ne code plus la retropropagation a la main :
    - loss.backward() calcule les gradients
    - optimizer.step() met les poids a jour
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

print("--- Entrainement XOR avec deux couches cachees (PyTorch) ---")
for epoch in range(n_epochs):
    y_pred = model(X)
    loss = criterion(y_pred, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 1000 == 0:
        print(f"Epoch {epoch:5d} | Loss : {loss.item():.4f}")

print(f"Epoch {n_epochs:5d} | Loss finale : {loss.item():.4f}")

with torch.no_grad():
    y_pred_final = model(X)

print("\n--- Resultats finaux ---")
for i in range(len(X)):
    pred = y_pred_final[i][0].item()
    print(
        f"Entree {X[i].tolist()} -> predit : {pred:.4f} "
        f"(arrondi: {round(pred)}) | vrai : {int(y[i][0].item())}"
    )

print("\nA toi de jouer : change n_hidden1, n_hidden2 ou le lr de l'optimiseur.")
