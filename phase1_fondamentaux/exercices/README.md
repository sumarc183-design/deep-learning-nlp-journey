# Phase 1 exercises

Goal: work with the building blocks seen in the base scripts yourself.

## Exercise 1 - AND / OR with NumPy

File:

```bash
python phase1_fondamentaux/exercices/01_portes_logiques_numpy.py
```

To do:

1. Run the script as is.
2. Change `PROBLEME = "OR"` to `PROBLEME = "AND"`.
3. Run it again and compare the final loss.
4. Also try `PROBLEME = "XOR"` to see why XOR is harder.

To understand:

- AND and OR are linearly separable.
- XOR is not, so it really needs a useful hidden layer.

## Exercise 2 - Add a second hidden layer

File:

```bash
python phase1_fondamentaux/exercices/02_deux_couches_cachees_numpy.py
```

To do:

1. Run the script.
2. Change `n_hidden1` and `n_hidden2`.
3. Observe the effect on the loss and the predictions.
4. Compare with the original script `01_reseau_from_scratch_numpy.py`.

To understand:

- Adding a layer gives the model more capacity.
- But more capacity does not always guarantee better learning: a good
  initialisation, a suitable learning rate and enough epochs are needed too.

## Exercise 3 - The same idea with PyTorch

File:

```bash
python phase1_fondamentaux/exercices/03_deux_couches_cachees_pytorch.py
```

To do:

1. Run the script.
2. Compare with the NumPy version of exercise 2.
3. Spot the three important lines:
   `optimizer.zero_grad()`, `loss.backward()`, `optimizer.step()`.
4. Change `n_hidden1`, `n_hidden2` or `lr` to redo the same experiments as
   with NumPy.
