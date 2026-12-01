# Phase 1 - Fundamentals

Goal: understand the basics of a neural network before using more advanced
architectures.

## What you learn

- represent data with matrices;
- run a forward pass;
- measure the error with a loss;
- compute the gradients by backpropagation;
- update the weights with gradient descent;
- compare a manual NumPy implementation with PyTorch.

## Main files

- `01_reseau_from_scratch_numpy.py`: neural network implemented by hand.
- `02_reseau_pytorch.py`: the same logic with PyTorch and autograd.
- `03_experience_seeds_numpy.py`: network stability over several initialisations.
- `exercices/`: AND / OR / XOR, two hidden layers, PyTorch exercises.

## Useful commands

```bash
python phase1_fondamentaux/01_reseau_from_scratch_numpy.py
python phase1_fondamentaux/02_reseau_pytorch.py
python phase1_fondamentaux/03_experience_seeds_numpy.py
python phase1_fondamentaux/exercices/01_portes_logiques_numpy.py
python phase1_fondamentaux/exercices/02_deux_couches_cachees_numpy.py
python phase1_fondamentaux/exercices/03_deux_couches_cachees_pytorch.py
```

## Key takeaways

- XOR shows why a hidden layer is useful.
- The number of neurons controls the model's capacity.
- The learning rate controls the size of the learning steps.
- PyTorch replaces the manual backward pass with `loss.backward()`.

## Stability across seeds

With seeds `1, 7, 21, 42, 99`, the five trainings reach 100% accuracy on XOR.
The mean final loss is `0.001980`, with a standard deviation of `0.000400`.
This shows a stable initialisation for this teaching configuration, without
being evidence about real data.
