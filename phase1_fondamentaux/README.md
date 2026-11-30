# Phase 1 - Fondamentaux

Objectif : comprendre les bases d'un réseau de neurones avant d'utiliser
des architectures plus avancées.

## Ce que tu apprends

- représenter des données avec des matrices ;
- faire une propagation avant ;
- mesurer l'erreur avec une loss ;
- calculer les gradients par rétropropagation ;
- mettre à jour les poids avec la descente de gradient ;
- comparer une implémentation manuelle NumPy avec PyTorch.

## Fichiers principaux

- `01_reseau_from_scratch_numpy.py` : réseau de neurones implémenté à la main.
- `02_reseau_pytorch.py` : même logique avec PyTorch et autograd.
- `03_experience_seeds_numpy.py` : stabilité du réseau sur plusieurs initialisations.
- `exercices/` : exercices AND / OR / XOR, deux couches cachées, PyTorch.

## Commandes utiles

```bash
python phase1_fondamentaux/01_reseau_from_scratch_numpy.py
python phase1_fondamentaux/02_reseau_pytorch.py
python phase1_fondamentaux/03_experience_seeds_numpy.py
python phase1_fondamentaux/exercices/01_portes_logiques_numpy.py
python phase1_fondamentaux/exercices/02_deux_couches_cachees_numpy.py
python phase1_fondamentaux/exercices/03_deux_couches_cachees_pytorch.py
```

## À retenir

- XOR montre pourquoi une couche cachée est utile.
- Le nombre de neurones contrôle la capacité du modèle.
- Le learning rate contrôle la taille des pas d'apprentissage.
- PyTorch remplace le backward manuel par `loss.backward()`.

## Stabilité selon la seed

Avec les seeds `1, 7, 21, 42, 99`, les cinq entraînements atteignent 100%
d'accuracy sur XOR. La loss finale moyenne est de `0.001980`, avec un
écart-type de `0.000400`. Cela montre une initialisation stable pour cette
configuration pédagogique, sans constituer une preuve sur des données réelles.
