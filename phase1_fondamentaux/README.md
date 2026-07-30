# Phase 1 - Fondamentaux

Objectif : comprendre les bases d'un reseau de neurones avant d'utiliser
des architectures plus avancees.

## Ce que tu apprends

- representer des donnees avec des matrices ;
- faire une propagation avant ;
- mesurer l'erreur avec une loss ;
- calculer les gradients par retropropagation ;
- mettre a jour les poids avec la descente de gradient ;
- comparer une implementation manuelle NumPy avec PyTorch.

## Fichiers principaux

- `01_reseau_from_scratch_numpy.py` : reseau de neurones implemente a la main.
- `02_reseau_pytorch.py` : meme logique avec PyTorch et autograd.
- `03_experience_seeds_numpy.py` : stabilite du reseau sur plusieurs initialisations.
- `exercices/` : exercices AND / OR / XOR, deux couches cachees, PyTorch.

## Commandes utiles

```bash
python phase1_fondamentaux/01_reseau_from_scratch_numpy.py
python phase1_fondamentaux/02_reseau_pytorch.py
python phase1_fondamentaux/03_experience_seeds_numpy.py
python phase1_fondamentaux/exercices/01_portes_logiques_numpy.py
python phase1_fondamentaux/exercices/02_deux_couches_cachees_numpy.py
python phase1_fondamentaux/exercices/03_deux_couches_cachees_pytorch.py
```

## A retenir

- XOR montre pourquoi une couche cachee est utile.
- Le nombre de neurones controle la capacite du modele.
- Le learning rate controle la taille des pas d'apprentissage.
- PyTorch remplace le backward manuel par `loss.backward()`.

## Stabilite selon la seed

Avec les seeds `1, 7, 21, 42, 99`, les cinq entrainements atteignent 100%
d'accuracy sur XOR. La loss finale moyenne est de `0.001980`, avec un
ecart-type de `0.000400`. Cela montre une initialisation stable pour cette
configuration pedagogique, sans constituer une preuve sur des donnees reelles.
