# Exercices Phase 1

Objectif : manipuler toi-même les briques vues dans les scripts de base.

## Exercice 1 - AND / OR avec NumPy

Fichier :

```bash
python phase1_fondamentaux/exercices/01_portes_logiques_numpy.py
```

À faire :

1. Lance le script tel quel.
2. Change `PROBLEME = "OR"` en `PROBLEME = "AND"`.
3. Relance et compare la loss finale.
4. Essaie aussi `PROBLEME = "XOR"` pour voir pourquoi XOR est plus difficile.

Question à comprendre :

- AND et OR sont linéairement séparables.
- XOR ne l'est pas, donc il a vraiment besoin d'une couche cachée utile.

## Exercice 2 - Ajouter une deuxième couche cachée

Fichier :

```bash
python phase1_fondamentaux/exercices/02_deux_couches_cachees_numpy.py
```

À faire :

1. Lance le script.
2. Modifie `n_hidden1` et `n_hidden2`.
3. Observe l'effet sur la loss et les prédictions.
4. Compare avec le script original `01_reseau_from_scratch_numpy.py`.

Question à comprendre :

- Ajouter une couche donne plus de capacité au modèle.
- Mais plus de capacité ne garantit pas toujours un meilleur apprentissage :
  il faut aussi une bonne initialisation, un learning rate adapté et assez
  d'epochs.

## Exercice 3 - Même idée avec PyTorch

Fichier :

```bash
python phase1_fondamentaux/exercices/03_deux_couches_cachees_pytorch.py
```

À faire :

1. Lance le script.
2. Compare avec la version NumPy de l'exercice 2.
3. Repère les trois lignes importantes :
   `optimizer.zero_grad()`, `loss.backward()`, `optimizer.step()`.
4. Modifie `n_hidden1`, `n_hidden2` ou le `lr` pour refaire les mêmes
   expériences que dans NumPy.
