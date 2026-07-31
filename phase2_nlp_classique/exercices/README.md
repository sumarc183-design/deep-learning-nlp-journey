# Exercices Phase 2

Objectif : passer du petit corpus pedagogique a des donnees plus proches
d'un vrai projet NLP.

## Exercice 1 - Pipeline BoW + regression logistique sur un vrai dataset

Fichier :

```bash
python phase2_nlp_classique/exercices/01_bow_allocine_dataset.py
```

Ce que tu vas faire :

1. Charger le dataset francais `tblard/allocine`.
2. Transformer les avis de films en vecteurs Bag of Words.
3. Entrainer une regression logistique.
4. Mesurer l'accuracy sur un vrai jeu de test.
5. Regarder quels mots poussent le plus vers negatif ou positif.

Premiere execution :

```bash
python phase2_nlp_classique/exercices/01_bow_allocine_dataset.py --max-train 100 --max-test 50
```

Puis augmente la taille :

```bash
python phase2_nlp_classique/exercices/01_bow_allocine_dataset.py --max-train 5000 --max-test 1000
```

Puis, si ton PC suit :

```bash
python phase2_nlp_classique/exercices/01_bow_allocine_dataset.py --max-train 20000 --max-test 5000
```

Question a comprendre :

- Est-ce que plus de donnees donne une meilleure accuracy ?
- Est-ce que les mots les plus positifs/negatifs semblent logiques ?
- Est-ce que la representation Bag of Words limite le classifieur, meme avec plus de donnees ?

## Exercice 2 - Unigrams vs bigrams

Fichier :

```bash
python phase2_nlp_classique/exercices/02_comparer_unigrams_bigrams.py
```

Ce que tu vas faire :

1. Entrainer un modele avec des mots seuls (`unigrams`).
2. Entrainer un deuxieme modele avec mots seuls + paires de mots (`bigrams`).
3. Comparer les predictions sur des phrases avec negation.

Question a comprendre :

- Pourquoi `pas bon` est plus informatif que `pas` et `bon` separes ?
- Pourquoi les n-grams ameliorent parfois une baseline simple ?
