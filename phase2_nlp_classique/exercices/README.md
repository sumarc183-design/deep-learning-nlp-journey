# Exercices Phase 2

Objectif : passer du petit corpus pédagogique à des données plus proches
d'un vrai projet NLP.

## Exercice 1 - Pipeline BoW + régression logistique sur un vrai dataset

Fichier :

```bash
python phase2_nlp_classique/exercices/01_bow_allocine_dataset.py
```

Ce que tu vas faire :

1. Charger le dataset français `tblard/allocine`.
2. Transformer les avis de films en vecteurs Bag of Words.
3. Entraîner une régression logistique.
4. Mesurer l'accuracy sur un vrai jeu de test.
5. Regarder quels mots poussent le plus vers négatif ou positif.

Première exécution :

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

Question à comprendre :

- Est-ce que plus de données donne une meilleure accuracy ?
- Est-ce que les mots les plus positifs/negatifs semblent logiques ?
- Est-ce que la représentation Bag of Words limite le classifieur, même avec plus de données ?

## Exercice 2 - Unigrams vs bigrams

Fichier :

```bash
python phase2_nlp_classique/exercices/02_comparer_unigrams_bigrams.py
```

Ce que tu vas faire :

1. Entraîner un modèle avec des mots seuls (`unigrams`).
2. Entraîner un deuxième modèle avec mots seuls + paires de mots (`bigrams`).
3. Comparer les prédictions sur des phrases avec négation.

Question à comprendre :

- Pourquoi `pas bon` est plus informatif que `pas` et `bon` séparés ?
- Pourquoi les n-grams améliorent parfois une baseline simple ?
