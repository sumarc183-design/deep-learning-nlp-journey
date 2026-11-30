# Phase 2 - NLP classique

Objectif : apprendre comment représenter du texte et construire des
modèles NLP simples avant les Transformers.

## Ce que tu apprends

- tokeniser du texte ;
- transformer des phrases en vecteurs ;
- construire une représentation Bag of Words et l'associer à une régression logistique ;
- apprendre des embeddings ;
- utiliser un LSTM pour lire une phrase dans l'ordre ;
- évaluer sur un vrai dataset avec Allociné.

## Organisation

- `src/` : scripts pédagogiques principaux.
- `notebooks/` : exploration exécutable du corpus pédagogique (classes,
  longueurs, fréquences et visualisations).
- `data/` : données locales ignorées par Git si volumineuses.
- `exercices/` : exercices sur vrais datasets et n-grams.

## Commandes utiles

```bash
python phase2_nlp_classique/src/01_bag_of_words_baseline.py
python phase2_nlp_classique/src/02_embeddings_explained.py
python phase2_nlp_classique/src/03_lstm_classification.py
python phase2_nlp_classique/exercices/01_bow_allocine_dataset.py --max-train 5000 --max-test 1000
python phase2_nlp_classique/exercices/02_comparer_unigrams_bigrams.py
```

## À retenir

- La représentation Bag of Words est simple, rapide et interprétable ; la
  prédiction vient du classifieur place après elle.
- Les embeddings donnent un vecteur dense à chaque mot.
- Le LSTM lit les tokens dans l'ordre.
- Les bigrams aident à capturer des expressions comme `pas bon`.
- Un vrai dataset donne une évaluation plus réaliste qu'un corpus jouet.
