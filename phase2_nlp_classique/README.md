# Phase 2 - NLP classique

Objectif : apprendre comment representer du texte et construire des
modeles NLP simples avant les Transformers.

## Ce que tu apprends

- tokeniser du texte ;
- transformer des phrases en vecteurs ;
- construire une representation Bag of Words et l'associer a une regression logistique ;
- apprendre des embeddings ;
- utiliser un LSTM pour lire une phrase dans l'ordre ;
- evaluer sur un vrai dataset avec Allocine.

## Organisation

- `src/` : scripts pedagogiques principaux.
- `notebooks/` : exploration executable du corpus pedagogique (classes,
  longueurs, frequences et visualisations).
- `data/` : donnees locales ignorees par Git si volumineuses.
- `exercices/` : exercices sur vrais datasets et n-grams.

## Commandes utiles

```bash
python phase2_nlp_classique/src/01_bag_of_words_baseline.py
python phase2_nlp_classique/src/02_embeddings_explained.py
python phase2_nlp_classique/src/03_lstm_classification.py
python phase2_nlp_classique/exercices/01_bow_allocine_dataset.py --max-train 5000 --max-test 1000
python phase2_nlp_classique/exercices/02_comparer_unigrams_bigrams.py
```

## A retenir

- La representation Bag of Words est simple, rapide et interpretable ; la
  prediction vient du classifieur place apres elle.
- Les embeddings donnent un vecteur dense a chaque mot.
- Le LSTM lit les tokens dans l'ordre.
- Les bigrams aident a capturer des expressions comme `pas bon`.
- Un vrai dataset donne une evaluation plus realiste qu'un corpus jouet.
