# Phase 2 - Classical NLP

Goal: learn how to represent text and build simple NLP models before
Transformers.

## What you learn

- tokenise text;
- turn sentences into vectors;
- build a Bag of Words representation and pair it with a logistic regression;
- learn embeddings;
- use an LSTM to read a sentence in order;
- evaluate on a real dataset with Allociné.

## Layout

- `src/`: main teaching scripts.
- `notebooks/`: runnable exploration of the teaching corpus (classes, lengths,
  frequencies and visualisations).
- `data/`: local data, ignored by Git when large.
- `exercices/`: exercises on real datasets and n-grams.

## Useful commands

```bash
python phase2_nlp_classique/src/01_bag_of_words_baseline.py
python phase2_nlp_classique/src/02_embeddings_explained.py
python phase2_nlp_classique/src/03_lstm_classification.py
python phase2_nlp_classique/exercices/01_bow_allocine_dataset.py --max-train 5000 --max-test 1000
python phase2_nlp_classique/exercices/02_comparer_unigrams_bigrams.py
```

## Key takeaways

- The Bag of Words representation is simple, fast and interpretable; the
  prediction comes from the classifier placed after it.
- Embeddings give each word a dense vector.
- The LSTM reads the tokens in order.
- Bigrams help capture expressions such as `pas bon` (not good).
- A real dataset gives a more realistic evaluation than a toy corpus.
