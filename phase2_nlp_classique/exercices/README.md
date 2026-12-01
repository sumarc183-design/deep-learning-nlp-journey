# Phase 2 exercises

Goal: move from the small teaching corpus to data closer to a real NLP
project.

## Exercise 1 - BoW + logistic regression pipeline on a real dataset

File:

```bash
python phase2_nlp_classique/exercices/01_bow_allocine_dataset.py
```

What you will do:

1. Load the French dataset `tblard/allocine` (film reviews).
2. Turn the film reviews into Bag of Words vectors.
3. Train a logistic regression.
4. Measure the accuracy on a real test set.
5. Look at which words push most towards negative or positive.

First run:

```bash
python phase2_nlp_classique/exercices/01_bow_allocine_dataset.py --max-train 100 --max-test 50
```

Then increase the size:

```bash
python phase2_nlp_classique/exercices/01_bow_allocine_dataset.py --max-train 5000 --max-test 1000
```

Then, if your computer keeps up:

```bash
python phase2_nlp_classique/exercices/01_bow_allocine_dataset.py --max-train 20000 --max-test 5000
```

To understand:

- Does more data give a better accuracy?
- Do the most positive/negative words look logical?
- Does the Bag of Words representation limit the classifier, even with more
  data?

## Exercise 2 - Unigrams vs bigrams

File:

```bash
python phase2_nlp_classique/exercices/02_comparer_unigrams_bigrams.py
```

What you will do:

1. Train a model with single words (`unigrams`).
2. Train a second model with single words + word pairs (`bigrams`).
3. Compare the predictions on sentences with negation.

To understand:

- Why is `pas bon` (not good) more informative than `pas` and `bon` apart?
- Why do n-grams sometimes improve a simple baseline?
