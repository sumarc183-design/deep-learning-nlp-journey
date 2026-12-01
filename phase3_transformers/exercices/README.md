# Phase 3 exercises

Goal: work with the building blocks of Transformers before using a
pre-trained model such as CamemBERT.

## Exercise 1 - Multi-head attention in NumPy

File:

```bash
python phase3_transformers/exercices/01_multi_head_attention_numpy.py
```

What you will do:

1. Take the simple attention from `src/01_attention_from_scratch.py`.
2. Compute several attention heads in parallel.
3. Concatenate the outputs of all the heads.
4. Observe that each head produces different attention weights.

To understand:

- Why can a single attention head be limiting?
- Why do several heads make it possible to look at the sentence in several
  different ways?

## Exercise 2 - Compare two classification pipelines on Allociné

File:

```bash
python phase3_transformers/exercices/02_comparer_bow_camembert_allocine.py
```

Suggested command to start with:

```bash
python phase3_transformers/exercices/02_comparer_bow_camembert_allocine.py --max-train 200 --max-validation 100 --max-test 200 --epochs 3 --metrics-output reports/allocine_model_comparison.json --save-figure reports/figures/allocine_model_comparison.png
```

What you will do:

1. Train the BoW + logistic regression reference pipeline as in Phase 2.
2. Track CamemBERT on a separate validation set.
3. Evaluate both pipelines on the same final test set.
4. Compare accuracy, precision, recall, F1 and confusion matrix.

To understand:

- Does the CamemBERT classifier always beat the linear reference pipeline?
- What happens when the number of examples or epochs increases?
- Why can a more powerful model also be slower and more expensive?
