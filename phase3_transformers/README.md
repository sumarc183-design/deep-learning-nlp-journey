# Phase 3 - Transformers

Goal: understand attention, then use a pre-trained model with Hugging Face.

## What you learn

- compute attention with Q, K and V;
- understand multi-head attention;
- use the SentencePiece tokenizer that comes with the CamemBERT checkpoint;
- fine-tune a Transformer;
- compare a Transformer with a classical baseline.

## Layout

- `src/`: attention from scratch and CamemBERT fine-tuning.
- `exercices/`: multi-head attention and the comparison between the BoW + logistic regression pipeline and the CamemBERT classifier.
- `models/`: local checkpoints, ignored by Git.

## Useful commands

```bash
python phase3_transformers/src/01_attention_from_scratch.py
python phase3_transformers/exercices/01_multi_head_attention_numpy.py
python phase3_transformers/src/02_fine_tuning_camembert.py
python phase3_transformers/src/02_fine_tuning_camembert.py --epochs 20 --metrics-output reports/camembert_metrics.json --save-confusion-matrix reports/figures/camembert_confusion_matrix.png
python phase3_transformers/exercices/02_comparer_bow_camembert_allocine.py --max-train 200 --max-validation 100 --max-test 200 --epochs 3 --metrics-output reports/allocine_model_comparison.json --save-figure reports/figures/allocine_model_comparison.png
python phase3_transformers/exercices/03_allocine_seed_study.py
```

## Key takeaways

- Attention lets each word look at all the other words.
- Several heads give several points of view on the same sentence.
- Fine-tuning adapts an already pre-trained model to a precise task.
- A Transformer is not always better with little data and few epochs.

## CamemBERT result

On the teaching corpus, the sets are split into 20 training sentences, 10
validation sentences and 20 final test sentences. The validation accuracy is
`0.900` and the final matrix is `[[10, 0], [0, 10]]`.

On the real Allociné dataset (200 train, 100 validation, 200 test), CamemBERT
reaches `0.905` accuracy and `0.904` macro F1, against `0.775` and `0.772` for
the BoW + logistic regression pipeline. The real evaluation is more informative
than the perfect score on the small corpus, even though this sample remains
modest.

`exercices/03_allocine_seed_study.py` repeats this comparison over several
seeds and two training sizes on 1,000 fixed test reviews. The gain of
CamemBERT averages `+0.181` with 200 training reviews (5 seeds) and `+0.092`
with 1,000 (3 seeds); every run's paired bootstrap interval is above zero.
That interval covers the choice of the test reviews only; a seed changes both
the training sample and the training randomness, so their effects are mixed.

Without arguments, the script runs the published plan and reuses the finished
runs of `reports/allocine_seed_study_runs/`. Each run file records its
configuration and the fingerprints of its splits; a file from another
configuration stops the script. For another grid, give `--train-sizes` and
`--seeds` together, with another `--runs-dir`, `--output` and `--save-figure`
to keep the published files. The configuration of the 8 published runs was
added afterwards (`identity_note`): their rows and BoW predictions were
recomputed and match, but CamemBERT was not trained again.
