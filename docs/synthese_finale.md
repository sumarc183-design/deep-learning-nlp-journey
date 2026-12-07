# Final summary - Deep Learning NLP Journey

This document sums up, in one read, what the project demonstrates, the
improvements made, the measured evidence, the current limitations and the next
steps. The detailed technical choices stay in `docs/decisions.md` and the
limitations per phase in `docs/limitations.md`.

## Technical summary

The project provides a runnable path going from a NumPy network coded by hand
to CamemBERT and a local TF-IDF + FAISS RAG. The offline experiments are
reproducible without an API key and covered by a test suite. The retrieval
finds the right source in first place on 24 annotated questions. The
extractive engine refuses the 10 off-topic questions and accepts 22 of the
24 known ones. On near-scope questions the corpus cannot answer, its support
check refuses 6 of 12 in a held-out test half (0 of 12 with the score
threshold alone) and 11 of 18 in a fresh set written afterwards.

These results validate how the project works on its teaching corpus. They do
not prove production performance or generalisation to large real-world data.

## Validated results

| Component | Measure | Result | Scope |
|---|---|---:|---|
| Offline tests | pytest suite | 32 tests pass | No model or dataset to download |
| XOR network | Convergences | 5/5 | Seeds 1, 7, 21, 42, 99 |
| XOR network | Final loss | 0.001980 +/- 0.000400 | Mean and standard deviation over 5 seeds |
| CamemBERT | Validation accuracy | 0.900 | 10 sentences separate from training and final test |
| CamemBERT | Test accuracy / macro F1 | 1.000 / 1.000 | 20 final test sentences, matrix `[[10, 0], [0, 10]]` |
| Allociné - BoW + logistic regression pipeline | Accuracy / macro F1 | 0.775 / 0.772 | 200 train, 200 final test |
| Allociné - fine-tuned CamemBERT classifier | Accuracy / macro F1 | 0.905 / 0.904 | 200 train, 100 validation, 200 final test |
| Allociné - gain of CamemBERT over BoW, multi-seed | Mean accuracy difference | +0.181 / +0.092 | 200 / 1,000 train, 5 / 3 seeds, 1,000 test |
| RAG retrieval | Precision@3 | 0.333 | One relevant source out of 3 results |
| RAG retrieval | Recall@3 / MRR | 1.000 / 1.000 | 24 questions, right source always first |
| RAG refusal | Valid acceptance | 0.917 | 22 of 24 known questions |
| RAG refusal | Out-of-corpus refusal | 1.000 | 10 off-topic questions |
| RAG refusal | Near-scope refusal | 0.500 | 6 of 12, held-out test half, support check |
| RAG refusal | Near-scope refusal, fresh set | 0.611 | 11 of 18, questions never used for tuning |

The Precision@3 of `0.333` is mechanical: each question has a single expected
relevant source and the engine returns three documents. Recall@3 and MRR are
therefore more informative to judge coverage and ranking respectively.

## Improvements made

| Initial problem | Improvement | Evidence obtained |
|---|---|---|
| Mostly Windows commands | `/` paths and PowerShell/Bash/zsh equivalents | Cross-platform command catalogue |
| CI without figure checks | Matplotlib installed and real PNG generation in tests | XOR curves and RAG figures covered in CI |
| Results tied to a single initialisation | Explicit seeds and a 5-seed experiment | 5/5 XOR convergences, spread published |
| CamemBERT evaluation limited to 4 sentences | Dedicated test set raised to 20 balanced sentences | 20/20 correct predictions, macro F1 = 1.000 |
| CamemBERT training hard to observe | JSON history and per-epoch curves | Validation accuracy from 0.50 to 0.90, losses logged |
| Validation and test mixed up | 10 validation sentences and 20 separate final test sentences | Tracking without looking at the final test during the epochs |
| CamemBERT evidence limited to the hand-made corpus | Experiment on the real Allociné dataset | +13 points over the BoW + logistic regression pipeline on the same test |
| RAG evaluation limited to 12 wordings | Set raised to 24 annotated questions | Recall@3 = 1.000 |
| Two sources sometimes ranked second | Word + character lexical retrieval and NFKD normalisation | MRR goes from 0.958 to 1.000 |
| Refusal tested on a single question | 10 out-of-corpus questions and a balanced metric | Balanced accuracy goes from 0.879 to 1.000 after the lexical improvement |
| Little visual evidence | XOR curves, RAG metrics and CamemBERT matrix | Versioned, regenerable figures |
| Large CamemBERT checkpoint saved needlessly | `save_strategy="no"` | No more 1.27 GB local copy on later runs |
| Demo limited to the terminal and the README | Offline Streamlit interface | Results, figures, local RAG and glossary in one application |
| Floating environments | Pinned direct versions and separate CI dependencies | More predictable local install and CI |
| Duplicated RAG logic | Shared `LocalRAG` engine | Terminal, evaluations and Streamlit use the same retrieval |

## Methods and definitions

**XOR stability**: five trainings use the same architecture and the same
hyperparameters. Only the weight initialisation changes. The mean and the
standard deviation of the final loss measure the sensitivity to this
initialisation.

**RAG retrieval**: the vectorizer combines words and bigrams with character
n-grams. Unicode normalisation reduces the effect of accents, and the
characters notably bring `embedding` close to `embeddings`. FAISS then ranks
the documents by cosine similarity.

**RAG refusal**: a question is refused when the best score is below `0.16`
or when the passages cover less than 60% of its content terms. The second
check targets questions on the project that ask for a detail the corpus does
not contain: their score is often high (CamemBERT, Allociné), but the
passage does not answer. The coverage threshold is chosen on a calibration
half; the test half gives 8 of 9 answerable questions accepted and 6 of 12
near-scope questions refused, and the fresh set 17 of 18 and 11 of 18. The
check is lexical and remains partial.

**CamemBERT**: the pre-trained model gets a new binary classification head.
Fine-tuning uses a fixed seed, a low learning rate and 20 epochs on 20
training sentences. Tracking is done on 10 validation sentences, then the
final evaluation on 20 other sentences, balanced between 10 positive and 10
negative reviews. Validation accuracy reaches 0.90 at epoch 9 and stays
stable; the training and validation losses then fall with no visible
degradation of the validation.

**Real Allociné data**: both pipelines use the same 200 training reviews and
200 test reviews. The CamemBERT classifier is tracked on 100 separate
validation reviews. The BoW + logistic regression pipeline reaches `0.775`
accuracy and the CamemBERT classifier `0.905`; the CamemBERT matrix
`[[99, 12], [7, 82]]` shows 19 errors out of 200 reviews. A multi-seed study
on 1,000 fixed test reviews confirms the gain in every run: `+0.181` on
average with 200 training reviews (5 seeds) and `+0.092` with 1,000 (3
seeds), each with a 95% paired bootstrap interval above zero.

## Accepted limitations

- The corpora are small and hand-made for teaching purposes.
- The 24 RAG questions only cover two wordings per document.
- The 10 out-of-corpus questions do not represent every possible adversarial
  wording.
- The `0.16` threshold and the 60% coverage are calibrated on small sets;
  the support check still answers 7 of the 18 fresh near-scope questions it
  should refuse, and all these sets are small.
- Lexical retrieval stays less robust to synonyms with no word or character
  overlap than a good semantic embedding model.
- The Allociné study stays far from the full corpus: at most 1,000 training
  reviews, 3 to 5 seeds and 1,000 test reviews, on CPU with 3 epochs. A seed
  changes both the training sample and the training randomness.
- The Hugging Face trainings are slow on CPU and absent from CI to avoid heavy
  downloads.
- Generation with an external LLM depends on an API key with credit; the main
  evaluations therefore stay local and extractive.
- The scores measured in this repository must not be presented as production
  performance.

## What would be done in production

1. Build a larger versioned corpus, split into passages and with provenance
   metadata.
2. Have the questions and relevant sources annotated by several people.
3. Compare lexical retrieval with semantic embeddings on the same set.
4. Replace the lexical support check with an answer-level check (an
   entailment or a judge model), calibrated on a separate set.
5. Evaluate the generated answers: faithfulness, relevance, citations and
   correct abstention rate.
6. Evaluate CamemBERT on a real dataset with cross-validation, confidence
   intervals and a per-class error analysis.
7. Version the configurations and model artefacts in a dedicated registry,
   without storing large weights directly in Git.

## Main commands

```bash
pytest -q
python phase1_fondamentaux/03_experience_seeds_numpy.py --output reports/xor_seed_results.json --save-figure reports/figures/xor_seed_stability.png
python phase3_transformers/src/02_fine_tuning_camembert.py --epochs 20 --metrics-output reports/camembert_metrics.json --history-output reports/camembert_training_history.json --save-confusion-matrix reports/figures/camembert_confusion_matrix.png --save-training-curve reports/figures/camembert_training_curve.png
python phase3_transformers/exercices/02_comparer_bow_camembert_allocine.py --max-train 200 --max-validation 100 --max-test 200 --epochs 3 --metrics-output reports/allocine_model_comparison.json --save-figure reports/figures/allocine_model_comparison.png
python phase4_rag/evaluate_retrieval.py --output reports/rag_retrieval_metrics.json --save-figure reports/figures/rag_retrieval_metrics.png
python phase4_rag/evaluate_refusal.py --output reports/rag_refusal_metrics.json --save-figure reports/figures/rag_refusal_metrics.png
```

## In one sentence

The project shows a complete, runnable technical progression, with measured
results, failures diagnosed then fixed, reproducible evidence and documented
limitations, without presenting a teaching prototype as a production system.
