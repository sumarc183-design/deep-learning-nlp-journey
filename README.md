# Deep Learning project - NLP / Transformers / RAG

[![Tests](https://github.com/sumarc183-design/deep-learning-nlp-journey/actions/workflows/tests.yml/badge.svg)](https://github.com/sumarc183-design/deep-learning-nlp-journey/actions/workflows/tests.yml)

A step-by-step project to learn deep learning applied to NLP, from the
mathematical basics to the modern building blocks: embeddings,
Transformers, fine-tuning and RAG. The datasets (Allociné reviews), the RAG
corpus and its evaluation questions are in French; the code and the
documentation are in English.

**Online demo**: [deep-learning-nlp-journey.streamlit.app](https://deep-learning-nlp-journey.streamlit.app/)
(the offline Streamlit interface, no API key needed).

**Start here**: [Project Card](docs/project_card.md) ·
[Final summary](docs/synthese_finale.md) ·
[Technical glossary](docs/glossaire_technique.md) ·
[Command catalogue](docs/commands.md) ·
[Limitations](docs/limitations.md) · [Technical decisions](docs/decisions.md) ·
[Roadmap](docs/roadmap.md)

## At a glance

- **Sentiment on Allociné**: fine-tuned CamemBERT beats a Bag of Words +
  logistic regression pipeline in every run of a multi-seed study on 1,000
  test reviews: `+0.181` accuracy on average with 200 training reviews,
  `+0.092` with 1,000.
- **Local RAG**: TF-IDF + FAISS retrieval with an extractive answer, no LLM
  and no API key. It refuses the 10 off-topic questions, accepts 22 of the 24
  known ones, and refuses 11 of 18 fresh near-scope questions it cannot answer.
- **Reproducible**: versioned metrics and figures, offline tests in CI on
  Python 3.11 to 3.13, and an online demo.

## Quick demo

These commands work in PowerShell, Bash and zsh from the repository root:

```bash
pytest -q
streamlit run app.py
python phase4_rag/exercices/03_mini_chatbot_rag_local.py --question "Que combine le Retrieval-Augmented Generation pour produire une reponse ?"
python phase4_rag/evaluate_retrieval.py --no-write
```

These commands check the project, open its local interface, query the mini
RAG without an API key and reproduce its annotated metrics.

## Roadmap

### Phase 1 - Fundamentals

- [x] Neural network from scratch in NumPy (`phase1_fondamentaux/01_reseau_from_scratch_numpy.py`)
- [x] The same network in PyTorch (`phase1_fondamentaux/02_reseau_pytorch.py`)
- [x] Exercise: adapt the network to AND / OR / XOR
- [x] Exercise: add an extra hidden layer
- [x] Exercise: redo the two-hidden-layer version with PyTorch
- [x] Experiment: compare model capacity and learning rate
- [x] Experiment: measure stability over five seeds

### Phase 2 - Classical NLP

- [x] Reference pipeline: Bag of Words representation + logistic regression classifier (`phase2_nlp_classique/src/01_bag_of_words_baseline.py`)
- [x] Embeddings learnt from scratch (`phase2_nlp_classique/src/02_embeddings_explained.py`)
- [x] LSTM for text classification (`phase2_nlp_classique/src/03_lstm_classification.py`)
- [x] Exercise: replace the small corpus with Allociné ([dataset exploration notebook](phase2_nlp_classique/notebooks/exploration_dataset.ipynb))
- [x] Exercise: compare unigrams and bigrams

### Phase 3 - Transformers and fine-tuning

- [x] Attention mechanism coded by hand (`phase3_transformers/src/01_attention_from_scratch.py`)
- [x] Exercise: implement multi-head attention
- [x] Fine-tuning CamemBERT (`phase3_transformers/src/02_fine_tuning_camembert.py`)
- [x] Exercise: compare the BoW + logistic regression pipeline with the fine-tuned CamemBERT classifier on Allociné

### Phase 4 - RAG

- [x] Indexing and vector search with FAISS (`phase4_rag/src/01_indexation_faiss.py`)
- [x] Optional generation with Anthropic, citations checked (`phase4_rag/src/02_rag_pipeline.py`, not covered by the metrics)
- [x] Exercise: RAG without an API key
- [x] Exercise: compare TF-IDF lexical vectors and semantic embeddings
- [x] Bonus: local mini RAG chatbot
- [x] Offline Streamlit interface: summary, experiments, RAG and glossary
- [x] Bonus: corpus enriched with project notes
- [x] Annotated evaluation with Precision@K, Recall@K and MRR

## Structure

```text
phase1_fondamentaux/
  teaching code, NumPy / PyTorch
  exercices/

phase2_nlp_classique/
  src/
  exercices/

phase3_transformers/
  src/
  exercices/
  models/

phase4_rag/
  src/
  exercices/
  corpus/

app.py
  offline Streamlit interface

reports/
  figures/
  synthese_deep_learning_nlp.md

docs/
  synthese_finale.md
  glossaire_technique.md

requirements.txt
  full environment with pinned versions

requirements-ci.txt
  minimal offline environment for GitHub Actions

tests/
  unit tests, RAG and command smoke tests
```

## Installation

Reference version: Python `3.11` to `3.13`.

In PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

In Bash or zsh:

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
```

Some exercises use Hugging Face and may download datasets or models on the
first run. The direct dependencies are pinned in `requirements.txt`; CI uses
the lighter set in `requirements-ci.txt`.

## Offline web interface

In PowerShell:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

In Bash or zsh:

```bash
./.venv/bin/python -m streamlit run app.py
```

The interface reads the versioned metrics and figures, and its RAG tab uses
the local TF-IDF + FAISS corpus. It downloads no model and asks for no API
key.

## Offline tests

The light suite checks the deterministic building blocks without downloading
any dataset or model: NumPy attention, NLP dataset consistency and the local
TF-IDF + FAISS RAG.

```powershell
pytest -q
```

To test only the RAG without an API key:

```bash
pytest -q tests/test_rag_offline.py -vv
python phase4_rag/exercices/01_rag_sans_cle_api.py
```

To check that the five main offline scripts run to completion:

```bash
pytest -q tests/test_commands.py -vv
```

These smoke tests run each script in a new process and check its exit code
as well as a characteristic result. The PyTorch and Hugging Face trainings
stay manual to keep CI fast.

## Suggested path

Run the scripts in roadmap order. Each phase has its own exercises and its
own README.

For the summary report:

```powershell
Get-Content reports\synthese_deep_learning_nlp.md
```

```bash
cat reports/synthese_deep_learning_nlp.md
```

For the local mini RAG chatbot:

```bash
python phase4_rag/exercices/03_mini_chatbot_rag_local.py
```

To reproduce the retrieval evaluation on the 24 annotated questions:

```bash
python phase4_rag/evaluate_retrieval.py
```

| Offline RAG metric | Value |
|---|---:|
| Mean Precision@3 | 0.333 |
| Mean Recall@3 | 1.000 |
| MRR | 1.000 |

Each question has a single expected relevant source among three results,
which explains the Precision@3 of 0.333. Every source is found in the top 3
and all 24 questions put the right source in first place. The detailed results
are published in `reports/rag_retrieval_metrics.json`.

## Visual results

The figures below are generated directly by the project's scripts.

![XOR network loss curve](reports/figures/xor_loss_curve.png)

Over five initialisations (`1, 7, 21, 42, 99`), the XOR network converges five
times out of five to 100% accuracy. The mean final loss is `0.001980`, with a
standard deviation of `0.000400`.

![XOR network stability across seeds](reports/figures/xor_seed_stability.png)

After 20 epochs on the small teaching corpus, CamemBERT reaches `0.900`
accuracy on 10 validation sentences. On the separate final test, it correctly
classifies the 10 negative and the 10 positive reviews: accuracy, macro
precision, macro recall and macro F1 are `1.000`, with a confusion matrix
`[[10, 0], [0, 10]]`. These small teaching sets are not enough to estimate a
general performance.

![CamemBERT confusion matrix](reports/figures/camembert_confusion_matrix.png)

The per-epoch history shows a validation accuracy of `0.50` up to epoch 8,
then `0.90` from epoch 9. The training and validation losses fall together to
`0.4561` and `0.5361`, with no visible degradation of the validation in this
experiment.

![CamemBERT learning curves](reports/figures/camembert_training_curve.png)

On the real French Allociné dataset, with 200 training reviews, 100
validation reviews and 200 final test reviews, the BoW + logistic regression
pipeline reaches `0.775` accuracy and `0.772` macro F1. CamemBERT reaches
`0.920` on validation, then `0.905` accuracy and `0.904` macro F1 on the final
test, a gain of 13 accuracy points. Its matrix `[[99, 12], [7, 82]]`
corresponds to 181 reviews out of 200 correctly classified.

![Comparison of the BoW pipeline with the CamemBERT classifier on Allociné](reports/figures/allocine_model_comparison.png)

The published comparison is a single run. A follow-up study
([script](phase3_transformers/exercices/03_allocine_seed_study.py),
[report](reports/allocine_seed_study.json)) repeats it on one fixed sample of
1,000 test reviews, whose first 200 are the published test reviews: five seeds
with 200 training reviews, three with 1,000, pinned dataset and model
revisions, and a paired bootstrap interval for each run. CamemBERT wins every
run, and every 95% interval stays above zero:

| Training reviews | Runs | BoW accuracy | CamemBERT accuracy | Gain of CamemBERT |
|---:|---:|---:|---:|---|
| 200 | 5 | `0.722` (sd `0.033`) | `0.903` (sd `0.008`) | `+0.181` (`+0.154` to `+0.216`) |
| 1,000 | 3 | `0.836` (sd `0.014`) | `0.928` (sd `0.005`) | `+0.092` (`+0.079` to `+0.100`) |

The gain halves from 200 to 1,000 training reviews, because BoW benefits far
more from the extra data; BoW also varies much more from one seed to another.
The bootstrap interval covers the choice of the test reviews only. The spread
between runs (sd of the gain: `0.026` with 200 reviews, `0.011` with 1,000)
mixes the training sample and the training randomness, since a seed changes
both; three to five runs only give an order of magnitude.

![CamemBERT gain over BoW across seeds and training sizes](reports/figures/allocine_seed_study.png)

![Offline RAG retrieval metrics](reports/figures/rag_retrieval_metrics.png)

The extractive engine answers only if the best score reaches `0.16` and the
passages cover at least 60% of the question's content terms. It refuses the
10 off-topic questions and accepts 22 of the 24 known ones. On a harder set
split into calibration and test halves, it refuses 6 of the 12 near-scope
test questions that the corpus cannot answer ("which GPU trained
CamemBERT?"), against 0 of 12 with the score threshold alone, and accepts 8
of 9 answerable ones. On 36 fresh questions, written before running the engine
on them and never used for tuning, it refuses 11 of 18 near-scope questions and
accepts 17 of 18 answerable ones. The check is lexical and partial; details in
[phase4_rag/README.md](phase4_rag/README.md).

![RAG refusal evaluation](reports/figures/rag_refusal_metrics.png)

To regenerate them:

```bash
python phase1_fondamentaux/01_reseau_from_scratch_numpy.py --save-figure reports/figures/xor_loss_curve.png
python phase1_fondamentaux/03_experience_seeds_numpy.py --output reports/xor_seed_results.json --save-figure reports/figures/xor_seed_stability.png
python phase3_transformers/src/02_fine_tuning_camembert.py --epochs 20 --metrics-output reports/camembert_metrics.json --history-output reports/camembert_training_history.json --save-confusion-matrix reports/figures/camembert_confusion_matrix.png --save-training-curve reports/figures/camembert_training_curve.png
python phase3_transformers/exercices/02_comparer_bow_camembert_allocine.py --max-train 200 --max-validation 100 --max-test 200 --epochs 3 --metrics-output reports/allocine_model_comparison.json --save-figure reports/figures/allocine_model_comparison.png
python phase4_rag/evaluate_retrieval.py --no-write --save-figure reports/figures/rag_retrieval_metrics.png
python phase4_rag/evaluate_refusal.py --no-write --save-figure reports/figures/rag_refusal_metrics.png
```

## Licence and reuse

The code is published for viewing only: all rights reserved, see
[LICENSE](LICENSE) (in French). Reuse, modification or redistribution needs
the author's written permission. The public data and models used keep their
own licences: [Allociné dataset card](https://huggingface.co/datasets/tblard/allocine)
and [CamemBERT model card](https://huggingface.co/almanach/camembert-base).
