# Project commands

All the commands below are to be run from the repository root. Paths with `/`
work in PowerShell, Bash and zsh.

The project targets Python `3.11` to `3.13`. The full environment is defined
by `requirements.txt`; `requirements-ci.txt` only contains the dependencies of
the offline tests.

## Quick offline check

These commands download no model and ask for no API key.

| Goal | Command |
|---|---|
| Whole test suite | `pytest -q` |
| Command smoke tests | `pytest -q tests/test_commands.py -vv` |
| NumPy XOR network | `python phase1_fondamentaux/01_reseau_from_scratch_numpy.py` |
| XOR seed comparison | `python phase1_fondamentaux/03_experience_seeds_numpy.py` |
| BoW + logistic regression pipeline | `python phase2_nlp_classique/src/01_bag_of_words_baseline.py` |
| NumPy attention | `python phase3_transformers/src/01_attention_from_scratch.py` |
| Extractive RAG | `python phase4_rag/exercices/01_rag_sans_cle_api.py` |
| RAG evaluation | `python phase4_rag/evaluate_retrieval.py --no-write` |
| RAG refusal evaluation | `python phase4_rag/evaluate_refusal.py --no-write` |
| Chatbot, single question | `python phase4_rag/exercices/03_mini_chatbot_rag_local.py --question "Que combine le Retrieval-Augmented Generation pour produire une reponse ?"` |

## Offline Streamlit interface

Installation and launch in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Bash or zsh equivalent:

```bash
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m streamlit run app.py
```

The summary and experiment views read the artefacts already published in
`reports/`. The RAG view only runs the local TF-IDF + FAISS engine.

## Local PyTorch

These commands use PyTorch but download no external dataset.

```powershell
python phase1_fondamentaux/02_reseau_pytorch.py
python phase1_fondamentaux/exercices/03_deux_couches_cachees_pytorch.py
python phase2_nlp_classique/src/03_lstm_classification.py
```

## Hugging Face downloads

These commands may download a dataset or a model on the first run. They are
not run in CI.

```powershell
python phase2_nlp_classique/exercices/01_bow_allocine_dataset.py --max-train 1000 --max-test 200
python phase3_transformers/src/02_fine_tuning_camembert.py --epochs 20 --metrics-output reports/camembert_metrics.json --history-output reports/camembert_training_history.json --save-confusion-matrix reports/figures/camembert_confusion_matrix.png --save-training-curve reports/figures/camembert_training_curve.png
python phase3_transformers/exercices/02_comparer_bow_camembert_allocine.py --max-train 200 --max-validation 100 --max-test 200 --epochs 3 --metrics-output reports/allocine_model_comparison.json --save-figure reports/figures/allocine_model_comparison.png
python phase4_rag/exercices/02_embeddings_semantiques.py
```

## Generation with Anthropic

This command requires a valid `ANTHROPIC_API_KEY` and an account with credit.
Never commit the key to Git.

```powershell
$env:ANTHROPIC_API_KEY="your-local-key"
python phase4_rag/src/02_rag_pipeline.py
Remove-Item Env:ANTHROPIC_API_KEY
```

Bash or zsh equivalent:

```bash
export ANTHROPIC_API_KEY="your-local-key"
python phase4_rag/src/02_rag_pipeline.py
unset ANTHROPIC_API_KEY
```

## Generating the README figures

```bash
python phase1_fondamentaux/01_reseau_from_scratch_numpy.py --save-figure reports/figures/xor_loss_curve.png
python phase4_rag/evaluate_retrieval.py --no-write --save-figure reports/figures/rag_retrieval_metrics.png
```

The local RAG version remains the recommended demo when no key with credit is
available.
