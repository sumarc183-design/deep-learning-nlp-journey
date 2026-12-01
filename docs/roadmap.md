# Roadmap

This document separates what is delivered from what remains to be done. The
priorities take up the "To improve" leads of [limitations.md](limitations.md)
and the section "To do before a more solid version".

## Delivered

| Phase | Status | Deliverable | Evidence |
|---|---|---|---|
| 1 - Fundamentals | Done | NumPy network from scratch, then PyTorch; AND / OR / XOR gates | XOR curves, convergence on 5 seeds out of 5, tests |
| 2 - Classical NLP | Done | Bag of Words, TF-IDF, bigrams, embeddings, LSTM; comparison on Allociné | Summary report, figures |
| 3 - Transformers | Done | Attention and multi-head coded by hand; CamemBERT fine-tuning | Confusion matrix, validation curves |
| 4 - RAG | Done | Local TF-IDF + FAISS RAG, extractive answer, out-of-corpus refusal | Recall@3, MRR, refusal balanced accuracy |
| Interface | Done | Offline Streamlit interface: summary, experiments, RAG, glossary | `app.py`, no API key |
| Online demo | Done | Offline Streamlit interface published on Streamlit Community Cloud | [deep-learning-nlp-journey.streamlit.app](https://deep-learning-nlp-journey.streamlit.app/) |
| Quality | Done | Offline tests and GitHub Actions CI | `tests/`, `.github/workflows/tests.yml` |

## Priority improvements

| Priority | Topic | Goal | Completion criterion |
|---|---|---|---|
| High | Full-scale Allociné | Fine-tune CamemBERT on the whole Allociné corpus (Kaggle or Colab GPU), no longer only on 200 reviews | Metrics on the full test set, with bootstrap CIs |
| High | Comparison rigour | Documented fixed split or cross-validation; precision, recall and F1 with CIs; a baseline at each phase | Reproducible comparison table per phase |
| Medium | Several seeds | Repeat the Allociné and CamemBERT experiments over several seeds | Mean and standard deviation published for each model |
| Medium | RAG evaluation | Evaluate the semantic embeddings on the same annotated set as TF-IDF; more adversarial multi-source and out-of-corpus questions; recalibrate the refusal threshold on more data | Versioned set, threshold chosen on a set separate from the one that measures |
| Medium | Phase 5 - local generative RAG | Local LLM (Ollama) and reranker, with a faithfulness evaluation | Generated answers citing their sources, metrics on an annotated set |
| Low | Error analysis | Explore the classification errors in the Streamlit demo | Dedicated tab |
| Low | Tooling | Move to `uv` and add `pre-commit` (ruff, tests) | Version locking and checks before commit |

## Out of scope

- Running a multi-user service, authentication or SLA.
- General conclusions on large-scale real data drawn from the teaching
  corpora.
