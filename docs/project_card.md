# Project Card - Deep Learning NLP Journey

## One-sentence summary

A runnable learning path that progressively rebuilds the building blocks of
deep learning applied to NLP: NumPy networks, BoW representations, linear and
LSTM classifiers, attention, CamemBERT and a local RAG with annotated
evaluation.

## Goal

Show not only how to use modern libraries, but also understand the mechanisms
they automate and compare each approach with a simpler baseline.

## Technical progression

1. Implement the forward pass, loss and backpropagation with NumPy.
2. Reproduce the same learning with PyTorch autograd.
3. Build a BoW + logistic regression reference pipeline before the LSTM classifier.
4. Code scaled dot-product attention and multi-head attention by hand.
5. Fine-tune CamemBERT and compare it with a classical baseline.
6. Build a TF-IDF + FAISS RAG, with and without LLM generation.

## Reproducible evidence

- 32 offline unit, integration and command tests.
- 5 seeds compared on XOR, with 5 convergences out of 5 and a published spread.
- CamemBERT validation on 10 sentences, then a published matrix on 20 separate,
  balanced final test sentences.
- JSON history and CamemBERT curves published for the 20 epochs.
- Comparison on real Allociné data: CamemBERT classifier `0.905` against the BoW + logistic regression pipeline `0.775`
  accuracy on a shared final test of 200 reviews.
- Multi-seed Allociné study on 1,000 fixed test reviews: CamemBERT gains `+0.181` accuracy on average with 200 training
  reviews (5 seeds) and `+0.092` with 1,000 (3 seeds), with a paired bootstrap interval above zero in every run.
- GitHub Actions with minimal dependencies, with no model download.
- Full and light CI environments with pinned dependency versions.
- 24 annotated RAG questions and 12 documents with stable identifiers.
- Recall@3 = 1.000 and MRR = 1.000 on the published local evaluation.
- 22 of 24 known questions accepted, 10 of 10 off-topic questions refused,
  6 of 12 near-scope questions without an answer refused (held-out half),
  11 of 18 on a fresh set never used for tuning.
- Mini chatbot able to cite the corpus and refuse an off-topic question.
- Documentation of the technical decisions and the limitations per phase.
- Online demo: [deep-learning-nlp-journey.streamlit.app](https://deep-learning-nlp-journey.streamlit.app/).

## Demo commands

```bash
pytest -q
python phase4_rag/exercices/03_mini_chatbot_rag_local.py --question "Que combine le Retrieval-Augmented Generation pour produire une reponse ?"
python phase4_rag/evaluate_retrieval.py --no-write
```

The full catalogue is in [commands.md](commands.md).

## Accepted limitations

- The local corpus and datasets are for teaching and small in size.
- The performances do not transfer directly to production.
- CamemBERT and the semantic embeddings require downloads.
- The LLM calls depend on an API key with credit.
- CI deliberately does not run the heavy trainings.

## What the project demonstrates

- understanding of the mathematical foundations of deep learning;
- a rigorous comparison between a reference pipeline and a neural classifier;
- hands-on use of PyTorch, Hugging Face, FAISS and scikit-learn;
- design of a local RAG testable without an API key;
- evaluation, reproducibility, CI and communication of limitations.
