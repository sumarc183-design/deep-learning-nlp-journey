# Phase 4 - RAG

RAG stands for Retrieval-Augmented Generation.

## Goal

Build a pipeline that combines:

1. retrieval: find the relevant documents;
2. prompt: inject these documents into an instruction;
3. generation: produce an answer based on the documents.

The project also contains a version without an API key, which replaces the
LLM with a simple extractive answer. The corpus and the evaluation questions
are in French.

## Layout

- `src/corpus.py`: the project's knowledge corpus.
- `src/01_indexation_faiss.py`: TF-IDF + FAISS.
- `src/02_rag_pipeline.py`: RAG pipeline with an optional LLM call.
- `eval_dataset.jsonl`: annotated questions and expected sources.
- `evaluate_retrieval.py`: Precision@K, Recall@K and MRR without an API key.
- `evaluate_refusal.py`: valid acceptance and refusal of out-of-corpus questions.
- `exercices/01_rag_sans_cle_api.py`: local RAG without an API key.
- `exercices/02_embeddings_semantiques.py`: TF-IDF lexical vectors vs semantic embeddings.
- `exercices/03_mini_chatbot_rag_local.py`: local mini RAG chatbot.

## Useful commands

```bash
python phase4_rag/src/01_indexation_faiss.py
python phase4_rag/exercices/01_rag_sans_cle_api.py
python phase4_rag/exercices/02_embeddings_semantiques.py
python phase4_rag/exercices/03_mini_chatbot_rag_local.py
python phase4_rag/evaluate_retrieval.py
python phase4_rag/evaluate_refusal.py --no-write
```

Published results on 24 annotated questions with `top-k=3`:

| Metric | Value |
|---|---:|
| Mean Precision@3 | 0.333 |
| Mean Recall@3 | 1.000 |
| MRR | 1.000 |

The 24 expected sources are found in the top 3 and ranked first.

Refusal evaluation at the `0.16` threshold:

| Metric | Value |
|---|---:|
| Acceptance of the 24 known questions | 1.000 |
| Refusal of the 10 out-of-corpus questions | 1.000 |
| Balanced accuracy | 1.000 |

The lowest valid score is `0.1912` and the highest out-of-corpus score
`0.1523`. The separation is correct on this set, but the threshold must be
revalidated when the corpus or the wordings change.

## With an API key

The `src/02_rag_pipeline.py` script can call Anthropic if the
`ANTHROPIC_API_KEY` variable is set:

```bash
set ANTHROPIC_API_KEY=your-key-here
python phase4_rag/src/02_rag_pipeline.py
```

Without an API key, use the local exercise instead.

## Key takeaways

- Retrieval finds the documents.
- Generation phrases an answer.
- The prompt must force the model to rely on the documents.
- The system must refuse to answer if the corpus does not contain the
  information.
- TF-IDF vectors are fast to compute, but semantic embeddings encode closeness
  in meaning better.
