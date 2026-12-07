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
- `src/local_rag.py`: extractive engine used by the demo (retrieval, refusal, support check).
- `src/02_rag_pipeline.py`: optional generation with Anthropic, citations checked.
- `eval_dataset.jsonl`: annotated questions and expected sources.
- `evaluate_retrieval.py`: Precision@K, Recall@K and MRR without an API key.
- `refusal_eval_dataset.jsonl`, `hard_refusal_dataset.jsonl`, `fresh_refusal_dataset.jsonl`: off-topic and near-scope questions.
- `evaluate_refusal.py`: acceptance and refusal, calibration and test halves.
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

## Refusal: two checks

`src/local_rag.py` answers only if both checks pass:

1. **Retrieval**: the best TF-IDF score reaches `0.16`. A question that
   shares no term with the corpus returns no document, and a zero-score
   document is never used (the threshold must be positive).
2. **Support**: the passages kept cover at least 60% of the question's
   content terms. Otherwise the status is "passage found, no supported
   answer" and the missing terms are shown. Only the sentences that contain
   a question term go into the answer.

`hard_refusal_dataset.jsonl` adds 42 harder questions, split into a
calibration half and a test half: 24 near-scope questions the corpus cannot
answer ("how many parameters does CamemBERT have?"), 12 paraphrases and
6 questions that need two sources. The minimum coverage is chosen on the
calibration half only (rule: the highest value that keeps at least 90% of
the answerable calibration questions accepted).

| Set | Acceptance of answerable questions | Refusal of unanswerable questions |
|---|---:|---:|
| Original set (24 known, 10 off-topic) | 22 / 24 | 10 / 10 |
| Hard test half, score threshold only | 9 / 9 | 0 / 12 |
| Hard test half, with the support check | 8 / 9 | 6 / 12 |
| Fresh set, score threshold only | 18 / 18 | 1 / 18 |
| Fresh set, with the support check | 17 / 18 | 11 / 18 |

The support check is lexical: it catches half of the near-scope questions
of the test half, not all of them ("which GPU trained CamemBERT?" is still
answered with the Allociné comparison). The 6 two-source questions are all
accepted, but the answer uses both expected sources in only 3 of them. The
list of generic question words was written while reading the whole hard set,
so the test figures are indicative, on 21 questions.

`fresh_refusal_dataset.jsonl` answers that last point: 36 questions (18
near-scope without an answer, 12 paraphrases, 6 that need two sources),
written from the corpus and frozen before running the engine on them. They
are measured only; no rule was adjusted afterwards. Their author knew how the
engine works, so they are not questions from real users. The engine still
answers 7 of the 18 questions it should refuse.

Accepting a question is not the same as answering all of it. Completeness is
counted separately, on the two-source questions:

| Two-source questions | Accepted | Answer uses both expected sources |
|---|---:|---:|
| Hard set (both halves) | 6 / 6 | 3 / 6 |
| Fresh set | 5 / 6 | 3 / 6 |

Details per question: `reports/rag_refusal_metrics.json`.

## Optional generation (Anthropic)

`src/02_rag_pipeline.py` is not what the metrics above measure. It reuses
the same retrieval and support check, does not call the LLM when the engine
refuses, asks for a `[Document n]` citation after each sentence and withholds
an answer whose citations are missing or point to a document that was not
provided. This checks the form of the citations, not their truth: a false
sentence followed by a valid `[Document n]` passes, so the cited passage must
be read to verify the answer. The prompt is printed only with `--show-prompt`. The only provider
implemented is Anthropic; it needs credentials (`ANTHROPIC_API_KEY` or an
`ant auth login` profile).

```bash
python phase4_rag/src/02_rag_pipeline.py --question "Comment un LSTM capture-t-il l'ordre des mots ?"
```

Without credentials, use the local exercise instead.

## Key takeaways

- Retrieval finds the documents.
- Generation phrases an answer.
- The prompt must force the model to rely on the documents.
- The system must refuse to answer if the corpus does not contain the
  information.
- TF-IDF vectors are fast to compute, but semantic embeddings encode closeness
  in meaning better.
