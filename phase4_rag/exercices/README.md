# Phase 4 exercises

Goal: understand a RAG pipeline without a mandatory dependency on an LLM API.

## Exercise 1 - RAG without an API key

File:

```bash
python phase4_rag/exercices/01_rag_sans_cle_api.py
```

What you will do:

1. Ask a question.
2. Retrieve the relevant documents with FAISS.
3. Build the RAG prompt.
4. Generate a simple extractive answer, with no LLM call.

To understand:

- What is the difference between retrieval and generation?
- Why does the prompt contain the retrieved documents?
- What happens if the documents do not contain the answer?

## Exercise 2 - Semantic embeddings

File:

```bash
python phase4_rag/exercices/02_embeddings_semantiques.py
```

What you will do:

1. Build a FAISS index with TF-IDF.
2. Build another FAISS index with `sentence-transformers`.
3. Compare the documents retrieved by the two methods.

To understand:

- Why does TF-IDF depend heavily on the exact words?
- Why can semantic embeddings retrieve meaning better?
- Why is this method heavier on the first run?

## Bonus - Local mini RAG chatbot

File:

```bash
python phase4_rag/exercices/03_mini_chatbot_rag_local.py
```

Single-question mode:

```bash
python phase4_rag/exercices/03_mini_chatbot_rag_local.py --question "Que combine le Retrieval-Augmented Generation pour produire une reponse ?"
```

What you will do:

1. Ask questions to the project corpus (in French, like the corpus).
2. See the retrieved sources with their scores.
3. Observe the refusal when the question is out of corpus.

Example questions:

- `Qu'est-ce que le RAG ?` (What is RAG?)
- `Pourquoi XOR est difficile ?` (Why is XOR hard?)
- `Que montre l'exercice Allocine ?` (What does the Allociné exercise show?)
- `Quel est le prix du Bitcoin aujourd'hui ?` (What is the Bitcoin price today? — out of corpus)
