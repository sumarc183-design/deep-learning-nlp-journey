"""
PHASE 4 - Step 1: Indexing and vector search with FAISS
======================================================================

Before generating an answer (step 2), we first need to be able to FIND the
relevant documents in a corpus that can be huge (thousands, or even millions
of documents). Going through the whole corpus at each query would be far too
slow.

FAISS (Facebook AI Similarity Search) is a library optimised for similarity
search over large volumes of vectors, in a reasonable time.

The full pipeline:
    1. Each document is turned into a vector representation
    2. All the vectors are indexed in FAISS
    3. A question is also turned into a vector
    4. FAISS retrieves the documents whose vector is closest

Note on the representations used here: in a real production RAG system, a
dedicated pre-trained embedding encoder could be used (e.g.
`sentence-transformers`, or the OpenAI/Voyage/Cohere embedding APIs).
Here, to stay 100% testable without an external network dependency, we use
TF-IDF (since the text is rather short and technical, it works reasonably
well). This phase's README explains how to plug in learnt semantic
embeddings.
"""

import numpy as np
import faiss
from sklearn.feature_extraction.text import TfidfVectorizer

from corpus import DOCUMENTS

# ============================================================
# 1. LEXICAL VECTORISATION OF THE CORPUS (TF-IDF vectors)
# ============================================================
vectorizer = TfidfVectorizer()
document_vectors = vectorizer.fit_transform(DOCUMENTS).toarray().astype("float32")

print(f"Number of indexed documents: {len(DOCUMENTS)}")
print(f"TF-IDF vector dimension: {document_vectors.shape[1]}")

# ============================================================
# 2. NORMALISATION
# ============================================================
# Normalise the vectors so that the dot product
# is equivalent to cosine similarity. It is a standard practice
# in vector search.
faiss.normalize_L2(document_vectors)

# ============================================================
# 3. CREATING THE FAISS INDEX
# ============================================================
# IndexFlatIP = EXACT search (no approximation) by dot product
# ("IP" = Inner Product). For huge corpora (millions of documents),
# an approximate index would be used instead (e.g. IndexIVFFlat, HNSW)
# for a speed/precision trade-off.
dimension = document_vectors.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(document_vectors)

print(f"FAISS index created with {index.ntotal} vectors.")


# ============================================================
# 4. SEARCH FUNCTION
# ============================================================
def rechercher(question, k=2):
    """Returns the k most relevant documents for a given question."""
    vecteur_question = vectorizer.transform([question]).toarray().astype("float32")
    faiss.normalize_L2(vecteur_question)

    # index.search returns the distances (similarity scores) and the
    # indices of the k closest documents
    scores, indices = index.search(vecteur_question, k)

    resultats = []
    for score, idx in zip(scores[0], indices[0]):
        resultats.append({"document": DOCUMENTS[idx], "score": float(score)})
    return resultats


# ============================================================
# 5. DEMONSTRATION
# ============================================================
questions_test = [
    "Comment fonctionne l'algorithme de backpropagation ?",
    "Qu'est-ce que le RAG ?",
    "Comment un modèle peut-il éviter d'oublier ce qu'il sait déjà pendant le fine-tuning ?",
]

for question in questions_test:
    print(f"\n{'=' * 70}")
    print(f"Question: {question}")
    print(f"{'-' * 70}")
    resultats = rechercher(question, k=2)
    for i, res in enumerate(resultats, 1):
        print(f"\n  [{i}] (score: {res['score']:.3f})")
        print(f"      {res['document']}")

print(f"""
{'=' * 70}
--- Key points ---
1. The search is vector-based and lexical: TF-IDF compares the shared terms
   and their importance, without understanding their meaning on its own.
2. FAISS makes it possible to scale this search to millions of documents
   while staying fast (indexes optimised in C++).
3. Here TF-IDF is used for simplicity (100% local, no download).
   In production, semantic embeddings produced by `sentence-transformers` or
   an embedding API (OpenAI, Voyage, Cohere...) would give much finer
   semantic results (e.g. understanding that "backprop" and
   "rétropropagation" mean the same thing, even with no word in common).
""")
