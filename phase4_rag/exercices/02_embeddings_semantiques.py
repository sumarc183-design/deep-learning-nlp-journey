"""
Exercise 2 - Compare TF-IDF vectors and semantic embeddings.

Goal:
Compare two ways of turning the documents into vectors:

1. TF-IDF:
   - fast
   - local
   - based mostly on shared words

2. Sentence Transformers:
   - heavier
   - downloads a model the first time
   - captures the meaning of sentences better

Command:
    python phase4_rag/exercices/02_embeddings_semantiques.py
"""

import os
import sys

import faiss
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from corpus import DOCUMENTS


QUESTIONS = [
    "Comment fonctionne la retropropagation ?",
    "Comment un modele evite-t-il le catastrophic forgetting ?",
    "Comment decouper un mot inconnu en morceaux ?",
    "Qu'est-ce que le RAG ?",
]


def normaliser(vecteurs):
    vecteurs = vecteurs.astype("float32")
    faiss.normalize_L2(vecteurs)
    return vecteurs


def construire_index(vecteurs):
    index = faiss.IndexFlatIP(vecteurs.shape[1])
    index.add(vecteurs)
    return index


def rechercher(index, vecteur_question, documents, k=2):
    scores, indices = index.search(vecteur_question, k)
    resultats = []
    for score, idx in zip(scores[0], indices[0]):
        resultats.append({"score": float(score), "document": documents[idx]})
    return resultats


def demo_tfidf():
    print("\n" + "=" * 70)
    print("Method 1: TF-IDF")
    print("=" * 70)

    vectorizer = TfidfVectorizer()
    vecteurs_tfidf = normaliser(vectorizer.fit_transform(DOCUMENTS).toarray())
    index = construire_index(vecteurs_tfidf)

    for question in QUESTIONS:
        vecteur_question = normaliser(vectorizer.transform([question]).toarray())
        resultats = rechercher(index, vecteur_question, DOCUMENTS)
        afficher_resultats(question, resultats)


def demo_sentence_transformers():
    print("\n" + "=" * 70)
    print("Method 2: semantic embeddings")
    print("=" * 70)

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print(
            "sentence-transformers is not installed. Run:\n"
            "pip install sentence-transformers"
        )
        return

    nom_modele = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    print(f"Loading the model: {nom_modele}")
    print("The first run may download the model.")

    model = SentenceTransformer(nom_modele)
    embeddings_semantiques = normaliser(model.encode(DOCUMENTS, convert_to_numpy=True))
    index = construire_index(embeddings_semantiques)

    for question in QUESTIONS:
        vecteur_question = normaliser(model.encode([question], convert_to_numpy=True))
        resultats = rechercher(index, vecteur_question, DOCUMENTS)
        afficher_resultats(question, resultats)


def afficher_resultats(question, resultats):
    print(f"\nQuestion: {question}")
    for i, res in enumerate(resultats, 1):
        print(f"[{i}] score={res['score']:.3f}")
        print(f"    {res['document']}")


if __name__ == "__main__":
    demo_tfidf()
    demo_sentence_transformers()

    print("""
--- Key takeaways ---
TF-IDF works well when the question shares words with the documents.
Semantic embeddings can work better when the words change but the meaning
stays close.

Your turn:
- change the questions in QUESTIONS;
- add a document to phase4_rag/src/corpus.py;
- compare which representation lets the index find the best document.
""")
