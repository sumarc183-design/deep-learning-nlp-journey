"""
Exercice 2 - Comparer vecteurs TF-IDF et embeddings semantiques.

Objectif :
Comparer deux manieres de transformer les documents en vecteurs :

1. TF-IDF :
   - rapide
   - local
   - base surtout sur les mots partages

2. Sentence Transformers :
   - plus lourd
   - telecharge un modele la premiere fois
   - capture mieux le sens des phrases

Commande :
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
    print("Methode 1 : TF-IDF")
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
    print("Methode 2 : embeddings semantiques")
    print("=" * 70)

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print(
            "sentence-transformers n'est pas installe. Lance :\n"
            "pip install sentence-transformers"
        )
        return

    nom_modele = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    print(f"Chargement du modele : {nom_modele}")
    print("La premiere execution peut telecharger le modele.")

    model = SentenceTransformer(nom_modele)
    embeddings_semantiques = normaliser(model.encode(DOCUMENTS, convert_to_numpy=True))
    index = construire_index(embeddings_semantiques)

    for question in QUESTIONS:
        vecteur_question = normaliser(model.encode([question], convert_to_numpy=True))
        resultats = rechercher(index, vecteur_question, DOCUMENTS)
        afficher_resultats(question, resultats)


def afficher_resultats(question, resultats):
    print(f"\nQuestion : {question}")
    for i, res in enumerate(resultats, 1):
        print(f"[{i}] score={res['score']:.3f}")
        print(f"    {res['document']}")


if __name__ == "__main__":
    demo_tfidf()
    demo_sentence_transformers()

    print("""
--- A retenir ---
TF-IDF marche bien quand la question partage des mots avec les documents.
Les embeddings semantiques peuvent mieux marcher quand les mots changent
mais que le sens reste proche.

A toi de jouer :
- change les questions dans QUESTIONS ;
- ajoute un document dans phase4_rag/src/corpus.py ;
- compare quelle representation permet a l'index de retrouver le meilleur document.
""")
