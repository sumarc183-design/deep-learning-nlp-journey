"""
Mini chatbot RAG local, sans cle API.

Le chatbot :
1. indexe le corpus avec TF-IDF + FAISS ;
2. retrouve les documents pertinents pour une question ;
3. refuse de repondre si le meilleur score est trop faible ;
4. produit une reponse extractive simple.

Mode interactif :
    python phase4_rag/exercices/03_mini_chatbot_rag_local.py

Mode question unique :
    python phase4_rag/exercices/03_mini_chatbot_rag_local.py --question "Qu'est-ce que le RAG ?"
"""

import argparse
import os
import sys

import faiss
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from corpus import DOCUMENTS


STOP_WORDS_FR = [
    "a",
    "au",
    "aux",
    "avec",
    "ce",
    "ces",
    "comment",
    "dans",
    "de",
    "des",
    "du",
    "elle",
    "en",
    "est",
    "et",
    "il",
    "la",
    "le",
    "les",
    "peut",
    "pour",
    "qu",
    "que",
    "quel",
    "quelle",
    "qui",
    "se",
    "son",
    "sur",
    "un",
    "une",
]


class MiniRAG:
    def __init__(self, documents):
        self.documents = documents
        self.vectorizer = TfidfVectorizer(stop_words=STOP_WORDS_FR)
        self.embeddings = self.vectorizer.fit_transform(documents).toarray().astype("float32")
        faiss.normalize_L2(self.embeddings)

        self.index = faiss.IndexFlatIP(self.embeddings.shape[1])
        self.index.add(self.embeddings)

    def rechercher(self, question, k=3):
        vecteur_question = self.vectorizer.transform([question]).toarray().astype("float32")
        faiss.normalize_L2(vecteur_question)
        scores, indices = self.index.search(vecteur_question, k)

        resultats = []
        for score, idx in zip(scores[0], indices[0]):
            resultats.append({"score": float(score), "document": self.documents[idx]})
        return resultats

    def repondre(self, question, k=3, seuil_score=0.16):
        resultats = self.rechercher(question, k=k)
        meilleur_score = resultats[0]["score"]

        if meilleur_score < seuil_score:
            return {
                "reponse": (
                    "Je ne trouve pas assez d'information dans le corpus pour "
                    "repondre correctement."
                ),
                "documents": resultats,
            }

        documents_utiles = [res["document"] for res in resultats if res["score"] >= seuil_score]
        reponse = "D'apres le corpus : " + " ".join(documents_utiles)
        return {"reponse": reponse, "documents": resultats}


def afficher_resultat(resultat, afficher_sources=True):
    print("\nReponse :")
    print(resultat["reponse"])

    if afficher_sources:
        print("\nSources retrouvees :")
        for i, doc in enumerate(resultat["documents"], 1):
            print(f"[{i}] score={doc['score']:.3f} | {doc['document'][:140]}...")


def mode_interactif(rag):
    print("Mini chatbot RAG local")
    print("Tape une question, ou 'exit' pour quitter.\n")

    while True:
        question = input("Question > ").strip()
        if question.lower() in {"exit", "quit", "q"}:
            print("Fin du chatbot.")
            break
        if not question:
            continue

        resultat = rag.repondre(question)
        afficher_resultat(resultat)
        print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", type=str, default=None)
    parser.add_argument("--no-sources", action="store_true")
    args = parser.parse_args()

    rag = MiniRAG(DOCUMENTS)

    if args.question:
        resultat = rag.repondre(args.question)
        afficher_resultat(resultat, afficher_sources=not args.no_sources)
    else:
        mode_interactif(rag)


if __name__ == "__main__":
    main()
