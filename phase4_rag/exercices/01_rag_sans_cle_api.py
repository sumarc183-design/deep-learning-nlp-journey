"""
Exercice 1 - RAG sans cle API.

Un vrai RAG utilise souvent un LLM pour generer la reponse finale.
Ici, on remplace le LLM par une reponse extractive simple :
on reprend les documents retrouves et on construit une reponse courte.

Cela permet de comprendre le pipeline sans cle Anthropic/OpenAI.
"""

import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

import faiss
import numpy as np
from corpus import DOCUMENT_IDS, DOCUMENTS
from sklearn.feature_extraction.text import TfidfVectorizer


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


vectorizer = TfidfVectorizer(stop_words=STOP_WORDS_FR)
embeddings = vectorizer.fit_transform(DOCUMENTS).toarray().astype("float32")
faiss.normalize_L2(embeddings)

index = faiss.IndexFlatIP(embeddings.shape[1])
index.add(embeddings)


def rechercher(question, k=2):
    vecteur_question = vectorizer.transform([question]).toarray().astype("float32")
    faiss.normalize_L2(vecteur_question)
    scores, indices = index.search(vecteur_question, k)

    resultats = []
    for score, idx in zip(scores[0], indices[0]):
        resultats.append({
            "source": DOCUMENT_IDS[idx],
            "document": DOCUMENTS[idx],
            "score": float(score),
        })
    return resultats


def construire_prompt(question, documents_pertinents):
    contexte = "\n\n".join(
        f"[Document {i + 1}]\n{doc['document']}"
        for i, doc in enumerate(documents_pertinents)
    )

    return f"""Voici des documents de reference :

{contexte}

En te basant uniquement sur les documents ci-dessus, reponds a la question.
Si les documents ne contiennent pas l'information necessaire, dis-le clairement.

Question : {question}

Reponse :"""


def generer_reponse_sans_llm(documents_pertinents, seuil_score=0.16):
    """
    Simulation simple :
    - si le meilleur score est trop bas, on refuse de repondre ;
    - sinon, on synthese les documents retrouves en les listant.
    """
    if not documents_pertinents:
        return (
            "Je ne trouve pas assez d'information dans les documents fournis "
            "pour repondre correctement."
        )

    meilleur_score = documents_pertinents[0]["score"]
    if meilleur_score < seuil_score:
        return (
            "Je ne trouve pas assez d'information dans les documents fournis "
            "pour repondre correctement."
        )

    phrases = [doc["document"] for doc in documents_pertinents]
    return "D'apres les documents retrouves : " + " ".join(phrases)


def repondre_avec_rag_sans_cle(question, k=2):
    print(f"Question : {question}\n")

    documents_pertinents = rechercher(question, k=k)
    print("--- Documents retrouves ---")
    for i, doc in enumerate(documents_pertinents, 1):
        print(f"[{i}] score={doc['score']:.3f} | {doc['document']}")

    prompt = construire_prompt(question, documents_pertinents)
    print(f"\n--- Prompt RAG construit ---\n{prompt}")

    reponse = generer_reponse_sans_llm(documents_pertinents)
    print(f"\n--- Reponse sans LLM ---\n{reponse}")


if __name__ == "__main__":
    questions = [
        "Comment un LSTM capture-t-il l'ordre des mots ?",
        "Qu'est-ce que le RAG ?",
        "Quel est le prix du Bitcoin aujourd'hui ?",
    ]

    for question in questions:
        print("\n" + "=" * 70)
        repondre_avec_rag_sans_cle(question, k=2)
