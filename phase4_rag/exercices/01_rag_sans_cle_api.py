"""
Exercice 1 - RAG sans cle API.

Un vrai RAG utilise souvent un LLM pour generer la reponse finale.
Ici, on remplace le LLM par une reponse extractive simple :
on reprend les documents retrouves et on construit une reponse courte.

Cela permet de comprendre le pipeline sans cle Anthropic/OpenAI.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from phase4_rag.src.local_rag import build_default_rag, build_extractive_answer


rag = build_default_rag()


def rechercher(question, k=2):
    return rag.rechercher(question, k=k)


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
    return build_extractive_answer(documents_pertinents, threshold=seuil_score)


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
