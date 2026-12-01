"""
Local mini RAG chatbot, without an API key.

The chatbot:
1. indexes the corpus with TF-IDF + FAISS;
2. retrieves the relevant documents for a question;
3. refuses to answer if the best score is too low;
4. produces a simple extractive answer.

The corpus, the questions and the answers are in French.

Interactive mode:
    python phase4_rag/exercices/03_mini_chatbot_rag_local.py

Single-question mode:
    python phase4_rag/exercices/03_mini_chatbot_rag_local.py --question "Que combine le Retrieval-Augmented Generation pour produire une reponse ?"
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from phase4_rag.src.local_rag import LocalRAG, build_default_rag


MiniRAG = LocalRAG


def afficher_resultat(resultat, afficher_sources=True):
    print("\nAnswer:")
    print(resultat["reponse"])

    if afficher_sources:
        print("\nRetrieved sources:")
        for i, doc in enumerate(resultat["documents"], 1):
            print(
                f"[{i}] {doc['source']} | score={doc['score']:.3f} | "
                f"{doc['document'][:140]}..."
            )


def mode_interactif(rag):
    print("Local mini RAG chatbot")
    print("Type a question (in French), or 'exit' to quit.\n")

    while True:
        question = input("Question > ").strip()
        if question.lower() in {"exit", "quit", "q"}:
            print("End of the chatbot.")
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

    rag = build_default_rag()

    if args.question:
        resultat = rag.repondre(args.question)
        afficher_resultat(resultat, afficher_sources=not args.no_sources)
    else:
        mode_interactif(rag)


if __name__ == "__main__":
    main()
