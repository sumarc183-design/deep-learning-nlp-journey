"""
PHASE 4 - Step 2: RAG pipeline with an optional generation step (Anthropic)
==========================================================================

This script is optional and is NOT what the published RAG metrics measure.
The metrics in reports/rag_*.json and the online demo cover the extractive
engine only (local_rag.py: TF-IDF retrieval, score threshold, support check).

Here the same engine retrieves the passages, then an LLM writes the answer.
The only provider implemented is Anthropic (Claude), through the official
`anthropic` SDK; it needs credentials (ANTHROPIC_API_KEY or an
`ant auth login` profile). The model defaults to claude-opus-5-5 and can be
changed with the ANTHROPIC_MODEL environment variable.

Guarantees, in order:
    1. Retrieval and support check of the extractive engine: if the engine
       refuses, the LLM is not called and the refusal is returned.
    2. The prompt asks for a [Document n] citation after each sentence.
    3. The answer is checked: it must cite at least one document, every
       citation must point to a document that was provided, and every
       sentence must carry a citation (or the answer must say the documents
       do not contain the information). Otherwise it is withheld. This checks
       the form of the citations, not their truth: a false sentence followed
       by a valid [Document n] passes. Read the cited passage to verify it.
    4. The prompt is printed only with --show-prompt.

The prompt and the answers are in French, like the corpus.
Run: python phase4_rag/src/02_rag_pipeline.py --question "..." [--show-prompt]
"""

import argparse
import os
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from phase4_rag.src.local_rag import build_default_rag  # noqa: E402


DEFAULT_MODEL = "claude-opus-5-5"
NO_INFORMATION = "Les documents ne contiennent pas cette information."
_CITATION = re.compile(r"\[Document (\d+)\]")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def construire_prompt(question: str, documents: list[dict]) -> str:
    """Prompt that restricts the model to the documents and asks for citations."""
    contexte = "\n\n".join(
        f"[Document {i}]\n{doc['document']}" for i, doc in enumerate(documents, start=1)
    )
    return f"""Voici des documents de référence :

{contexte}

Réponds à la question en t'appuyant UNIQUEMENT sur ces documents.
Termine chaque phrase par la citation du document qui la justifie, au format
[Document n]. Si les documents ne contiennent pas l'information demandée,
réponds exactement : "{NO_INFORMATION}"

Question : {question}"""


def verifier_citations(answer: str, document_count: int) -> list[str]:
    """Problems found in the citations of a generated answer (empty if none).

    Presence and numbering only: the passages are not compared with the text.
    """
    text = answer.strip()
    if text == NO_INFORMATION:
        return []
    cited = [int(number) for number in _CITATION.findall(text)]
    problems = []
    if not cited:
        problems.append("the answer cites no document")
    unknown = sorted({number for number in cited if not 1 <= number <= document_count})
    if unknown:
        problems.append(f"it cites documents that were not provided: {unknown}")
    uncited = [
        sentence for sentence in _SENTENCE_END.split(text)
        if sentence.strip() and not _CITATION.search(sentence)
    ]
    if uncited:
        problems.append(f"{len(uncited)} sentence(s) without a citation")
    return problems


def generer_reponse_anthropic(prompt: str) -> str:
    """Calls Claude. Raises RuntimeError if the request is refused."""
    import anthropic

    client = anthropic.Anthropic()  # credentials from the environment
    message = client.beta.messages.create(
        model=os.getenv("ANTHROPIC_MODEL", DEFAULT_MODEL),
        max_tokens=2000,
        output_config={"effort": "low"},
        # Server-side fallback if the model declines for a policy reason.
        betas=["server-side-fallback-2026-07-01"],
        extra_body={"fallbacks": "default"},
        messages=[{"role": "user", "content": prompt}],
    )
    if message.stop_reason == "refusal":
        raise RuntimeError("The model declined to answer.")
    return "".join(block.text for block in message.content if block.type == "text")


def repondre_avec_rag(question: str, *, k: int = 3, show_prompt: bool = False,
                      generate=generer_reponse_anthropic) -> dict:
    """Retrieval and support check, then generation and citation check."""
    rag = build_default_rag()
    retrieval = rag.repondre(question, k=k)
    if retrieval["refused"]:
        return {"status": retrieval["status"], "reponse": retrieval["reponse"], "sources": []}

    documents = [doc for doc in retrieval["documents"] if doc["source"] in retrieval["used_sources"]]
    prompt = construire_prompt(question, documents)
    if show_prompt:
        print(f"--- Prompt sent to the LLM ---\n{prompt}\n")

    answer = generate(prompt)
    problems = verifier_citations(answer, len(documents))
    if problems:
        return {
            "status": "withheld",
            "reponse": "Generated answer withheld: " + "; ".join(problems) + ".",
            "sources": [doc["source"] for doc in documents],
        }
    return {"status": "answered", "reponse": answer, "sources": [doc["source"] for doc in documents]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Optional generative RAG (Anthropic).")
    parser.add_argument("--question", default="Comment un LSTM capture-t-il l'ordre des mots ?")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--show-prompt", action="store_true", help="print the full prompt")
    args = parser.parse_args()

    result = repondre_avec_rag(args.question, k=args.k, show_prompt=args.show_prompt)
    print(f"Status : {result['status']}")
    print(f"Sources: {', '.join(result['sources']) or '-'}")
    print(result["reponse"])


if __name__ == "__main__":
    main()
