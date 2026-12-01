"""
PHASE 4 - Step 2: Full RAG pipeline (retrieval + generation)
=====================================================================

IMPORTANT: this script needs an API key (Anthropic or OpenAI) for the
generation part. It could NOT be tested in the original environment (no API
key was available there). The code follows the standard patterns of the
official SDKs - test it with your own API key.

The prompt and the answers are in French, like the corpus.

The RAG pipeline in 4 steps:
    1. The user asks a question
    2. The relevant documents are RETRIEVED (step 1, already tested)
    3. A PROMPT is built that includes these documents as context
    4. This prompt is sent to an LLM, which generates an answer GROUNDED
       in the documents provided (rather than in its memory alone)

This is what lets an LLM answer about private/recent data it never saw
during its training (internal documents, news...).
"""

# Reuse the search function from step 1
from importlib import import_module
import sys
import os

sys.path.append(os.path.dirname(__file__))
indexation = import_module("01_indexation_faiss")  # reuses the index already built
rechercher = indexation.rechercher

# ============================================================
# 1. BUILDING THE PROMPT WITH CONTEXT
# ============================================================
def construire_prompt(question, documents_pertinents):
    """
    Builds a prompt that forces the model to rely on the documents provided
    rather than on its general memory. This is the "prompt engineering"
    part of RAG - the quality of this construction has a huge impact on the
    quality of the answers.
    """
    contexte = "\n\n".join(
        f"[Document {i+1}]\n{doc['document']}"
        for i, doc in enumerate(documents_pertinents)
    )

    prompt = f"""Voici des documents de référence :

{contexte}

En te basant UNIQUEMENT sur les documents ci-dessus, réponds à la question suivante.
Si les documents ne contiennent pas l'information nécessaire, dis-le clairement
plutôt que d'inventer une réponse.

Question : {question}

Réponse :"""
    return prompt


# ============================================================
# 2. LLM CALL (generation)
# ============================================================
# Example with the Anthropic API (Claude). Requires: pip install anthropic
# and an ANTHROPIC_API_KEY environment variable.
def generer_reponse_anthropic(prompt):
    import anthropic

    client = anthropic.Anthropic()  # reads the key from ANTHROPIC_API_KEY
    message = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}],
    )
    return message.content[0].text


# Alternative with the OpenAI API, if you prefer GPT:
# def generer_reponse_openai(prompt):
#     from openai import OpenAI
#     client = OpenAI()  # reads the key from OPENAI_API_KEY
#     response = client.chat.completions.create(
#         model="gpt-4o-mini",
#         messages=[{"role": "user", "content": prompt}],
#     )
#     return response.choices[0].message.content


# ============================================================
# 3. PIPELINE COMPLET
# ============================================================
def repondre_avec_rag(question, k=2):
    print(f"Question: {question}\n")

    # RETRIEVAL step
    documents_pertinents = rechercher(question, k=k)
    print("--- Retrieved documents ---")
    for i, doc in enumerate(documents_pertinents, 1):
        print(f"[{i}] (score: {doc['score']:.3f}) {doc['document'][:80]}...")

    # Prompt building step
    prompt = construire_prompt(question, documents_pertinents)
    print(f"\n--- Prompt sent to the LLM ---\n{prompt}\n")

    # GENERATION step
    reponse = generer_reponse_anthropic(prompt)
    print(f"--- Generated answer ---\n{reponse}")
    return reponse


# ============================================================
# 4. TEST
# ============================================================
if __name__ == "__main__":
    repondre_avec_rag("Comment un LSTM capture-t-il l'ordre des mots ?")
