"""
PHASE 4 - Étape 2 : Pipeline RAG complet (recherche + génération)
=====================================================================

⚠️ IMPORTANT : ce script nécessite une clé API (Anthropic ou OpenAI)
pour la partie génération. Je n'ai PAS pu le tester dans mon environnement
(pas de clé API disponible ici). Le code suit les patterns standards des
SDKs officiels — teste-le avec ta propre clé API et montre-moi l'erreur
si besoin.

Le pipeline RAG en 4 étapes :
    1. L'utilisateur pose une question
    2. On RETROUVE les documents pertinents (étape 1, déjà testée)
    3. On construit un PROMPT qui inclut ces documents comme contexte
    4. On envoie ce prompt à un LLM, qui génère une réponse ANCRÉE
       dans les documents fournis (plutôt que dans sa seule mémoire)

C'est ce qui permet à un LLM de répondre sur des données privées/récentes
qu'il n'a jamais vues pendant son entraînement (docs internes, actualité...).
"""

# On réutilise la fonction de recherche de l'étape 1
from importlib import import_module
import sys
import os

sys.path.append(os.path.dirname(__file__))
indexation = import_module("01_indexation_faiss")  # réutilise l'index déjà construit
rechercher = indexation.rechercher

# ============================================================
# 1. CONSTRUCTION DU PROMPT AVEC CONTEXTE
# ============================================================
def construire_prompt(question, documents_pertinents):
    """
    Construit un prompt qui force le modèle à s'appuyer sur les documents
    fournis plutôt que sur sa mémoire générale. C'est la partie
    "prompt engineering" du RAG — la qualité de cette construction a un
    impact énorme sur la qualité des réponses.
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
# 2. APPEL AU LLM (génération)
# ============================================================
# Exemple avec l'API Anthropic (Claude). Nécessite : pip install anthropic
# et une variable d'environnement ANTHROPIC_API_KEY définie.
def generer_reponse_anthropic(prompt):
    import anthropic

    client = anthropic.Anthropic()  # lit la clé depuis ANTHROPIC_API_KEY
    message = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}],
    )
    return message.content[0].text


# Alternative avec l'API OpenAI, si tu préfères GPT :
# def generer_reponse_openai(prompt):
#     from openai import OpenAI
#     client = OpenAI()  # lit la clé depuis OPENAI_API_KEY
#     response = client.chat.completions.create(
#         model="gpt-4o-mini",
#         messages=[{"role": "user", "content": prompt}],
#     )
#     return response.choices[0].message.content


# ============================================================
# 3. PIPELINE COMPLET
# ============================================================
def repondre_avec_rag(question, k=2):
    print(f"Question : {question}\n")

    # Étape RETRIEVAL
    documents_pertinents = rechercher(question, k=k)
    print("--- Documents retrouvés ---")
    for i, doc in enumerate(documents_pertinents, 1):
        print(f"[{i}] (score: {doc['score']:.3f}) {doc['document'][:80]}...")

    # Étape construction du prompt
    prompt = construire_prompt(question, documents_pertinents)
    print(f"\n--- Prompt envoyé au LLM ---\n{prompt}\n")

    # Étape GENERATION
    reponse = generer_reponse_anthropic(prompt)
    print(f"--- Réponse générée ---\n{reponse}")
    return reponse


# ============================================================
# 4. TEST
# ============================================================
if __name__ == "__main__":
    repondre_avec_rag("Comment un LSTM capture-t-il l'ordre des mots ?")
