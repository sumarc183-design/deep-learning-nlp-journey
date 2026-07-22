# Phase 4 — RAG (Retrieval-Augmented Generation)

## Objectif
Construire un pipeline qui combine recherche d'information et génération
de texte, pour que les réponses d'un LLM s'appuient sur des documents
réels plutôt que sur sa seule mémoire. C'est l'architecture derrière la
plupart des assistants IA d'entreprise (chatbots sur documentation
interne, support client, etc.).

## Contenu

| Fichier | Ce qu'on apprend | Testé ici ? |
|---|---|---|
| `src/corpus.py` | Petit corpus de connaissances sur des concepts de deep learning | — |
| `src/01_indexation_faiss.py` | Vectorisation (TF-IDF) + indexation + recherche de similarité avec FAISS | ✅ Oui, tourne et retrouve les bons documents |
| `src/02_rag_pipeline.py` | Pipeline complet : recherche → construction de prompt → génération via LLM | ⚠️ Retrieval + prompt testés, mais **l'appel au LLM nécessite une clé API** (Anthropic ou OpenAI) — voir note ci-dessous |

## ⚠️ Note importante sur l'appel au LLM

La partie recherche (`01_indexation_faiss.py`) et la construction du
prompt dans `02_rag_pipeline.py` ont été testées et fonctionnent. En
revanche, l'appel final au LLM (`generer_reponse_anthropic`) nécessite
une clé API que je n'ai pas dans mon environnement de préparation — donc
cette partie n'a **pas été exécutée**.

Pour la tester chez toi :
```bash
pip install anthropic
export ANTHROPIC_API_KEY="ta-clé-ici"
python3 02_rag_pipeline.py
```
Montre-moi l'erreur si tu en rencontres une.

## Points clés à retenir

1. **Retrieval ≠ génération** : ce sont deux briques indépendantes.
   La recherche retrouve les documents pertinents ; le LLM les synthétise
   en réponse naturelle
2. **La qualité des embeddings compte énormément** : ici on utilise
   TF-IDF (simple, local), mais en production des embeddings sémantiques
   (sentence-transformers, API d'embeddings) captent bien mieux le sens
   au-delà des mots exacts partagés
3. **Le prompt est la clé** : demander explicitement au modèle de ne
   répondre qu'à partir des documents fournis réduit les hallucinations
4. **FAISS scale** : `IndexFlatIP` fait une recherche exacte (bien pour
   un petit corpus comme le nôtre) ; sur des millions de documents, on
   utiliserait un index approximatif (`IndexIVFFlat`, HNSW) pour rester rapide

## Comment exécuter
```bash
cd src
python3 01_indexation_faiss.py    # fonctionne partout, 100% local

python3 02_rag_pipeline.py         # nécessite une clé API (Anthropic ou OpenAI)
```

## Pour aller plus loin (exercices)
- Remplace TF-IDF par de vrais embeddings sémantiques (`sentence-transformers`, modèle `all-MiniLM-L6-v2` par exemple)
- Agrandis le corpus avec de vrais documents (ta documentation de projet, des articles...)
- Ajoute un mécanisme de "re-ranking" : récupérer 10 documents avec FAISS, puis n'en garder que les 3 meilleurs avec un modèle plus précis
- Compare les réponses générées avec/sans RAG (même question, avec et sans contexte injecté) pour bien voir la différence
