# Exercices Phase 4

Objectif : comprendre un pipeline RAG sans dependance obligatoire a une API LLM.

## Exercice 1 - RAG sans cle API

Fichier :

```bash
python phase4_rag/exercices/01_rag_sans_cle_api.py
```

Ce que tu vas faire :

1. Poser une question.
2. Retrouver les documents pertinents avec FAISS.
3. Construire le prompt RAG.
4. Generer une reponse extractive simple, sans appel LLM.

Question a comprendre :

- Quelle est la difference entre retrieval et generation ?
- Pourquoi le prompt contient-il les documents retrouves ?
- Que se passe-t-il si les documents ne contiennent pas la reponse ?

## Exercice 2 - Embeddings semantiques

Fichier :

```bash
python phase4_rag/exercices/02_embeddings_semantiques.py
```

Ce que tu vas faire :

1. Construire un index FAISS avec TF-IDF.
2. Construire un autre index FAISS avec `sentence-transformers`.
3. Comparer les documents retrouves par les deux methodes.

Question a comprendre :

- Pourquoi TF-IDF depend beaucoup des mots exacts ?
- Pourquoi des embeddings semantiques peuvent mieux retrouver le sens ?
- Pourquoi cette methode est plus lourde au premier lancement ?

## Bonus - Mini chatbot RAG local

Fichier :

```bash
python phase4_rag/exercices/03_mini_chatbot_rag_local.py
```

Mode question unique :

```bash
python phase4_rag/exercices/03_mini_chatbot_rag_local.py --question "Que combine le Retrieval-Augmented Generation pour produire une reponse ?"
```

Ce que tu vas faire :

1. Poser des questions au corpus du projet.
2. Voir les sources retrouvees avec leurs scores.
3. Observer le refus quand la question est hors corpus.

Exemples de questions :

- `Qu'est-ce que le RAG ?`
- `Pourquoi XOR est difficile ?`
- `Que montre l'exercice Allocine ?`
- `Quel est le prix du Bitcoin aujourd'hui ?`
