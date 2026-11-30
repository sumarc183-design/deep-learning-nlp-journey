# Phase 4 - RAG

RAG signifie Retrieval-Augmented Génération : génération augmentée par
recherche.

## Objectif

Construire un pipeline qui combine :

1. retrieval : retrouver les documents pertinents ;
2. prompt : injecter ces documents dans une consigne ;
3. génération : produire une réponse basée sur les documents.

Le projet contient aussi une version sans clé API, qui remplace le LLM par
une réponse extractive simple.

## Organisation

- `src/corpus.py` : corpus de connaissances du projet.
- `src/01_indexation_faiss.py` : TF-IDF + FAISS.
- `src/02_rag_pipeline.py` : pipeline RAG avec appel LLM optionnel.
- `eval_dataset.jsonl` : questions annotées et sources attendues.
- `evaluate_retrieval.py` : Precision@K, Recall@K et MRR sans clé API.
- `evaluate_refusal.py` : acceptation valide et refus des questions hors corpus.
- `exercices/01_rag_sans_cle_api.py` : RAG local sans clé API.
- `exercices/02_embeddings_semantiques.py` : comparaison vecteurs lexicaux TF-IDF vs embeddings sémantiques.
- `exercices/03_mini_chatbot_rag_local.py` : mini chatbot RAG local.

## Commandes utiles

```bash
python phase4_rag/src/01_indexation_faiss.py
python phase4_rag/exercices/01_rag_sans_cle_api.py
python phase4_rag/exercices/02_embeddings_semantiques.py
python phase4_rag/exercices/03_mini_chatbot_rag_local.py
python phase4_rag/evaluate_retrieval.py
python phase4_rag/evaluate_refusal.py --no-write
```

Résultats publiés sur 24 questions annotées avec `top-k=3` :

| Métrique | Valeur |
|---|---:|
| Precision@3 moyenne | 0.333 |
| Recall@3 moyenne | 1.000 |
| MRR | 1.000 |

Les 24 sources attendues sont retrouvées dans le top 3 et classées premières.

Évaluation du refus au seuil `0.16` :

| Métrique | Valeur |
|---|---:|
| Acceptation des 24 questions connues | 1.000 |
| Refus des 10 questions hors corpus | 1.000 |
| Balanced accuracy | 1.000 |

Le score valide minimum est `0.1912` et le score hors corpus maximum `0.1523`.
La séparation est correcte sur ce jeu, mais le seuil doit être revalidé quand
le corpus ou les formulations changent.

## Avec une clé API

Le script `src/02_rag_pipeline.py` peut appeler Anthropic si la variable
`ANTHROPIC_API_KEY` est définie :

```bash
set ANTHROPIC_API_KEY=ta-cle-ici
python phase4_rag/src/02_rag_pipeline.py
```

Sans clé API, utilise plutôt l'exercice local.

## À retenir

- Le retrieval retrouve les documents.
- La génération formule une réponse.
- Le prompt doit forcer le modèle à s'appuyer sur les documents.
- Le système doit refuser de répondre si le corpus ne contient pas l'information.
- Les vecteurs TF-IDF sont rapides à calculer, mais les embeddings sémantiques
  encodent mieux les proximites de sens.
