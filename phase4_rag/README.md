# Phase 4 - RAG

RAG signifie Retrieval-Augmented Generation : generation augmentee par
recherche.

## Objectif

Construire un pipeline qui combine :

1. retrieval : retrouver les documents pertinents ;
2. prompt : injecter ces documents dans une consigne ;
3. generation : produire une reponse basee sur les documents.

Le projet contient aussi une version sans cle API, qui remplace le LLM par
une reponse extractive simple.

## Organisation

- `src/corpus.py` : corpus de connaissances du projet.
- `src/01_indexation_faiss.py` : TF-IDF + FAISS.
- `src/02_rag_pipeline.py` : pipeline RAG avec appel LLM optionnel.
- `eval_dataset.jsonl` : questions annotees et sources attendues.
- `evaluate_retrieval.py` : Precision@K, Recall@K et MRR sans cle API.
- `evaluate_refusal.py` : acceptation valide et refus des questions hors corpus.
- `exercices/01_rag_sans_cle_api.py` : RAG local sans cle API.
- `exercices/02_embeddings_semantiques.py` : comparaison vecteurs lexicaux TF-IDF vs embeddings semantiques.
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

Resultats publies sur 24 questions annotees avec `top-k=3` :

| Metrique | Valeur |
|---|---:|
| Precision@3 moyenne | 0.333 |
| Recall@3 moyenne | 1.000 |
| MRR | 1.000 |

Les 24 sources attendues sont retrouvees dans le top 3 et classees premieres.

Evaluation du refus au seuil `0.16` :

| Metrique | Valeur |
|---|---:|
| Acceptation des 24 questions connues | 1.000 |
| Refus des 10 questions hors corpus | 1.000 |
| Balanced accuracy | 1.000 |

Le score valide minimum est `0.1912` et le score hors corpus maximum `0.1523`.
La separation est correcte sur ce jeu, mais le seuil doit etre revalide quand
le corpus ou les formulations changent.

## Avec une cle API

Le script `src/02_rag_pipeline.py` peut appeler Anthropic si la variable
`ANTHROPIC_API_KEY` est definie :

```bash
set ANTHROPIC_API_KEY=ta-cle-ici
python phase4_rag/src/02_rag_pipeline.py
```

Sans cle API, utilise plutot l'exercice local.

## A retenir

- Le retrieval retrouve les documents.
- La generation formule une reponse.
- Le prompt doit forcer le modele a s'appuyer sur les documents.
- Le systeme doit refuser de repondre si le corpus ne contient pas l'information.
- Les vecteurs TF-IDF sont rapides a calculer, mais les embeddings semantiques
  encodent mieux les proximites de sens.
