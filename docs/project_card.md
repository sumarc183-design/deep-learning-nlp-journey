# Project Card - Deep Learning NLP Journey

## Résumé en une phrase

Parcours pédagogique exécutable qui reconstruit progressivement les briques du
deep learning appliqué au NLP : réseaux NumPy, représentations BoW, classifieurs
linéaires et LSTM,
attention, CamemBERT et RAG local avec évaluation annotée.

## Objectif

Montrer non seulement comment utiliser des bibliothèques modernes, mais aussi
comprendre les mécanismes qu'elles automatisent et comparer chaque approche à
une baseline plus simple.

## Progression technique

1. Implémenter forward pass, loss et backpropagation avec NumPy.
2. Reproduire le même apprentissage avec l'autograd PyTorch.
3. Construire un pipeline de référence BoW + régression logistique avant le classifieur LSTM.
4. Coder scaled dot-product attention et multi-head attention à la main.
5. Fine-tuner CamemBERT et le comparer à une baseline classique.
6. Construire un RAG TF-IDF + FAISS, avec et sans génération LLM.

## Preuves reproductibles

- 32 tests unitaires, d'intégration et de commandes offline.
- 5 seeds comparées sur XOR, avec 5 convergences sur 5 et une dispersion publiée.
- Validation CamemBERT sur 10 phrases, puis matrice publiée sur 20 phrases de
  test final distinctes et équilibrées.
- Historique JSON et courbes CamemBERT publiés pour les 20 epochs.
- Comparaison sur Allociné réel : classifieur CamemBERT `0.905` contre pipeline BoW + régression logistique `0.775`
  d'accuracy sur un test final commun de 200 avis.
- GitHub Actions avec dépendances minimales, sans téléchargement de modèle.
- Environnements complet et CI légère avec versions de dépendances épinglées.
- 24 questions RAG annotées et 12 documents avec identifiants stables.
- Recall@3 = 1.000 et MRR = 1.000 sur l'évaluation locale publiée.
- 24 questions connues acceptées et 10 questions hors corpus refusées.
- Mini chatbot capable de citer le corpus et de refuser une question hors sujet.
- Documentation des décisions techniques et des limites par phase.

## Commandes de démonstration

```bash
pytest -q
python phase4_rag/exercices/03_mini_chatbot_rag_local.py --question "Que combine le Retrieval-Augmented Generation pour produire une reponse ?"
python phase4_rag/evaluate_retrieval.py --no-write
```

Le catalogue complet se trouve dans [commands.md](commands.md).

## Limites assumées

- Le corpus et les datasets locaux sont pédagogiques et de petite taille.
- Les performances ne sont pas transposables directement en production.
- CamemBERT et les embeddings sémantiques demandent des téléchargements.
- Les appels LLM dépendent d'une clé API créditée.
- La CI ne lance volontairement pas les entraînements lourds.

## Ce que le projet démontre

- compréhension des fondations mathématiques du deep learning ;
- comparaison rigoureuse entre un pipeline de référence et un classifieur neuronal ;
- manipulation de PyTorch, Hugging Face, FAISS et scikit-learn ;
- conception d'un RAG local testable sans clé API ;
- évaluation, reproductibilité, CI et communication des limites.
