# Project Card - Deep Learning NLP Journey

## Resume en une phrase

Parcours pedagogique executable qui reconstruit progressivement les briques du
deep learning applique au NLP : reseaux NumPy, representations BoW, classifieurs
lineaires et LSTM,
attention, CamemBERT et RAG local avec evaluation annotee.

## Objectif

Montrer non seulement comment utiliser des bibliotheques modernes, mais aussi
comprendre les mecanismes qu'elles automatisent et comparer chaque approche a
une baseline plus simple.

## Progression technique

1. Implementer forward pass, loss et backpropagation avec NumPy.
2. Reproduire le meme apprentissage avec l'autograd PyTorch.
3. Construire un pipeline de reference BoW + regression logistique avant le classifieur LSTM.
4. Coder scaled dot-product attention et multi-head attention a la main.
5. Fine-tuner CamemBERT et le comparer a une baseline classique.
6. Construire un RAG TF-IDF + FAISS, avec et sans generation LLM.

## Preuves reproductibles

- 32 tests unitaires, d'integration et de commandes offline.
- 5 seeds comparees sur XOR, avec 5 convergences sur 5 et une dispersion publiee.
- Validation CamemBERT sur 10 phrases, puis matrice publiee sur 20 phrases de
  test final distinctes et equilibrees.
- Historique JSON et courbes CamemBERT publies pour les 20 epochs.
- Comparaison sur Allocine reel : classifieur CamemBERT `0.905` contre pipeline BoW + regression logistique `0.775`
  d'accuracy sur un test final commun de 200 avis.
- GitHub Actions avec dependances minimales, sans telechargement de modele.
- Environnements complet et CI legere avec versions de dependances epinglees.
- 24 questions RAG annotees et 12 documents avec identifiants stables.
- Recall@3 = 1.000 et MRR = 1.000 sur l'evaluation locale publiee.
- 24 questions connues acceptees et 10 questions hors corpus refusees.
- Mini chatbot capable de citer le corpus et de refuser une question hors sujet.
- Documentation des decisions techniques et des limites par phase.

## Commandes de demonstration

```bash
pytest -q
python phase4_rag/exercices/03_mini_chatbot_rag_local.py --question "Que combine le Retrieval-Augmented Generation pour produire une reponse ?"
python phase4_rag/evaluate_retrieval.py --no-write
```

Le catalogue complet se trouve dans [commands.md](commands.md).

## Limites assumees

- Le corpus et les datasets locaux sont pedagogiques et de petite taille.
- Les performances ne sont pas transposables directement en production.
- CamemBERT et les embeddings semantiques demandent des telechargements.
- Les appels LLM dependent d'une cle API creditee.
- La CI ne lance volontairement pas les entrainements lourds.

## Ce que le projet demontre

- comprehension des fondations mathematiques du deep learning ;
- comparaison rigoureuse entre un pipeline de reference et un classifieur neuronal ;
- manipulation de PyTorch, Hugging Face, FAISS et scikit-learn ;
- conception d'un RAG local testable sans cle API ;
- evaluation, reproductibilite, CI et communication des limites.
