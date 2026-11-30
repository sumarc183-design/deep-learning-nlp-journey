# Feuille de route

Ce document distingue ce qui est livré de ce qui reste à faire. Les priorités
reprennent les pistes « À améliorer » de [limitations.md](limitations.md) et la
section « À faire avant une version plus solide ».

## Livré

| Phase | État | Livrable | Preuve |
|---|---|---|---|
| 1 - Fondamentaux | Terminé | Réseau NumPy from scratch, puis PyTorch ; portes AND / OR / XOR | Courbes XOR, convergence 5 seeds sur 5, tests |
| 2 - NLP classique | Terminé | Bag of Words, TF-IDF, bigrammes, embeddings, LSTM ; comparaison sur Allociné | Rapport de synthèse, figures |
| 3 - Transformers | Terminé | Attention et multi-head codés à la main ; fine-tuning CamemBERT | Matrice de confusion, courbes de validation |
| 4 - RAG | Terminé | RAG local TF-IDF + FAISS, réponse extractive, refus hors corpus | Recall@3, MRR, balanced accuracy du refus |
| Interface | Terminé | Interface Streamlit hors ligne : synthèse, expériences, RAG, glossaire | `app.py`, sans clé API |
| Qualité | Terminé | Tests hors ligne et CI GitHub Actions | `tests/`, `.github/workflows/tests.yml` |

## Améliorations prioritaires

| Priorité | Sujet | Objectif | Critère de complétion |
|---|---|---|---|
| Haute | Démo en ligne | Publier l'interface Streamlit hors ligne | Lien public dans le README et le portfolio |
| Haute | Allociné à pleine échelle | Fine-tuner CamemBERT sur tout le corpus Allociné (GPU Kaggle ou Colab), et plus seulement sur 200 avis | Métriques sur le jeu de test complet, avec IC bootstrap |
| Haute | Rigueur des comparaisons | Partition fixe documentée ou validation croisée ; précision, rappel et F1 avec IC ; une baseline à chaque phase | Tableau comparatif reproductible par phase |
| Moyenne | Plusieurs seeds | Répéter les expériences Allociné et CamemBERT sur plusieurs seeds | Moyenne et écart-type publiés pour chaque modèle |
| Moyenne | Évaluation du RAG | Évaluer les embeddings sémantiques sur le même jeu annoté que TF-IDF ; questions multi-sources et hors corpus plus adversariales ; recalibrer le seuil de refus sur plus de données | Jeu versionné, seuil choisi sur un jeu distinct de celui qui mesure |
| Moyenne | Phase 5 - RAG génératif local | LLM local (Ollama) et reranker, avec évaluation de faithfulness | Réponses générées citant leurs sources, métriques sur jeu annoté |
| Basse | Analyse des erreurs | Explorer les erreurs de classification dans la démo Streamlit | Onglet dédié |
| Basse | Outillage | Passer à `uv` et ajouter `pre-commit` (ruff, tests) | Verrouillage des versions et vérifications avant commit |

## Hors périmètre

- Production d'un service multi-utilisateur, authentification ou SLA.
- Conclusions générales sur des données réelles à grande échelle à partir des
  corpus pédagogiques.
