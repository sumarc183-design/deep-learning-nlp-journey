# Commandes du projet

Toutes les commandes ci-dessous sont à lancer depuis la racine du dépôt. Les
chemins avec `/` fonctionnent dans PowerShell, Bash et zsh.

Le projet cible Python `3.11` à `3.13`. L'environnement complet est défini par
`requirements.txt`; `requirements-ci.txt` contient uniquement les dépendances
des tests offline.

## Vérification rapide et offline

Ces commandes ne téléchargent aucun modèle et ne demandent aucune clé API.

| Objectif | Commande |
|---|---|
| Toute la suite de tests | `pytest -q` |
| Smoke tests des commandes | `pytest -q tests/test_commands.py -vv` |
| Réseau XOR NumPy | `python phase1_fondamentaux/01_reseau_from_scratch_numpy.py` |
| Comparaison de seeds XOR | `python phase1_fondamentaux/03_experience_seeds_numpy.py` |
| Pipeline BoW + régression logistique | `python phase2_nlp_classique/src/01_bag_of_words_baseline.py` |
| Attention NumPy | `python phase3_transformers/src/01_attention_from_scratch.py` |
| RAG extractif | `python phase4_rag/exercices/01_rag_sans_cle_api.py` |
| Évaluation RAG | `python phase4_rag/evaluate_retrieval.py --no-write` |
| Évaluation du refus RAG | `python phase4_rag/evaluate_refusal.py --no-write` |
| Chatbot, question unique | `python phase4_rag/exercices/03_mini_chatbot_rag_local.py --question "Que combine le Retrieval-Augmented Generation pour produire une reponse ?"` |

## Interface Streamlit offline

Installation et lancement sous PowerShell :

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Équivalent Bash ou zsh :

```bash
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m streamlit run app.py
```

Les vues de synthèse et d'expériences lisent les artefacts déjà publiés dans
`reports/`. La vue RAG exécute uniquement le moteur local TF-IDF + FAISS.

## PyTorch local

Ces commandes utilisent PyTorch mais ne téléchargent pas de dataset externe.

```powershell
python phase1_fondamentaux/02_reseau_pytorch.py
python phase1_fondamentaux/exercices/03_deux_couches_cachees_pytorch.py
python phase2_nlp_classique/src/03_lstm_classification.py
```

## Téléchargements Hugging Face

Ces commandes peuvent télécharger un dataset ou un modèle lors du premier
lancement. Elles ne sont pas exécutées dans la CI.

```powershell
python phase2_nlp_classique/exercices/01_bow_allocine_dataset.py --max-train 1000 --max-test 200
python phase3_transformers/src/02_fine_tuning_camembert.py --epochs 20 --metrics-output reports/camembert_metrics.json --history-output reports/camembert_training_history.json --save-confusion-matrix reports/figures/camembert_confusion_matrix.png --save-training-curve reports/figures/camembert_training_curve.png
python phase3_transformers/exercices/02_comparer_bow_camembert_allocine.py --max-train 200 --max-validation 100 --max-test 200 --epochs 3 --metrics-output reports/allocine_model_comparison.json --save-figure reports/figures/allocine_model_comparison.png
python phase4_rag/exercices/02_embeddings_semantiques.py
```

## Génération avec Anthropic

Cette commande exige une clé `ANTHROPIC_API_KEY` valide et un compte crédité.
Ne versionne jamais la clé dans Git.

```powershell
$env:ANTHROPIC_API_KEY="ta-cle-locale"
python phase4_rag/src/02_rag_pipeline.py
Remove-Item Env:ANTHROPIC_API_KEY
```

Équivalent Bash ou zsh :

```bash
export ANTHROPIC_API_KEY="ta-cle-locale"
python phase4_rag/src/02_rag_pipeline.py
unset ANTHROPIC_API_KEY
```

## Génération des figures du README

```bash
python phase1_fondamentaux/01_reseau_from_scratch_numpy.py --save-figure reports/figures/xor_loss_curve.png
python phase4_rag/evaluate_retrieval.py --no-write --save-figure reports/figures/rag_retrieval_metrics.png
```

La version RAG locale reste la démonstration recommandée lorsqu'aucune clé
créditée n'est disponible.
