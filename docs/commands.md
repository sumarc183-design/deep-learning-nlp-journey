# Commandes du projet

Toutes les commandes ci-dessous sont a lancer depuis la racine du depot. Les
chemins avec `/` fonctionnent dans PowerShell, Bash et zsh.

Le projet cible Python `3.11` a `3.13`. L'environnement complet est defini par
`requirements.txt`; `requirements-ci.txt` contient uniquement les dependances
des tests offline.

## Verification rapide et offline

Ces commandes ne telechargent aucun modele et ne demandent aucune cle API.

| Objectif | Commande |
|---|---|
| Toute la suite de tests | `pytest -q` |
| Smoke tests des commandes | `pytest -q tests/test_commands.py -vv` |
| Reseau XOR NumPy | `python phase1_fondamentaux/01_reseau_from_scratch_numpy.py` |
| Comparaison de seeds XOR | `python phase1_fondamentaux/03_experience_seeds_numpy.py` |
| Pipeline BoW + regression logistique | `python phase2_nlp_classique/src/01_bag_of_words_baseline.py` |
| Attention NumPy | `python phase3_transformers/src/01_attention_from_scratch.py` |
| RAG extractif | `python phase4_rag/exercices/01_rag_sans_cle_api.py` |
| Evaluation RAG | `python phase4_rag/evaluate_retrieval.py --no-write` |
| Evaluation du refus RAG | `python phase4_rag/evaluate_refusal.py --no-write` |
| Chatbot, question unique | `python phase4_rag/exercices/03_mini_chatbot_rag_local.py --question "Que combine le Retrieval-Augmented Generation pour produire une reponse ?"` |

## Interface Streamlit offline

Installation et lancement sous PowerShell :

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Equivalent Bash ou zsh :

```bash
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m streamlit run app.py
```

Les vues de synthese et d'experiences lisent les artefacts deja publies dans
`reports/`. La vue RAG execute uniquement le moteur local TF-IDF + FAISS.

## PyTorch local

Ces commandes utilisent PyTorch mais ne telechargent pas de dataset externe.

```powershell
python phase1_fondamentaux/02_reseau_pytorch.py
python phase1_fondamentaux/exercices/03_deux_couches_cachees_pytorch.py
python phase2_nlp_classique/src/03_lstm_classification.py
```

## Telechargements Hugging Face

Ces commandes peuvent telecharger un dataset ou un modele lors du premier
lancement. Elles ne sont pas executees dans la CI.

```powershell
python phase2_nlp_classique/exercices/01_bow_allocine_dataset.py --max-train 1000 --max-test 200
python phase3_transformers/src/02_fine_tuning_camembert.py --epochs 20 --metrics-output reports/camembert_metrics.json --history-output reports/camembert_training_history.json --save-confusion-matrix reports/figures/camembert_confusion_matrix.png --save-training-curve reports/figures/camembert_training_curve.png
python phase3_transformers/exercices/02_comparer_bow_camembert_allocine.py --max-train 200 --max-validation 100 --max-test 200 --epochs 3 --metrics-output reports/allocine_model_comparison.json --save-figure reports/figures/allocine_model_comparison.png
python phase4_rag/exercices/02_embeddings_semantiques.py
```

## Generation avec Anthropic

Cette commande exige une cle `ANTHROPIC_API_KEY` valide et un compte credite.
Ne versionne jamais la cle dans Git.

```powershell
$env:ANTHROPIC_API_KEY="ta-cle-locale"
python phase4_rag/src/02_rag_pipeline.py
Remove-Item Env:ANTHROPIC_API_KEY
```

Equivalent Bash ou zsh :

```bash
export ANTHROPIC_API_KEY="ta-cle-locale"
python phase4_rag/src/02_rag_pipeline.py
unset ANTHROPIC_API_KEY
```

## Generation des figures du README

```bash
python phase1_fondamentaux/01_reseau_from_scratch_numpy.py --save-figure reports/figures/xor_loss_curve.png
python phase4_rag/evaluate_retrieval.py --no-write --save-figure reports/figures/rag_retrieval_metrics.png
```

La version RAG locale reste la demonstration recommandee lorsqu'aucune cle
creditee n'est disponible.
