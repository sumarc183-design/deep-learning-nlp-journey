# Commandes du projet

Toutes les commandes ci-dessous sont prevues pour PowerShell, depuis la racine
du depot.

```powershell
cd C:\Users\M26MO01\Downloads\py\deep-learning-nlp-journey
```

## Verification rapide et offline

Ces commandes ne telechargent aucun modele et ne demandent aucune cle API.

| Objectif | Commande |
|---|---|
| Toute la suite de tests | `pytest -q` |
| Smoke tests des commandes | `pytest -q tests\test_commands.py -vv` |
| Reseau XOR NumPy | `python phase1_fondamentaux\01_reseau_from_scratch_numpy.py` |
| Baseline Bag of Words | `python phase2_nlp_classique\src\01_bag_of_words_baseline.py` |
| Attention NumPy | `python phase3_transformers\src\01_attention_from_scratch.py` |
| RAG extractif | `python phase4_rag\exercices\01_rag_sans_cle_api.py` |
| Evaluation RAG | `python phase4_rag\evaluate_retrieval.py --no-write` |
| Chatbot, question unique | `python phase4_rag\exercices\03_mini_chatbot_rag_local.py --question "Qu'est-ce que le RAG ?"` |

## PyTorch local

Ces commandes utilisent PyTorch mais ne telechargent pas de dataset externe.

```powershell
python phase1_fondamentaux\02_reseau_pytorch.py
python phase1_fondamentaux\exercices\03_deux_couches_cachees_pytorch.py
python phase2_nlp_classique\src\03_lstm_classification.py
```

## Telechargements Hugging Face

Ces commandes peuvent telecharger un dataset ou un modele lors du premier
lancement. Elles ne sont pas executees dans la CI.

```powershell
python phase2_nlp_classique\exercices\01_bow_allocine_dataset.py --max-train 1000 --max-test 200
python phase3_transformers\exercices\02_comparer_bow_camembert_allocine.py --max-train 100 --max-test 50 --epochs 1
python phase4_rag\exercices\02_embeddings_semantiques.py
```

## Generation avec Anthropic

Cette commande exige une cle `ANTHROPIC_API_KEY` valide et un compte credite.
Ne versionne jamais la cle dans Git.

```powershell
$env:ANTHROPIC_API_KEY="ta-cle-locale"
python phase4_rag\src\02_rag_pipeline.py
Remove-Item Env:ANTHROPIC_API_KEY
```

La version RAG locale reste la demonstration recommandee lorsqu'aucune cle
creditee n'est disponible.
