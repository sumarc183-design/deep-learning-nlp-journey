# Phase 3 - Transformers

Objectif : comprendre l'attention, puis utiliser un modele pre-entraine
avec Hugging Face.

## Ce que tu apprends

- calculer l'attention avec Q, K et V ;
- comprendre le multi-head attention ;
- utiliser le tokenizer SentencePiece associe au checkpoint CamemBERT ;
- fine-tuner un Transformer ;
- comparer un Transformer avec une baseline classique.

## Organisation

- `src/` : attention from scratch et fine-tuning CamemBERT.
- `exercices/` : multi-head attention et comparaison entre pipeline BoW + regression logistique et classifieur CamemBERT.
- `models/` : checkpoints locaux ignores par Git.

## Commandes utiles

```bash
python phase3_transformers/src/01_attention_from_scratch.py
python phase3_transformers/exercices/01_multi_head_attention_numpy.py
python phase3_transformers/src/02_fine_tuning_camembert.py
python phase3_transformers/src/02_fine_tuning_camembert.py --epochs 20 --metrics-output reports/camembert_metrics.json --save-confusion-matrix reports/figures/camembert_confusion_matrix.png
python phase3_transformers/exercices/02_comparer_bow_camembert_allocine.py --max-train 200 --max-validation 100 --max-test 200 --epochs 3 --metrics-output reports/allocine_model_comparison.json --save-figure reports/figures/allocine_model_comparison.png
```

## A retenir

- L'attention permet a chaque mot de regarder tous les autres mots.
- Plusieurs tetes donnent plusieurs points de vue sur la meme phrase.
- Le fine-tuning adapte un modele deja pre-entraine a une tache precise.
- Un Transformer n'est pas toujours meilleur avec peu de donnees et peu d'epochs.

## Resultat CamemBERT

Sur le corpus pedagogique, les jeux sont separes en 20 phrases d'entrainement,
10 de validation et 20 de test final. L'accuracy de validation vaut `0.900` et
la matrice finale vaut `[[10, 0], [0, 10]]`.

Sur le dataset reel Allocine (200 train, 100 validation, 200 test), CamemBERT
atteint `0.905` d'accuracy et `0.904` de F1 macro, contre `0.775` et `0.772`
pour le pipeline BoW + regression logistique. L'evaluation reelle est plus informative que le score parfait
du mini-corpus, meme si cet echantillon reste modeste.
