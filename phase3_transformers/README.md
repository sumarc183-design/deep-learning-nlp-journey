# Phase 3 - Transformers

Objectif : comprendre l'attention, puis utiliser un modele pre-entraine
avec Hugging Face.

## Ce que tu apprends

- calculer l'attention avec Q, K et V ;
- comprendre le multi-head attention ;
- tokenizer avec CamemBERT ;
- fine-tuner un Transformer ;
- comparer un Transformer avec une baseline classique.

## Organisation

- `src/` : attention from scratch et fine-tuning CamemBERT.
- `exercices/` : multi-head attention et comparaison BoW/CamemBERT.
- `models/` : checkpoints locaux ignores par Git.

## Commandes utiles

```bash
python phase3_transformers/src/01_attention_from_scratch.py
python phase3_transformers/exercices/01_multi_head_attention_numpy.py
python phase3_transformers/src/02_fine_tuning_camembert.py
python phase3_transformers/exercices/02_comparer_bow_camembert_allocine.py --max-train 100 --max-test 50 --epochs 1
```

## A retenir

- L'attention permet a chaque mot de regarder tous les autres mots.
- Plusieurs tetes donnent plusieurs points de vue sur la meme phrase.
- Le fine-tuning adapte un modele deja pre-entraine a une tache precise.
- Un Transformer n'est pas toujours meilleur avec peu de donnees et peu d'epochs.
