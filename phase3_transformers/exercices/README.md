# Exercices Phase 3

Objectif : manipuler les briques des Transformers avant d'utiliser un
modèle pré-entraîné comme CamemBERT.

## Exercice 1 - Multi-head attention en NumPy

Fichier :

```bash
python phase3_transformers/exercices/01_multi_head_attention_numpy.py
```

Ce que tu vas faire :

1. Reprendre l'attention simple de `src/01_attention_from_scratch.py`.
2. Calculer plusieurs têtes d'attention en parallèle.
3. Concaténer les sorties de toutes les têtes.
4. Observer que chaque tête produit des poids d'attention différents.

Question à comprendre :

- Pourquoi une seule tête d'attention peut être limitée ?
- Pourquoi plusieurs têtes permettent de regarder la phrase de plusieurs
  manières différentes ?

## Exercice 2 - Comparer deux pipelines de classification sur Allociné

Fichier :

```bash
python phase3_transformers/exercices/02_comparer_bow_camembert_allocine.py
```

Commande conseillée pour commencer :

```bash
python phase3_transformers/exercices/02_comparer_bow_camembert_allocine.py --max-train 200 --max-validation 100 --max-test 200 --epochs 3 --metrics-output reports/allocine_model_comparison.json --save-figure reports/figures/allocine_model_comparison.png
```

Ce que tu vas faire :

1. Entraîner le pipeline de référence BoW + régression logistique comme en Phase 2.
2. Suivre CamemBERT sur une validation séparée.
3. Évaluer les deux pipelines sur le même test final.
4. Comparer accuracy, précision, recall, F1 et matrice de confusion.

Question à comprendre :

- Est-ce que le classifieur CamemBERT bat toujours le pipeline linéaire de référence ?
- Que se passe-t-il quand on augmente le nombre d'exemples ou d'epochs ?
- Pourquoi un modèle plus puissant peut aussi être plus lent et plus coûteux ?
