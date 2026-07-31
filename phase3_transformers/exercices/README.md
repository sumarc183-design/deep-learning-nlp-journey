# Exercices Phase 3

Objectif : manipuler les briques des Transformers avant d'utiliser un
modele pre-entraine comme CamemBERT.

## Exercice 1 - Multi-head attention en NumPy

Fichier :

```bash
python phase3_transformers/exercices/01_multi_head_attention_numpy.py
```

Ce que tu vas faire :

1. Reprendre l'attention simple de `src/01_attention_from_scratch.py`.
2. Calculer plusieurs tetes d'attention en parallele.
3. Concatener les sorties de toutes les tetes.
4. Observer que chaque tete produit des poids d'attention differents.

Question a comprendre :

- Pourquoi une seule tete d'attention peut etre limitee ?
- Pourquoi plusieurs tetes permettent de regarder la phrase de plusieurs
  manieres differentes ?

## Exercice 2 - Comparer deux pipelines de classification sur Allocine

Fichier :

```bash
python phase3_transformers/exercices/02_comparer_bow_camembert_allocine.py
```

Commande conseillee pour commencer :

```bash
python phase3_transformers/exercices/02_comparer_bow_camembert_allocine.py --max-train 200 --max-validation 100 --max-test 200 --epochs 3 --metrics-output reports/allocine_model_comparison.json --save-figure reports/figures/allocine_model_comparison.png
```

Ce que tu vas faire :

1. Entrainer le pipeline de reference BoW + regression logistique comme en Phase 2.
2. Suivre CamemBERT sur une validation separee.
3. Evaluer les deux pipelines sur le meme test final.
4. Comparer accuracy, precision, recall, F1 et matrice de confusion.

Question a comprendre :

- Est-ce que le classifieur CamemBERT bat toujours le pipeline lineaire de reference ?
- Que se passe-t-il quand on augmente le nombre d'exemples ou d'epochs ?
- Pourquoi un modele plus puissant peut aussi etre plus lent et plus couteux ?
