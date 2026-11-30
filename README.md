# Projet Deep Learning - NLP / Transformers / RAG

[![Tests](https://github.com/sumarc183-design/deep-learning-nlp-journey/actions/workflows/tests.yml/badge.svg)](https://github.com/sumarc183-design/deep-learning-nlp-journey/actions/workflows/tests.yml)

Projet fil rouge pour apprendre le deep learning appliqué au NLP, depuis
les bases mathématiques jusqu'aux briques modernes : embeddings,
Transformers, fine-tuning et RAG.

**Commencer ici** : [Project Card](docs/project_card.md) ·
[Synthèse finale](docs/synthese_finale.md) ·
[Glossaire technique](docs/glossaire_technique.md) ·
[Catalogue des commandes](docs/commands.md) ·
[Limites](docs/limitations.md) · [Décisions techniques](docs/decisions.md) ·
[Feuille de route](docs/roadmap.md)

## Démonstration rapide

Ces commandes fonctionnent dans PowerShell, Bash et zsh depuis la racine du
dépôt :

```bash
pytest -q
streamlit run app.py
python phase4_rag/exercices/03_mini_chatbot_rag_local.py --question "Que combine le Retrieval-Augmented Generation pour produire une reponse ?"
python phase4_rag/evaluate_retrieval.py --no-write
```

Ces commandes vérifient le projet, ouvrent son interface locale, interrogent le
mini RAG sans clé API et reproduisent ses métriques annotées.

## Roadmap

### Phase 1 - Fondamentaux

- [x] Réseau de neurones from scratch en NumPy (`phase1_fondamentaux/01_reseau_from_scratch_numpy.py`)
- [x] Le même réseau en PyTorch (`phase1_fondamentaux/02_reseau_pytorch.py`)
- [x] Exercice : adapter le réseau à AND / OR / XOR
- [x] Exercice : ajouter une couche cachée supplémentaire
- [x] Exercice : refaire la version deux couches cachées avec PyTorch
- [x] Expérience : comparer capacité du modèle et learning rate
- [x] Expérience : mesurer la stabilité sur cinq seeds

### Phase 2 - NLP classique

- [x] Pipeline de référence : représentation Bag of Words + classifieur par régression logistique (`phase2_nlp_classique/src/01_bag_of_words_baseline.py`)
- [x] Embeddings appris depuis zéro (`phase2_nlp_classique/src/02_embeddings_explained.py`)
- [x] LSTM pour classification de texte (`phase2_nlp_classique/src/03_lstm_classification.py`)
- [x] Exercice : remplacer le petit corpus par Allociné
- [x] Exercice : comparer unigrams et bigrams

### Phase 3 - Transformers et fine-tuning

- [x] Mécanisme d'attention code à la main (`phase3_transformers/src/01_attention_from_scratch.py`)
- [x] Exercice : implémenter le multi-head attention
- [x] Fine-tuning de CamemBERT (`phase3_transformers/src/02_fine_tuning_camembert.py`)
- [x] Exercice : comparer le pipeline BoW + régression logistique au classifieur CamemBERT fine-tune sur Allociné

### Phase 4 - RAG

- [x] Indexation et recherche vectorielle avec FAISS (`phase4_rag/src/01_indexation_faiss.py`)
- [x] Pipeline RAG complet avec prompt et appel LLM optionnel (`phase4_rag/src/02_rag_pipeline.py`)
- [x] Exercice : RAG sans clé API
- [x] Exercice : comparer vecteurs lexicaux TF-IDF et embeddings sémantiques
- [x] Bonus : mini chatbot RAG local
- [x] Interface Streamlit offline : synthèse, expériences, RAG et glossaire
- [x] Bonus : corpus enrichi avec des notes du projet
- [x] Évaluation annotée avec Precision@K, Recall@K et MRR

## Structure

```text
phase1_fondamentaux/
  src pedagogique NumPy / PyTorch
  exercices/

phase2_nlp_classique/
  src/
  exercices/

phase3_transformers/
  src/
  exercices/
  models/

phase4_rag/
  src/
  exercices/
  corpus/

app.py
  interface Streamlit offline

reports/
  figures/
  synthese_deep_learning_nlp.md

docs/
  synthese_finale.md
  glossaire_technique.md

requirements.txt
  environnement complet avec versions epinglees

requirements-ci.txt
  environnement offline minimal de GitHub Actions

tests/
  tests unitaires, RAG et smoke tests de commandes
```

## Installation

Version de référence : Python `3.11` à `3.13`.

Sous PowerShell :

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Sous Bash ou zsh :

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
```

Certains exercices utilisent Hugging Face et peuvent télécharger des
datasets ou modèles lors de la première exécution. Les versions directes sont
épinglées dans `requirements.txt`; la CI utilise l'ensemble plus léger de
`requirements-ci.txt`.

## Interface web offline

Sous PowerShell :

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Sous Bash ou zsh :

```bash
./.venv/bin/python -m streamlit run app.py
```

L'interface lit les métriques et figures versionnées, et son onglet RAG utilise
le corpus TF-IDF + FAISS local. Elle ne télécharge aucun modèle et ne demande
aucune clé API.

## Tests offline

La suite légère vérifie les briques déterministes sans télécharger de dataset
ou de modèle : attention NumPy, cohérence du dataset NLP et RAG local TF-IDF +
FAISS.

```powershell
pytest -q
```

Pour tester uniquement le RAG sans clé API :

```bash
pytest -q tests/test_rag_offline.py -vv
python phase4_rag/exercices/01_rag_sans_cle_api.py
```

Pour vérifier que les cinq principaux scripts offline s'exécutent entièrement :

```bash
pytest -q tests/test_commands.py -vv
```

Ces smoke tests lancent chaque script dans un nouveau processus et contrôlent
son code de sortie ainsi qu'un résultat caractéristique. Les entraînements
PyTorch et Hugging Face restent manuels afin de conserver une CI rapide.

## Parcours conseillé

Lance les scripts dans l'ordre de la roadmap. Chaque phase possède ses
propres exercices et son README.

Pour le rapport de synthèse :

```powershell
Get-Content reports\synthese_deep_learning_nlp.md
```

```bash
cat reports/synthese_deep_learning_nlp.md
```

Pour le mini chatbot RAG local :

```bash
python phase4_rag/exercices/03_mini_chatbot_rag_local.py
```

Pour reproduire l'évaluation du retrieval sur les 24 questions annotées :

```bash
python phase4_rag/evaluate_retrieval.py
```

| Métrique RAG offline | Valeur |
|---|---:|
| Precision@3 moyenne | 0.333 |
| Recall@3 moyenne | 1.000 |
| MRR | 1.000 |

Chaque question possède une seule source pertinente attendue parmi trois
résultats, ce qui explique la Precision@3 de 0.333. Toutes les sources sont
retrouvées dans le top 3 et les 24 questions placent la bonne source au
premier rang. Les résultats détaillés sont publiés dans
`reports/rag_retrieval_metrics.json`.

## Résultats visuels

Les figures ci-dessous sont générées directement par les scripts du projet.

![Courbe de loss du réseau XOR](reports/figures/xor_loss_curve.png)

Sur cinq initialisations (`1, 7, 21, 42, 99`), le réseau XOR converge cinq
fois sur cinq à 100% d'accuracy. La loss finale moyenne est de `0.001980`,
avec un écart-type de `0.000400`.

![Stabilité du réseau XOR selon la seed](reports/figures/xor_seed_stability.png)

Après 20 epochs sur le mini corpus pédagogique, CamemBERT atteint `0.900`
d'accuracy sur 10 phrases de validation. Sur le test final distinct, il classe
correctement les 10 avis négatifs et les 10 avis positifs : accuracy, précision
macro, recall macro et F1 macro valent `1.000`, avec une matrice de confusion
`[[10, 0], [0, 10]]`. Ces petits jeux pédagogiques restent insuffisants pour
estimer une performance générale.

![Matrice de confusion CamemBERT](reports/figures/camembert_confusion_matrix.png)

L'historique par epoch montre une accuracy de validation de `0.50` jusqu'à
l'epoch 8, puis `0.90` à partir de l'epoch 9. Les losses d'entraînement et de
validation diminuent ensemble jusqu'à `0.4561` et `0.5361`, sans dégradation
visible de la validation sur cette expérience.

![Courbes d'apprentissage CamemBERT](reports/figures/camembert_training_curve.png)

Sur le dataset réel français Allociné, avec 200 avis d'entraînement, 100 de
validation et 200 de test final, le pipeline BoW + régression logistique atteint `0.775`
d'accuracy et `0.772` de F1 macro. CamemBERT atteint `0.920` sur la validation,
puis `0.905` d'accuracy et `0.904` de F1 macro sur le test final, soit un gain
de 13 points d'accuracy. Sa matrice `[[99, 12], [7, 82]]` correspond à 181 avis
bien classes sur 200.

![Comparaison du pipeline BoW avec le classifieur CamemBERT sur Allociné](reports/figures/allocine_model_comparison.png)

![Métriques de retrieval RAG offline](reports/figures/rag_retrieval_metrics.png)

Avec le seuil lexical `0.16`, les 24 questions connues sont acceptées et les
10 questions hors corpus sont refusées : balanced accuracy `1.000`, sans faux
refus ni fausse acceptation. Ce seuil reste calibré sur un petit jeu de 34
questions et devra être revalidé si le corpus évolue.

![Évaluation du refus RAG](reports/figures/rag_refusal_metrics.png)

Pour les régénérer :

```bash
python phase1_fondamentaux/01_reseau_from_scratch_numpy.py --save-figure reports/figures/xor_loss_curve.png
python phase1_fondamentaux/03_experience_seeds_numpy.py --output reports/xor_seed_results.json --save-figure reports/figures/xor_seed_stability.png
python phase3_transformers/src/02_fine_tuning_camembert.py --epochs 20 --metrics-output reports/camembert_metrics.json --history-output reports/camembert_training_history.json --save-confusion-matrix reports/figures/camembert_confusion_matrix.png --save-training-curve reports/figures/camembert_training_curve.png
python phase3_transformers/exercices/02_comparer_bow_camembert_allocine.py --max-train 200 --max-validation 100 --max-test 200 --epochs 3 --metrics-output reports/allocine_model_comparison.json --save-figure reports/figures/allocine_model_comparison.png
python phase4_rag/evaluate_retrieval.py --no-write --save-figure reports/figures/rag_retrieval_metrics.png
python phase4_rag/evaluate_refusal.py --no-write --save-figure reports/figures/rag_refusal_metrics.png
```
