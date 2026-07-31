# Projet Deep Learning - NLP / Transformers / RAG

[![Tests](https://github.com/sumarc183-design/deep-learning-nlp-journey/actions/workflows/tests.yml/badge.svg)](https://github.com/sumarc183-design/deep-learning-nlp-journey/actions/workflows/tests.yml)

Projet fil rouge pour apprendre le deep learning applique au NLP, depuis
les bases mathematiques jusqu'aux briques modernes : embeddings,
Transformers, fine-tuning et RAG.

**Commencer ici** : [Project Card](docs/project_card.md) ·
[Synthese finale](docs/synthese_finale.md) ·
[Glossaire technique](docs/glossaire_technique.md) ·
[Catalogue des commandes](docs/commands.md) ·
[Limites](docs/limitations.md) · [Decisions techniques](docs/decisions.md)

## Demonstration rapide

Ces commandes fonctionnent dans PowerShell, Bash et zsh depuis la racine du
depot :

```bash
pytest -q
streamlit run app.py
python phase4_rag/exercices/03_mini_chatbot_rag_local.py --question "Que combine le Retrieval-Augmented Generation pour produire une reponse ?"
python phase4_rag/evaluate_retrieval.py --no-write
```

Ces commandes verifient le projet, ouvrent son interface locale, interrogent le
mini RAG sans cle API et reproduisent ses metriques annotees.

## Roadmap

### Phase 1 - Fondamentaux

- [x] Reseau de neurones from scratch en NumPy (`phase1_fondamentaux/01_reseau_from_scratch_numpy.py`)
- [x] Le meme reseau en PyTorch (`phase1_fondamentaux/02_reseau_pytorch.py`)
- [x] Exercice : adapter le reseau a AND / OR / XOR
- [x] Exercice : ajouter une couche cachee supplementaire
- [x] Exercice : refaire la version deux couches cachees avec PyTorch
- [x] Experience : comparer capacite du modele et learning rate
- [x] Experience : mesurer la stabilite sur cinq seeds

### Phase 2 - NLP classique

- [x] Pipeline de reference : representation Bag of Words + classifieur par regression logistique (`phase2_nlp_classique/src/01_bag_of_words_baseline.py`)
- [x] Embeddings appris depuis zero (`phase2_nlp_classique/src/02_embeddings_explained.py`)
- [x] LSTM pour classification de texte (`phase2_nlp_classique/src/03_lstm_classification.py`)
- [x] Exercice : remplacer le petit corpus par Allocine
- [x] Exercice : comparer unigrams et bigrams

### Phase 3 - Transformers et fine-tuning

- [x] Mecanisme d'attention code a la main (`phase3_transformers/src/01_attention_from_scratch.py`)
- [x] Exercice : implementer le multi-head attention
- [x] Fine-tuning de CamemBERT (`phase3_transformers/src/02_fine_tuning_camembert.py`)
- [x] Exercice : comparer le pipeline BoW + regression logistique au classifieur CamemBERT fine-tune sur Allocine

### Phase 4 - RAG

- [x] Indexation et recherche vectorielle avec FAISS (`phase4_rag/src/01_indexation_faiss.py`)
- [x] Pipeline RAG complet avec prompt et appel LLM optionnel (`phase4_rag/src/02_rag_pipeline.py`)
- [x] Exercice : RAG sans cle API
- [x] Exercice : comparer vecteurs lexicaux TF-IDF et embeddings semantiques
- [x] Bonus : mini chatbot RAG local
- [x] Interface Streamlit offline : synthese, experiences, RAG et glossaire
- [x] Bonus : corpus enrichi avec des notes du projet
- [x] Evaluation annotee avec Precision@K, Recall@K et MRR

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

Version de reference : Python `3.11` a `3.13`.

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

Certains exercices utilisent Hugging Face et peuvent telecharger des
datasets ou modeles lors de la premiere execution. Les versions directes sont
epinglees dans `requirements.txt`; la CI utilise l'ensemble plus leger de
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

L'interface lit les metriques et figures versionnees, et son onglet RAG utilise
le corpus TF-IDF + FAISS local. Elle ne telecharge aucun modele et ne demande
aucune cle API.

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

## Parcours conseille

Lance les scripts dans l'ordre de la roadmap. Chaque phase possede ses
propres exercices et son README.

Pour le rapport de synthese :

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

Pour reproduire l'evaluation du retrieval sur les 24 questions annotees :

```bash
python phase4_rag/evaluate_retrieval.py
```

| Metrique RAG offline | Valeur |
|---|---:|
| Precision@3 moyenne | 0.333 |
| Recall@3 moyenne | 1.000 |
| MRR | 1.000 |

Chaque question possede une seule source pertinente attendue parmi trois
resultats, ce qui explique la Precision@3 de 0.333. Toutes les sources sont
retrouvees dans le top 3 et les 24 questions placent la bonne source au
premier rang. Les resultats detailles sont publies dans
`reports/rag_retrieval_metrics.json`.

## Resultats visuels

Les figures ci-dessous sont generees directement par les scripts du projet.

![Courbe de loss du reseau XOR](reports/figures/xor_loss_curve.png)

Sur cinq initialisations (`1, 7, 21, 42, 99`), le reseau XOR converge cinq
fois sur cinq a 100% d'accuracy. La loss finale moyenne est de `0.001980`,
avec un ecart-type de `0.000400`.

![Stabilite du reseau XOR selon la seed](reports/figures/xor_seed_stability.png)

Apres 20 epochs sur le mini corpus pedagogique, CamemBERT atteint `0.900`
d'accuracy sur 10 phrases de validation. Sur le test final distinct, il classe
correctement les 10 avis negatifs et les 10 avis positifs : accuracy, precision
macro, recall macro et F1 macro valent `1.000`, avec une matrice de confusion
`[[10, 0], [0, 10]]`. Ces petits jeux pedagogiques restent insuffisants pour
estimer une performance generale.

![Matrice de confusion CamemBERT](reports/figures/camembert_confusion_matrix.png)

L'historique par epoch montre une accuracy de validation de `0.50` jusqu'a
l'epoch 8, puis `0.90` a partir de l'epoch 9. Les losses d'entrainement et de
validation diminuent ensemble jusqu'a `0.4561` et `0.5361`, sans degradation
visible de la validation sur cette experience.

![Courbes d'apprentissage CamemBERT](reports/figures/camembert_training_curve.png)

Sur le dataset reel francais Allocine, avec 200 avis d'entrainement, 100 de
validation et 200 de test final, le pipeline BoW + regression logistique atteint `0.775`
d'accuracy et `0.772` de F1 macro. CamemBERT atteint `0.920` sur la validation,
puis `0.905` d'accuracy et `0.904` de F1 macro sur le test final, soit un gain
de 13 points d'accuracy. Sa matrice `[[99, 12], [7, 82]]` correspond a 181 avis
bien classes sur 200.

![Comparaison du pipeline BoW avec le classifieur CamemBERT sur Allocine](reports/figures/allocine_model_comparison.png)

![Metriques de retrieval RAG offline](reports/figures/rag_retrieval_metrics.png)

Avec le seuil lexical `0.16`, les 24 questions connues sont acceptees et les
10 questions hors corpus sont refusees : balanced accuracy `1.000`, sans faux
refus ni fausse acceptation. Ce seuil reste calibre sur un petit jeu de 34
questions et devra etre revalide si le corpus evolue.

![Evaluation du refus RAG](reports/figures/rag_refusal_metrics.png)

Pour les regenerer :

```bash
python phase1_fondamentaux/01_reseau_from_scratch_numpy.py --save-figure reports/figures/xor_loss_curve.png
python phase1_fondamentaux/03_experience_seeds_numpy.py --output reports/xor_seed_results.json --save-figure reports/figures/xor_seed_stability.png
python phase3_transformers/src/02_fine_tuning_camembert.py --epochs 20 --metrics-output reports/camembert_metrics.json --history-output reports/camembert_training_history.json --save-confusion-matrix reports/figures/camembert_confusion_matrix.png --save-training-curve reports/figures/camembert_training_curve.png
python phase3_transformers/exercices/02_comparer_bow_camembert_allocine.py --max-train 200 --max-validation 100 --max-test 200 --epochs 3 --metrics-output reports/allocine_model_comparison.json --save-figure reports/figures/allocine_model_comparison.png
python phase4_rag/evaluate_retrieval.py --no-write --save-figure reports/figures/rag_retrieval_metrics.png
python phase4_rag/evaluate_refusal.py --no-write --save-figure reports/figures/rag_refusal_metrics.png
```
