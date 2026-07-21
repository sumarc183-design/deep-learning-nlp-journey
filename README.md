# Projet Deep Learning — NLP / Transformers

Projet fil rouge pour apprendre le deep learning en partant des bases
jusqu'aux briques les plus demandées sur le marché (Transformers, fine-tuning, RAG).

## Roadmap

### ✅ Phase 1 — Fondamentaux (en cours)
- [x] Réseau de neurones from scratch en NumPy (`phase1_fondamentaux/01_reseau_from_scratch_numpy.py`)
- [x] Le même réseau en PyTorch (`phase1_fondamentaux/02_reseau_pytorch.py`)
- [ ] Exercice : adapter le réseau NumPy à un autre problème (ex: AND, OR)
- [ ] Exercice : ajouter une couche cachée supplémentaire

### ⬜ Phase 2 — NLP classique
- [ ] Embeddings (Word2Vec / GloVe) — comprendre comment le texte devient des vecteurs
- [ ] RNN / LSTM pour classification de texte sur un petit dataset
- [ ] Comparer avec un modèle "bag of words" + régression logistique (baseline simple)

### ⬜ Phase 3 — Transformers & fine-tuning
- [ ] Comprendre le mécanisme d'attention (schéma + petit calcul à la main)
- [ ] Fine-tuner un modèle Hugging Face (DistilBERT ou CamemBERT) sur une tâche de classification
- [ ] Évaluer et comparer avec la baseline de la Phase 2

### ⬜ Phase 4 — RAG (Retrieval-Augmented Generation)
- [ ] Indexer un corpus avec FAISS ou Chroma
- [ ] Construire un pipeline recherche + génération
- [ ] Interface simple pour interroger le corpus

## Stack
- Python 3, PyTorch, Hugging Face (transformers, datasets), FAISS/Chroma

## Comment utiliser ce repo
Chaque phase est un dossier avec des scripts numérotés dans l'ordre à exécuter.
Lis les commentaires dans le code — c'est le principal support pédagogique.
