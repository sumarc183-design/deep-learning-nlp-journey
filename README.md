# Projet Deep Learning — NLP / Transformers

Projet fil rouge pour apprendre le deep learning en partant des bases
jusqu'aux briques les plus demandées sur le marché (Transformers, fine-tuning, RAG).

## Roadmap

### ✅ Phase 1 — Fondamentaux
- [x] Réseau de neurones from scratch en NumPy (`phase1_fondamentaux/01_reseau_from_scratch_numpy.py`)
- [x] Le même réseau en PyTorch (`phase1_fondamentaux/02_reseau_pytorch.py`)
- [ ] Exercice : adapter le réseau NumPy à un autre problème (ex: AND, OR)
- [ ] Exercice : ajouter une couche cachée supplémentaire

### ✅ Phase 2 — NLP classique
- [x] Baseline "bag of words" + régression logistique (`phase2_nlp_classique/src/01_bag_of_words_baseline.py`)
- [x] Embeddings — comprendre comment le texte devient des vecteurs de sens (`phase2_nlp_classique/src/02_embeddings_explained.py`)
- [x] LSTM pour classification de texte (`phase2_nlp_classique/src/03_lstm_classification.py`)

### ✅ Phase 3 — Transformers & fine-tuning
- [x] Comprendre le mécanisme d'attention (`phase3_transformers/src/01_attention_from_scratch.py`)
- [x] Fine-tuner CamemBERT sur une tâche de classification (`phase3_transformers/src/02_fine_tuning_camembert.py`)
- [ ] Évaluer et comparer avec la baseline de la Phase 2

### ✅ Phase 4 — RAG (Retrieval-Augmented Generation)
- [x] Indexer un corpus avec FAISS (`phase4_rag/src/01_indexation_faiss.py`)
- [x] Construire un pipeline recherche + génération (`phase4_rag/src/02_rag_pipeline.py`)
- [ ] Interface simple pour interroger le corpus (ex: Streamlit/Gradio)

## Stack
- Python 3, PyTorch, Hugging Face (transformers, datasets), FAISS/Chroma

## Comment utiliser ce repo
Chaque phase est un dossier avec des scripts numérotés dans l'ordre à exécuter.
Lis les commentaires dans le code — c'est le principal support pédagogique.
