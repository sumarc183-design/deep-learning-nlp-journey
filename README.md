# Projet Deep Learning — NLP / Transformers

Projet fil rouge pour apprendre le deep learning en partant des bases
jusqu'aux briques les plus demandées sur le marché (Transformers, fine-tuning, RAG).

## Roadmap

### ✅ Phase 1 — Fondamentaux (terminé)
- [x] Réseau de neurones from scratch en NumPy (`phase1_fondamentaux/01_reseau_from_scratch_numpy.py`)
- [x] Le même réseau en PyTorch (`phase1_fondamentaux/02_reseau_pytorch.py`)
- [ ] Exercice : adapter le réseau NumPy à un autre problème (ex: AND, OR)
- [ ] Exercice : ajouter une couche cachée supplémentaire

### ✅ Phase 2 — NLP classique (terminé)
- [x] Baseline bag-of-words + régression logistique (`phase2_nlp_classique/src/01_bag_of_words_baseline.py`)
- [x] Embeddings — comprendre comment le texte devient des vecteurs (`phase2_nlp_classique/src/02_embeddings_explained.py`)
- [x] RNN / LSTM pour classification de texte (`phase2_nlp_classique/src/03_lstm_classification.py`)
- [ ] Exercice : remplacer le petit corpus par un vrai dataset (Amazon reviews FR, Allociné...)

### ✅ Phase 3 — Transformers & fine-tuning (terminé)
- [x] Mécanisme d'attention codé à la main (`phase3_transformers/src/01_attention_from_scratch.py`)
- [x] Fine-tuning de CamemBERT (`phase3_transformers/src/02_fine_tuning_camembert.py`) — ⚠️ à tester chez toi, voir le README de la phase
- [ ] Exercice : implémenter le multi-head attention
- [ ] Exercice : comparer les résultats avec la baseline de la Phase 2 sur un vrai dataset

### ✅ Phase 4 — RAG (terminé)
- [x] Indexation et recherche vectorielle avec FAISS (`phase4_rag/src/01_indexation_faiss.py`)
- [x] Pipeline complet recherche + génération (`phase4_rag/src/02_rag_pipeline.py`) — ⚠️ appel LLM à tester chez toi, voir le README de la phase
- [ ] Exercice : remplacer TF-IDF par de vrais embeddings sémantiques
- [ ] Exercice : agrandir le corpus avec de vrais documents

## Stack
- Python 3, PyTorch, Hugging Face (transformers, datasets), FAISS/Chroma

## Comment utiliser ce repo
Chaque phase est un dossier avec des scripts numérotés dans l'ordre à exécuter.
Lis les commentaires dans le code — c'est le principal support pédagogique.
