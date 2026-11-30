# Synthèse - Parcours Deep Learning NLP

Ce rapport résume le parcours réalisé dans le projet
`deep-learning-nlp-journey`.

## Vue d'ensemble

Le projet suit une progression en quatre phases :

1. fondamentaux du deep learning ;
2. NLP classique ;
3. Transformers et fine-tuning ;
4. RAG.

L'objectif n'était pas seulement de lancer des scripts, mais de comprendre
ce que chaque brique apporte et quelles sont ses limites.

## Phase 1 - Fondamentaux

La première phase montre comment un réseau apprend à partir de données très
simples comme AND, OR et XOR.

Points compris :

- un réseau produit une prédiction avec un forward pass ;
- la loss mesure l'erreur ;
- la backpropagation calcule les gradients ;
- la descente de gradient met les poids à jour ;
- PyTorch automatise les gradients avec `loss.backward()`.

Expériences importantes :

- AND et OR sont faciles à apprendre ;
- XOR nécessite une représentation non linéaire ;
- trop peu de neurones limite la capacité du modèle ;
- un learning rate trop petit apprend lentement ;
- un learning rate trop grand peut casser l'apprentissage.
- sur cinq seeds, le réseau XOR converge cinq fois à 100% d'accuracy, avec
  une loss finale moyenne de 0.001980 et un écart-type de 0.000400.

## Phase 2 - NLP classique

La deuxième phase passe du monde des nombres simples au texte.

Points compris :

- un modèle ne lit pas directement les mots : il a besoin de vecteurs ;
- Bag of Words est une représentation qui transforme une phrase en comptage de mots ;
- la régression logistique donne une baseline rapide et interprétable ;
- les embeddings apprennent une représentation dense des mots ;
- un LSTM lit les mots dans l'ordre ;
- les bigrams aident à capturer des expressions comme `pas bon`.

Expérience avec Allociné :

- avec 100 exemples d'entraînement, le pipeline BoW + régression logistique atteint environ 74%;
- avec 5000 exemples d'entraînement, elle atteint environ 89%;
- les mots associés au positif et au négatif deviennent plus cohérents
  quand le dataset grandit.

## Phase 3 - Transformers

La troisième phase introduit le mécanisme central des Transformers :
l'attention.

Points compris :

- chaque token produit Query, Key et Value ;
- l'attention calcule quels tokens sont importants pour chaque token ;
- le multi-head attention utilise plusieurs têtes en parallèle ;
- chaque tête peut apprendre un type de relation différent ;
- CamemBERT est un modèle déjà pré-entraîné sur du français ;
- le fine-tuning adapte ce modèle à une tâche précise.

Expérience importante :

- CamemBERT fine-tune sur le mini corpus pédagogique atteint 100% sur les
  20 phrases du jeu de test équilibré, avec une matrice
  `[[10, 0], [0, 10]]` et un F1 macro de 1.000 ;
- l'accuracy de validation passe de 0.50 à 0.90 à l'epoch 9 et reste stable,
  tandis que les losses d'entraînement et de validation diminuent ensemble ;
- le test final, distinct de la validation suivie par epoch, conserve une
  accuracy et un F1 macro de 1.000 sur 20 phrases ;
- ce résultat porte encore sur un petit jeu pédagogique et ne mesure pas une
  performance de généralisation ;
- sur Allociné avec 200 avis d'entraînement et 3 epochs, CamemBERT atteint
  90.5% d'accuracy et 0.904 de F1 macro sur 200 avis de test, contre 77.5% et
  0.772 pour le pipeline BoW + régression logistique ;
- un modèle plus puissant demande souvent plus de données, plus de temps et
  un réglage plus fin.

## Phase 4 - RAG

La quatrième phase construit un système de recherche augmente par génération.

Pipeline compris :

1. transformer les documents en vecteurs ;
2. indexer les vecteurs avec FAISS ;
3. transformer la question en vecteur ;
4. retrouver les documents les plus proches ;
5. construire un prompt avec ces documents ;
6. générer ou simuler une réponse basée sur le contexte.

Points compris :

- retrieval et génération sont deux briques différentes ;
- un bon RAG doit refuser de répondre si le corpus ne contient pas la réponse ;
- TF-IDF est simple et rapide mais dépend beaucoup des mots exacts ;
- les embeddings sémantiques capturent mieux le sens ;
- le mini chatbot local permet de tester un RAG sans clé API.
- l'évaluation annotée retrouve les 24 sources attendues au premier rang, avec
  Recall@3 = 1.000 et MRR = 1.000 ;
- au seuil 0.16, les 24 questions connues sont acceptées et les 10 questions
  hors corpus sont refusées, soit une balanced accuracy de 1.000.

## Compétences acquises

- Implémenter un réseau de neurones simple en NumPy.
- Comprendre le lien entre NumPy manuel et PyTorch.
- Construire une baseline NLP interprétable.
- Manipuler embeddings, LSTM et Transformers.
- Fine-tuner un modèle Hugging Face.
- Construire un index FAISS.
- Comparer le retrieval sur vecteurs TF-IDF et sur embeddings sémantiques.
- Construire un mini système RAG local.

## Limites connues

- Les petits corpus pédagogiques ne suffisent pas pour évaluer sérieusement
  les modèles complexes.
- Les résultats dépendent du nombre d'epochs, du learning rate et du volume
  de données.
- Le RAG local sans LLM ne reformule pas aussi bien qu'un vrai modèle de
  génération.
- Les scripts Hugging Face peuvent télécharger des modèles ou datasets lors
  de la première exécution.

## Prochaine évolution possible

Continuer à faire évoluer cette démo portfolio :

- brancher un vrai corpus personnel ;
- ajouter des questions multi-sources et recalibrer le seuil sur plus de données ;
- répéter l'évaluation Allociné sur plusieurs tailles et plusieurs seeds ;
- enrichir l'interface Streamlit avec une analyse d'erreurs interactive ;
- confirmer la stabilité sur des problèmes et datasets plus réalistes.
