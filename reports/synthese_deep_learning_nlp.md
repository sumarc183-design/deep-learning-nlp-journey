# Synthese - Parcours Deep Learning NLP

Ce rapport resume le parcours realise dans le projet
`deep-learning-nlp-journey`.

## Vue d'ensemble

Le projet suit une progression en quatre phases :

1. fondamentaux du deep learning ;
2. NLP classique ;
3. Transformers et fine-tuning ;
4. RAG.

L'objectif n'etait pas seulement de lancer des scripts, mais de comprendre
ce que chaque brique apporte et quelles sont ses limites.

## Phase 1 - Fondamentaux

La premiere phase montre comment un reseau apprend a partir de donnees tres
simples comme AND, OR et XOR.

Points compris :

- un reseau produit une prediction avec un forward pass ;
- la loss mesure l'erreur ;
- la backpropagation calcule les gradients ;
- la descente de gradient met les poids a jour ;
- PyTorch automatise les gradients avec `loss.backward()`.

Experiences importantes :

- AND et OR sont faciles a apprendre ;
- XOR necessite une representation non lineaire ;
- trop peu de neurones limite la capacite du modele ;
- un learning rate trop petit apprend lentement ;
- un learning rate trop grand peut casser l'apprentissage.
- sur cinq seeds, le reseau XOR converge cinq fois a 100% d'accuracy, avec
  une loss finale moyenne de 0.001980 et un ecart-type de 0.000400.

## Phase 2 - NLP classique

La deuxieme phase passe du monde des nombres simples au texte.

Points compris :

- un modele ne lit pas directement les mots : il a besoin de vecteurs ;
- Bag of Words est une representation qui transforme une phrase en comptage de mots ;
- la regression logistique donne une baseline rapide et interpretable ;
- les embeddings apprennent une representation dense des mots ;
- un LSTM lit les mots dans l'ordre ;
- les bigrams aident a capturer des expressions comme `pas bon`.

Experience avec Allocine :

- avec 100 exemples d'entrainement, le pipeline BoW + regression logistique atteint environ 74%;
- avec 5000 exemples d'entrainement, elle atteint environ 89%;
- les mots associes au positif et au negatif deviennent plus coherents
  quand le dataset grandit.

## Phase 3 - Transformers

La troisieme phase introduit le mecanisme central des Transformers :
l'attention.

Points compris :

- chaque token produit Query, Key et Value ;
- l'attention calcule quels tokens sont importants pour chaque token ;
- le multi-head attention utilise plusieurs tetes en parallele ;
- chaque tete peut apprendre un type de relation different ;
- CamemBERT est un modele deja pre-entraine sur du francais ;
- le fine-tuning adapte ce modele a une tache precise.

Experience importante :

- CamemBERT fine-tune sur le mini corpus pedagogique atteint 100% sur les
  20 phrases du jeu de test equilibre, avec une matrice
  `[[10, 0], [0, 10]]` et un F1 macro de 1.000 ;
- l'accuracy de validation passe de 0.50 a 0.90 a l'epoch 9 et reste stable,
  tandis que les losses d'entrainement et de validation diminuent ensemble ;
- le test final, distinct de la validation suivie par epoch, conserve une
  accuracy et un F1 macro de 1.000 sur 20 phrases ;
- ce resultat porte encore sur un petit jeu pedagogique et ne mesure pas une
  performance de generalisation ;
- sur Allocine avec 200 avis d'entrainement et 3 epochs, CamemBERT atteint
  90.5% d'accuracy et 0.904 de F1 macro sur 200 avis de test, contre 77.5% et
  0.772 pour le pipeline BoW + regression logistique ;
- un modele plus puissant demande souvent plus de donnees, plus de temps et
  un reglage plus fin.

## Phase 4 - RAG

La quatrieme phase construit un systeme de recherche augmente par generation.

Pipeline compris :

1. transformer les documents en vecteurs ;
2. indexer les vecteurs avec FAISS ;
3. transformer la question en vecteur ;
4. retrouver les documents les plus proches ;
5. construire un prompt avec ces documents ;
6. generer ou simuler une reponse basee sur le contexte.

Points compris :

- retrieval et generation sont deux briques differentes ;
- un bon RAG doit refuser de repondre si le corpus ne contient pas la reponse ;
- TF-IDF est simple et rapide mais depend beaucoup des mots exacts ;
- les embeddings semantiques capturent mieux le sens ;
- le mini chatbot local permet de tester un RAG sans cle API.
- l'evaluation annotee retrouve les 24 sources attendues au premier rang, avec
  Recall@3 = 1.000 et MRR = 1.000 ;
- au seuil 0.16, les 24 questions connues sont acceptees et les 10 questions
  hors corpus sont refusees, soit une balanced accuracy de 1.000.

## Competences acquises

- Implementer un reseau de neurones simple en NumPy.
- Comprendre le lien entre NumPy manuel et PyTorch.
- Construire une baseline NLP interpretable.
- Manipuler embeddings, LSTM et Transformers.
- Fine-tuner un modele Hugging Face.
- Construire un index FAISS.
- Comparer le retrieval sur vecteurs TF-IDF et sur embeddings semantiques.
- Construire un mini systeme RAG local.

## Limites connues

- Les petits corpus pedagogiques ne suffisent pas pour evaluer serieusement
  les modeles complexes.
- Les resultats dependent du nombre d'epochs, du learning rate et du volume
  de donnees.
- Le RAG local sans LLM ne reformule pas aussi bien qu'un vrai modele de
  generation.
- Les scripts Hugging Face peuvent telecharger des modeles ou datasets lors
  de la premiere execution.

## Prochaine evolution possible

Continuer a faire evoluer cette demo portfolio :

- brancher un vrai corpus personnel ;
- ajouter des questions multi-sources et recalibrer le seuil sur plus de donnees ;
- repeter l'evaluation Allocine sur plusieurs tailles et plusieurs seeds ;
- enrichir l'interface Streamlit avec une analyse d'erreurs interactive ;
- confirmer la stabilite sur des problemes et datasets plus realistes.
