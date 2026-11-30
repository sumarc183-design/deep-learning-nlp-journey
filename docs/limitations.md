# Limites et robustesse du système

Ce document liste les limites connues du projet Deep Learning NLP Journey.
Comme il s'agit d'un projet pédagogique, les limites ne sont pas seulement des
défauts : elles indiquent aussi ce qu'il faut retenir techniquement.

## Principe général

- Les résultats des scripts pédagogiques ne doivent pas être présentés comme
  des performances de production.
- Les petits corpus servent à comprendre les mécanismes, pas à prouver la
  supériorité d'un modèle.
- Chaque modèle doit être comparé à une baseline simple avant d'être jugé.
- Un modèle plus complexe n'est pas automatiquement meilleur, surtout avec peu
  de données.

## Phase 1 - Fondamentaux

**Objectif** : comprendre forward pass, loss, backpropagation et descente de
gradient sur des exemples simples.

**Limites connues** :
- AND, OR et XOR sont des problèmes minuscules ;
- les résultats ne disent rien sur la performance en données réelles ;
- l'implémentation NumPy est pédagogique, pas optimisée ;
- la stabilité dépend fortement du learning rate et de l'initialisation.

**Ce qu'il faut retenir** :
- XOR montre la nécessité d'une couche cachée ;
- PyTorch automatise le calcul des gradients, mais ne remplace pas la
  compréhension du mécanisme ;
- une architecture trop simple sous-apprend, une configuration mal réglée peut
  diverger.

**À améliorer** :
- tester la stabilité sur des problèmes plus réalistes que XOR ;
- formaliser les résultats dans un petit tableau comparatif.

## Phase 2 - NLP classique

**Objectif** : passer du texte brut à des représentations numériques et
construire des baselines.

**Limites connues** :
- la représentation Bag of Words ignore largement l'ordre des mots ;
- les représentations lexicales TF-IDF ou BoW dépendent beaucoup du vocabulaire exact ;
- les embeddings appris depuis zéro demandent plus de données pour être
  stables ;
- le LSTM peut être sensible à la taille du corpus, au padding, au nombre
  d'epochs et au learning rate ;
- les scores sur petits échantillons Allociné peuvent varier fortement.

**Ce qu'il faut retenir** :
- une baseline simple peut être très forte ;
- les bigrams capturent certaines négations ou expressions courtes ;
- l'ordre des mots devient important dès qu'on passe à des architectures
  séquentielles.

**À améliorer** :
- ajouter validation croisée ou split fixe documenté ;
- sauvegarder les métriques de chaque expérience ;
- comparer précision, rappel et F1, pas seulement accuracy.

## Phase 3 - Transformers

**Objectif** : comprendre l'attention, le multi-head attention et le
fine-tuning d'un modèle pré-entraîné.

**Limites connues** :
- l'attention codée à la main reste une version simplifiée ;
- le fine-tuning CamemBERT peut être coûteux en temps et ressources ;
- avec très peu de données ou une seule epoch, CamemBERT peut faire moins bien
  que le pipeline de référence BoW + régression logistique ;
- les résultats dépendent du tokenizer, du max length, du batch size et du
  learning rate ;
- les modèles Hugging Face peuvent télécharger des poids lors de la première
  exécution.

**Ce qu'il faut retenir** :
- Query, Key et Value servent à calculer l'importance relative des tokens ;
- plusieurs têtes permettent de capturer plusieurs relations en parallèle ;
- le pré-entraînement apporte beaucoup, mais le fine-tuning doit être réglé et
  évalué correctement.

**À améliorer** :
- comparer plusieurs tailles de jeu d'entraînement ;
- répéter l'expérience Allociné sur plusieurs seeds et davantage que 200 avis ;
- sauvegarder clairement les modèles fine-tunes ou expliquer pourquoi ils ne
  sont pas versionnés.

## Phase 4 - RAG

**Objectif** : comprendre la séparation entre retrieval et génération.

**Limites connues** :
- le corpus local est petit ;
- FAISS montre bien le principe, mais ne gère pas à lui seul tout un système
  documentaire de production ;
- TF-IDF est sensible aux mots exacts ;
- les embeddings sémantiques peuvent récupérer des passages proches dans le
  sens mais pas toujours exacts ;
- la version sans clé API produit une réponse extractive ou simulée, moins
  fluide qu'un vrai LLM ;
- le pipeline doit refuser de répondre si le corpus ne contient pas
  l'information.

**Ce qu'il faut retenir** :
- un RAG fiable dépend autant du retrieval que du prompt ;
- le contexte récupéré doit être cité ou au moins traçable ;
- si le retrieval est mauvais, le LLM peut produire une réponse convaincante
  mais fausse.

**À améliorer** :
- diversifier les formulations au-delà des deux questions actuelles par document ;
- évaluer les embeddings sémantiques sur le même jeu annoté que le retrieval TF-IDF ;
- élargir les questions hors corpus avec des formulations plus adversariales ;
- ajouter une évaluation de faithfulness ;
- séparer clairement les sources citées de la réponse générée.

## Limites transverses

**Reproductibilité** :
- les expériences versionnées fixent explicitement la seed `42` ;
- certains calculs GPU peuvent malgré tout varier selon le matériel et les
  bibliothèques installées ;
- certains scripts peuvent télécharger datasets ou modèles externes ;
- les résultats peuvent varier selon CPU/GPU et versions de dépendances.

**Structure projet** :
- le repo est organisé comme un parcours d'apprentissage, pas comme une
  librairie Python packagée ;
- la suite automatisée couvre les briques locales déterministes, mais pas les
  entraînements longs ni les téléchargements Hugging Face ;
- la CI utilise volontairement des dépendances minimales et ne valide donc pas
  le fine-tuning CamemBERT de bout en bout.

**Présentation portfolio** :
- le README publie des courbes XOR, une matrice de confusion CamemBERT et les
  courbes d'apprentissage CamemBERT et les métriques du retrieval RAG ;
- l'interface Streamlit locale facilite la présentation du parcours, mais elle
  reste une démonstration mono-utilisateur sans authentification ni déploiement.

## À faire avant une version plus solide

- Enrichir progressivement les tests des fonctions pédagogiques importantes.
- Augmenter le nombre de seeds pour estimer plus finement la dispersion.
- Centraliser davantage les résultats dans des fichiers de rapport.
- Ajouter des questions multi-sources et recalibrer le seuil sur plus de données.
- Maintenir les versions épinglées lors des mises à jour de dépendances.
- Ajouter une analyse interactive des erreurs dans la démo Streamlit.
