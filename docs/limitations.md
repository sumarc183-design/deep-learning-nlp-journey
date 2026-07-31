# Limites et robustesse du systeme

Ce document liste les limites connues du projet Deep Learning NLP Journey.
Comme il s'agit d'un projet pedagogique, les limites ne sont pas seulement des
defauts : elles indiquent aussi ce qu'il faut retenir techniquement.

## Principe general

- Les resultats des scripts pedagogiques ne doivent pas etre presentes comme
  des performances de production.
- Les petits corpus servent a comprendre les mecanismes, pas a prouver la
  superiorite d'un modele.
- Chaque modele doit etre compare a une baseline simple avant d'etre juge.
- Un modele plus complexe n'est pas automatiquement meilleur, surtout avec peu
  de donnees.

## Phase 1 - Fondamentaux

**Objectif** : comprendre forward pass, loss, backpropagation et descente de
gradient sur des exemples simples.

**Limites connues** :
- AND, OR et XOR sont des problemes minuscules ;
- les resultats ne disent rien sur la performance en donnees reelles ;
- l'implementation NumPy est pedagogique, pas optimisee ;
- la stabilite depend fortement du learning rate et de l'initialisation.

**Ce qu'il faut retenir** :
- XOR montre la necessite d'une couche cachee ;
- PyTorch automatise le calcul des gradients, mais ne remplace pas la
  comprehension du mecanisme ;
- une architecture trop simple sous-apprend, une configuration mal reglee peut
  diverger.

**A ameliorer** :
- tester la stabilite sur des problemes plus realistes que XOR ;
- formaliser les resultats dans un petit tableau comparatif.

## Phase 2 - NLP classique

**Objectif** : passer du texte brut a des representations numeriques et
construire des baselines.

**Limites connues** :
- la representation Bag of Words ignore largement l'ordre des mots ;
- les representations lexicales TF-IDF ou BoW dependent beaucoup du vocabulaire exact ;
- les embeddings appris depuis zero demandent plus de donnees pour etre
  stables ;
- le LSTM peut etre sensible a la taille du corpus, au padding, au nombre
  d'epochs et au learning rate ;
- les scores sur petits echantillons Allocine peuvent varier fortement.

**Ce qu'il faut retenir** :
- une baseline simple peut etre tres forte ;
- les bigrams capturent certaines negations ou expressions courtes ;
- l'ordre des mots devient important des qu'on passe a des architectures
  sequentielles.

**A ameliorer** :
- ajouter validation croisee ou split fixe documente ;
- sauvegarder les metriques de chaque experience ;
- comparer precision, rappel et F1, pas seulement accuracy.

## Phase 3 - Transformers

**Objectif** : comprendre l'attention, le multi-head attention et le
fine-tuning d'un modele pre-entraine.

**Limites connues** :
- l'attention codee a la main reste une version simplifiee ;
- le fine-tuning CamemBERT peut etre couteux en temps et ressources ;
- avec tres peu de donnees ou une seule epoch, CamemBERT peut faire moins bien
  que le pipeline de reference BoW + regression logistique ;
- les resultats dependent du tokenizer, du max length, du batch size et du
  learning rate ;
- les modeles Hugging Face peuvent telecharger des poids lors de la premiere
  execution.

**Ce qu'il faut retenir** :
- Query, Key et Value servent a calculer l'importance relative des tokens ;
- plusieurs tetes permettent de capturer plusieurs relations en parallele ;
- le pre-entrainement apporte beaucoup, mais le fine-tuning doit etre regle et
  evalue correctement.

**A ameliorer** :
- comparer plusieurs tailles de jeu d'entrainement ;
- repeter l'experience Allocine sur plusieurs seeds et davantage que 200 avis ;
- sauvegarder clairement les modeles fine-tunes ou expliquer pourquoi ils ne
  sont pas versionnes.

## Phase 4 - RAG

**Objectif** : comprendre la separation entre retrieval et generation.

**Limites connues** :
- le corpus local est petit ;
- FAISS montre bien le principe, mais ne gere pas a lui seul tout un systeme
  documentaire de production ;
- TF-IDF est sensible aux mots exacts ;
- les embeddings semantiques peuvent recuperer des passages proches dans le
  sens mais pas toujours exacts ;
- la version sans cle API produit une reponse extractive ou simulee, moins
  fluide qu'un vrai LLM ;
- le pipeline doit refuser de repondre si le corpus ne contient pas
  l'information.

**Ce qu'il faut retenir** :
- un RAG fiable depend autant du retrieval que du prompt ;
- le contexte recupere doit etre cite ou au moins tracable ;
- si le retrieval est mauvais, le LLM peut produire une reponse convaincante
  mais fausse.

**A ameliorer** :
- diversifier les formulations au-dela des deux questions actuelles par document ;
- evaluer les embeddings semantiques sur le meme jeu annote que le retrieval TF-IDF ;
- elargir les questions hors corpus avec des formulations plus adversariales ;
- ajouter une evaluation de faithfulness ;
- separer clairement les sources citees de la reponse generee.

## Limites transverses

**Reproductibilite** :
- les experiences versionnees fixent explicitement la seed `42` ;
- certains calculs GPU peuvent malgre tout varier selon le materiel et les
  bibliotheques installees ;
- certains scripts peuvent telecharger datasets ou modeles externes ;
- les resultats peuvent varier selon CPU/GPU et versions de dependances.

**Structure projet** :
- le repo est organise comme un parcours d'apprentissage, pas comme une
  librairie Python packagee ;
- la suite automatisee couvre les briques locales deterministes, mais pas les
  entrainements longs ni les telechargements Hugging Face ;
- la CI utilise volontairement des dependances minimales et ne valide donc pas
  le fine-tuning CamemBERT de bout en bout.

**Presentation portfolio** :
- le README publie des courbes XOR, une matrice de confusion CamemBERT et les
  courbes d'apprentissage CamemBERT et les metriques du retrieval RAG ;
- l'interface Streamlit locale facilite la presentation du parcours, mais elle
  reste une demonstration mono-utilisateur sans authentification ni deploiement.

## A faire avant une version plus solide

- Enrichir progressivement les tests des fonctions pedagogiques importantes.
- Augmenter le nombre de seeds pour estimer plus finement la dispersion.
- Centraliser davantage les resultats dans des fichiers de rapport.
- Ajouter des questions multi-sources et recalibrer le seuil sur plus de donnees.
- Maintenir les versions epinglees lors des mises a jour de dependances.
- Ajouter une analyse interactive des erreurs dans la demo Streamlit.
