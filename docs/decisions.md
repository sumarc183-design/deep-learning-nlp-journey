# Decisions techniques (ADR)

Ce document trace les choix pedagogiques et techniques du projet
Deep Learning NLP Journey. L'objectif est de pouvoir expliquer le parcours en
entretien : ce qui a ete fait, pourquoi cet ordre a ete choisi, et quelles
alternatives ont ete volontairement ecartees.

Mis a jour au fil du projet, dans l'ordre des phases.

---

## Phase 1 - Fondamentaux du deep learning

### Commencer par un reseau from scratch en NumPy

**Decision** : implementer un petit reseau de neurones a la main avec NumPy
avant d'utiliser PyTorch.

**Pourquoi** : cela force a comprendre les briques de base : forward pass,
loss, gradients, backpropagation et descente de gradient. PyTorch devient
ensuite plus clair, car on sait ce que `loss.backward()` automatise.

**Alternative ecartee** : commencer directement par PyTorch. Plus rapide pour
entrainer un modele, mais moins efficace pour comprendre les mecanismes
internes.

### Utiliser AND, OR et XOR comme problemes pedagogiques

**Decision** : tester les reseaux sur des portes logiques simples.

**Pourquoi** : AND et OR montrent les cas lineairement separables, tandis que
XOR montre pourquoi une couche cachee et une non-linearite sont necessaires.
C'est un exemple court mais tres parlant.

**Alternative ecartee** : commencer directement par un dataset texte. Le lien
entre architecture, capacite du modele et apprentissage aurait ete plus
difficile a isoler.

### Comparer capacite du modele et learning rate

**Decision** : faire varier le nombre de couches/neurones et le learning rate.

**Pourquoi** : ces experiences montrent concretement qu'un modele trop simple
sous-apprend, qu'un learning rate trop faible apprend lentement, et qu'un
learning rate trop eleve peut rendre l'entrainement instable.

**Alternative ecartee** : garder une seule configuration qui marche. Cela
aurait produit un script fonctionnel, mais moins formateur.

---

## Phase 2 - NLP classique

### Construire une baseline BoW + regression logistique

**Decision** : commencer par une representation Bag of Words alimentee dans un
classifieur par regression logistique.

**Pourquoi** : c'est une baseline simple, rapide et interpretable. Elle donne
un point de comparaison avant d'utiliser des modeles plus complexes comme LSTM
ou Transformers.

**Alternative ecartee** : passer directement au classifieur CamemBERT. Sans pipeline de reference, il
serait difficile de savoir si un modele moderne apporte vraiment un gain.

### Montrer les embeddings appris depuis zero

**Decision** : inclure un script qui explique les embeddings avant de passer
aux architectures sequence.

**Pourquoi** : les embeddings sont la transition entre une representation
sparse de type Bag of Words et une representation dense exploitable par des
reseaux neuronaux.

**Alternative ecartee** : utiliser seulement des embeddings pre-entraines.
Cela masque l'idee importante : un embedding est une representation apprise.

### Ajouter un LSTM pour la classification de texte

**Decision** : introduire un classifieur LSTM apres le pipeline BoW + regression logistique.

**Pourquoi** : le LSTM permet d'expliquer l'apport des modeles sequentiels :
l'ordre des mots compte, notamment pour des expressions comme "pas bon".

**Alternative ecartee** : rester uniquement sur le pipeline BoW + regression logistique. La baseline est utile,
mais elle ignore largement l'ordre et la dynamique de la phrase.

---

## Phase 3 - Transformers et fine-tuning

### Coder l'attention a la main

**Decision** : implementer le mecanisme d'attention avant d'utiliser un modele
pre-entraine.

**Pourquoi** : cela rend concret le role des matrices Query, Key et Value. Le
Transformer n'est plus une boite noire : on comprend comment chaque token peut
ponderer les autres tokens.

**Alternative ecartee** : expliquer seulement l'attention de maniere theorique.
Le code rend les dimensions, les produits matriciels et la normalisation plus
faciles a verifier.

### Ajouter le multi-head attention en exercice

**Decision** : implementer plusieurs tetes d'attention en parallele.

**Pourquoi** : cela montre qu'un Transformer peut apprendre plusieurs types de
relations entre tokens au meme moment.

**Alternative ecartee** : se limiter a une seule tete. Suffisant pour
comprendre le principe, mais incomplet pour expliquer les Transformers
modernes.

### Fine-tuner CamemBERT

**Decision** : utiliser CamemBERT pour la classification de texte en francais.

**Pourquoi** : CamemBERT est pre-entraine sur du francais, ce qui le rend plus
adapte qu'un modele anglophone generique pour des textes francais.

**Alternative ecartee** : entrainer un Transformer from scratch. Trop couteux
pour un projet pedagogique et inutile pour montrer le fine-tuning.

---

## Phase 4 - RAG

### Construire un pipeline RAG minimal mais complet

**Decision** : implementer indexation, retrieval, construction de prompt et
generation optionnelle.

**Pourquoi** : le RAG est plus qu'un appel LLM. Il faut comprendre les etapes :
representer les documents, retrouver le contexte, construire le prompt, puis
repondre en se basant sur ce contexte.

**Alternative ecartee** : appeler directement un LLM avec toute la question.
Cela ne montre pas la separation entre retrieval et generation.

### Utiliser FAISS pour la recherche vectorielle

**Decision** : indexer les representations avec FAISS.

**Pourquoi** : FAISS est un outil standard pour la recherche de voisins en
espace vectoriel. Il permet d'expliquer concretement comment une question est
rapprochee des documents.

**Alternative ecartee** : faire une boucle Python qui compare toutes les
distances. Plus simple au debut, mais moins representatif des outils utilises
dans de vrais systemes de retrieval.

### Fournir une version sans cle API

**Decision** : ajouter des exercices RAG locaux qui fonctionnent sans appel a
un fournisseur LLM.

**Pourquoi** : le projet doit rester executable meme sans cle API. Cela aide a
isoler la partie retrieval de la partie generation.

**Alternative ecartee** : rendre l'appel LLM obligatoire. Cela aurait rendu le
projet moins reproductible et plus dependant de variables externes.

### Comparer vecteurs TF-IDF et embeddings semantiques

**Decision** : inclure une comparaison entre approche lexicale et approche
semantique.

**Pourquoi** : TF-IDF est rapide et interpretable, mais depend des mots exacts.
Les embeddings semantiques capturent mieux les reformulations. Les deux
approches ont des forces differentes.

**Alternative ecartee** : ne montrer que les embeddings. Cela aurait masque
l'interet d'une baseline lexicale simple.

---

## Pratiques transverses

### Tester les briques deterministes dans la CI

**Decision** : executer dans GitHub Actions une suite legere couvrant
l'attention NumPy, la coherence du dataset et le RAG local TF-IDF + FAISS.

**Pourquoi** : ces tests donnent un retour rapide et reproductible sans
telecharger de dataset ou de modele volumineux.

**Alternative ecartee** : lancer le fine-tuning CamemBERT dans chaque CI. Ce
serait lent, couteux en ressources et fragile face aux indisponibilites reseau.

### Construire le projet comme un parcours progressif

**Decision** : organiser le repo en phases chronologiques plutot qu'en
modules techniques abstraits.

**Pourquoi** : le projet est un parcours d'apprentissage. La structure doit
montrer la progression : fondamentaux, NLP classique, Transformers, RAG.

**Alternative ecartee** : organiser uniquement par type de code (`models`,
`data`, `utils`). Ce serait plus proche d'une application, mais moins lisible
pour raconter l'apprentissage.

### Garder des exercices dans chaque phase

**Decision** : ajouter des exercices pratiques en plus des scripts principaux.

**Pourquoi** : les exercices prouvent que les concepts ont ete manipules, pas
seulement lus ou executes.

**Alternative ecartee** : ne garder que les scripts finaux. Cela aurait rendu
le parcours moins demonstratif.
