# Décisions techniques (ADR)

Ce document trace les choix pédagogiques et techniques du projet
Deep Learning NLP Journey. L'objectif est de pouvoir expliquer le parcours en
entretien : ce qui a été fait, pourquoi cet ordre a été choisi, et quelles
alternatives ont été volontairement écartées.

Mis à jour au fil du projet, dans l'ordre des phases.

---

## Phase 1 - Fondamentaux du deep learning

### Commencer par un réseau from scratch en NumPy

**Décision** : implémenter un petit réseau de neurones à la main avec NumPy
avant d'utiliser PyTorch.

**Pourquoi** : cela force à comprendre les briques de base : forward pass,
loss, gradients, backpropagation et descente de gradient. PyTorch devient
ensuite plus clair, car on sait ce que `loss.backward()` automatise.

**Alternative écartée** : commencer directement par PyTorch. Plus rapide pour
entraîner un modèle, mais moins efficace pour comprendre les mécanismes
internes.

### Utiliser AND, OR et XOR comme problèmes pédagogiques

**Décision** : tester les réseaux sur des portes logiques simples.

**Pourquoi** : AND et OR montrent les cas linéairement séparables, tandis que
XOR montre pourquoi une couche cachée et une non-linéarité sont nécessaires.
C'est un exemple court mais très parlant.

**Alternative écartée** : commencer directement par un dataset texte. Le lien
entre architecture, capacité du modèle et apprentissage aurait été plus
difficile à isoler.

### Comparer capacité du modèle et learning rate

**Décision** : faire varier le nombre de couches/neurones et le learning rate.

**Pourquoi** : ces expériences montrent concrètement qu'un modèle trop simple
sous-apprend, qu'un learning rate trop faible apprend lentement, et qu'un
learning rate trop élevé peut rendre l'entraînement instable.

**Alternative écartée** : garder une seule configuration qui marche. Cela
aurait produit un script fonctionnel, mais moins formateur.

---

## Phase 2 - NLP classique

### Construire une baseline BoW + régression logistique

**Décision** : commencer par une représentation Bag of Words alimentée dans un
classifieur par régression logistique.

**Pourquoi** : c'est une baseline simple, rapide et interprétable. Elle donne
un point de comparaison avant d'utiliser des modèles plus complexes comme LSTM
ou Transformers.

**Alternative écartée** : passer directement au classifieur CamemBERT. Sans pipeline de référence, il
serait difficile de savoir si un modèle moderne apporte vraiment un gain.

### Montrer les embeddings appris depuis zéro

**Décision** : inclure un script qui explique les embeddings avant de passer
aux architectures séquence.

**Pourquoi** : les embeddings sont la transition entre une représentation
sparse de type Bag of Words et une représentation dense exploitable par des
réseaux neuronaux.

**Alternative écartée** : utiliser seulement des embeddings pré-entraînés.
Cela masque l'idée importante : un embedding est une représentation apprise.

### Ajouter un LSTM pour la classification de texte

**Décision** : introduire un classifieur LSTM après le pipeline BoW + régression logistique.

**Pourquoi** : le LSTM permet d'expliquer l'apport des modèles séquentiels :
l'ordre des mots compte, notamment pour des expressions comme "pas bon".

**Alternative écartée** : rester uniquement sur le pipeline BoW + régression logistique. La baseline est utile,
mais elle ignore largement l'ordre et la dynamique de la phrase.

---

## Phase 3 - Transformers et fine-tuning

### Coder l'attention à la main

**Décision** : implémenter le mécanisme d'attention avant d'utiliser un modèle
pré-entraîné.

**Pourquoi** : cela rend concret le rôle des matrices Query, Key et Value. Le
Transformer n'est plus une boîte noire : on comprend comment chaque token peut
pondérer les autres tokens.

**Alternative écartée** : expliquer seulement l'attention de manière théorique.
Le code rend les dimensions, les produits matriciels et la normalisation plus
faciles à vérifier.

### Ajouter le multi-head attention en exercice

**Décision** : implémenter plusieurs têtes d'attention en parallèle.

**Pourquoi** : cela montre qu'un Transformer peut apprendre plusieurs types de
relations entre tokens au même moment.

**Alternative écartée** : se limiter à une seule tête. Suffisant pour
comprendre le principe, mais incomplet pour expliquer les Transformers
modernes.

### Fine-tuner CamemBERT

**Décision** : utiliser CamemBERT pour la classification de texte en français.

**Pourquoi** : CamemBERT est pré-entraîné sur du français, ce qui le rend plus
adapté qu'un modèle anglophone générique pour des textes français.

**Alternative écartée** : entraîner un Transformer from scratch. Trop coûteux
pour un projet pédagogique et inutile pour montrer le fine-tuning.

---

## Phase 4 - RAG

### Construire un pipeline RAG minimal mais complet

**Décision** : implémenter indexation, retrieval, construction de prompt et
génération optionnelle.

**Pourquoi** : le RAG est plus qu'un appel LLM. Il faut comprendre les étapes :
représenter les documents, retrouver le contexte, construire le prompt, puis
répondre en se basant sur ce contexte.

**Alternative écartée** : appeler directement un LLM avec toute la question.
Cela ne montre pas la séparation entre retrieval et génération.

### Utiliser FAISS pour la recherche vectorielle

**Décision** : indexer les représentations avec FAISS.

**Pourquoi** : FAISS est un outil standard pour la recherche de voisins en
espace vectoriel. Il permet d'expliquer concrètement comment une question est
rapprochée des documents.

**Alternative écartée** : faire une boucle Python qui compare toutes les
distances. Plus simple au début, mais moins représentatif des outils utilisés
dans de vrais systèmes de retrieval.

### Fournir une version sans clé API

**Décision** : ajouter des exercices RAG locaux qui fonctionnent sans appel à
un fournisseur LLM.

**Pourquoi** : le projet doit rester exécutable même sans clé API. Cela aide à
isoler la partie retrieval de la partie génération.

**Alternative écartée** : rendre l'appel LLM obligatoire. Cela aurait rendu le
projet moins reproductible et plus dépendant de variables externes.

### Comparer vecteurs TF-IDF et embeddings sémantiques

**Décision** : inclure une comparaison entre approche lexicale et approche
sémantique.

**Pourquoi** : TF-IDF est rapide et interprétable, mais dépend des mots exacts.
Les embeddings sémantiques capturent mieux les reformulations. Les deux
approches ont des forces différentes.

**Alternative écartée** : ne montrer que les embeddings. Cela aurait masqué
l'intérêt d'une baseline lexicale simple.

---

## Pratiques transverses

### Tester les briques déterministes dans la CI

**Décision** : exécuter dans GitHub Actions une suite légère couvrant
l'attention NumPy, la cohérence du dataset et le RAG local TF-IDF + FAISS.

**Pourquoi** : ces tests donnent un retour rapide et reproductible sans
télécharger de dataset ou de modèle volumineux.

**Alternative écartée** : lancer le fine-tuning CamemBERT dans chaque CI. Ce
serait lent, coûteux en ressources et fragile face aux indisponibilites réseau.

### Construire le projet comme un parcours progressif

**Décision** : organiser le repo en phases chronologiques plutôt qu'en
modules techniques abstraits.

**Pourquoi** : le projet est un parcours d'apprentissage. La structure doit
montrer la progression : fondamentaux, NLP classique, Transformers, RAG.

**Alternative écartée** : organiser uniquement par type de code (`models`,
`data`, `utils`). Ce serait plus proche d'une application, mais moins lisible
pour raconter l'apprentissage.

### Garder des exercices dans chaque phase

**Décision** : ajouter des exercices pratiques en plus des scripts principaux.

**Pourquoi** : les exercices prouvent que les concepts ont été manipulés, pas
seulement lus ou exécutés.

**Alternative écartée** : ne garder que les scripts finaux. Cela aurait rendu
le parcours moins démonstratif.
