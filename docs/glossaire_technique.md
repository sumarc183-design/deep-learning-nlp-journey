# Glossaire technique et catégories

Ce glossaire fixe le sens des termes employés dans le dépôt. Il distingue les
données, représentations, algorithmes, architectures, modèles, index,
pipelines et mesures afin d'éviter les raccourcis trompeurs.

| Terme | Catégorie correcte | Rôle dans le projet |
|---|---|---|
| Corpus / dataset | Données | Ensemble de textes et labels utilisés pour entraîner ou évaluer. |
| Tokenizer | Composant de prétraitement | Découpe le texte en tokens et produit des identifiants. Ce n'est pas un modèle de classification. |
| Bag of Words (BoW) | Représentation vectorielle lexicale | Compte les occurrences des termes. BoW seul ne prédit aucune classe. |
| TF-IDF | Méthode de pondération et vectorisation lexicale | Produit des vecteurs creux fondés sur les termes et leur rareté. Ce ne sont pas des embeddings appris. |
| Régression logistique | Modèle statistique linéaire / algorithme de classification | Apprend à prédire positif ou négatif à partir des vecteurs BoW. |
| BoW + régression logistique | Pipeline de classification | Enchaîne la représentation BoW et le classifieur linéaire. |
| Embedding | Représentation vectorielle dense apprise | Encode un token, une phrase ou un document dans un espace vectoriel appris. |
| Sentence Transformer | Modèle encodeur | Produit des embeddings sémantiques de phrases ou documents. |
| LSTM | Architecture récurrente | Définit des cellules et connexions récurrentes ; le classifieur LSTM complet est un modèle entraîné. |
| Transformer | Architecture neuronale | Utilise notamment l'attention ; une architecture n'est pas un checkpoint entraîné. |
| CamemBERT | Modèle de langue pré-entraîné de type Transformer | Le checkpoint est adapté ici avec une tête de classification. |
| Fine-tuning | Procédure d'entraînement | Adapte les paramètres d'un modèle pré-entraîné à une tâche cible. |
| FAISS | Bibliothèque de recherche vectorielle | Construit et interroge un index de vecteurs. FAISS n'est ni un modèle ni un embedding. |
| Index FAISS | Structure de données de recherche | Stocke les vecteurs et retourne leurs plus proches voisins. |
| Retrieval | Composant de recherche | Sélectionne les documents ou passages pertinents avant la génération. |
| RAG | Pipeline ou système | Combine retrieval, construction de contexte et génération. Le RAG n'est pas un modèle unique. |
| LLM | Modèle de génération | Génère du texte à partir du prompt et du contexte récupérés. |
| Loss | Fonction objectif et valeur d'optimisation | Mesure l'erreur différentiable minimisée pendant l'entraînement. |
| Accuracy, précision, recall, F1, MRR, NDCG | Métriques d'évaluation | Mesurent la classification ou le classement ; elles ne sont pas optimisées de la même façon que la loss. |
| Baseline | Point de comparaison expérimental | Peut designer un pipeline simple complet, mais son contenu doit toujours être précisé. |

## Nommage retenu

Dans ce dépôt, la comparaison Allociné oppose exactement :

1. le pipeline `Bag of Words + regression logistique` ;
2. le classifieur `CamemBERT fine-tune`.

Pour le RAG local, TF-IDF produit des **vecteurs lexicaux**, FAISS les indexe,
le composant de retrieval retourne les documents et une étape distincte produit
la réponse. Le terme **embedding sémantique** est réservé aux vecteurs appris
par un encodeur comme Sentence Transformers.
