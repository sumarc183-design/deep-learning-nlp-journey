# Glossaire technique et categories

Ce glossaire fixe le sens des termes employes dans le depot. Il distingue les
donnees, representations, algorithmes, architectures, modeles, index,
pipelines et mesures afin d'eviter les raccourcis trompeurs.

| Terme | Categorie correcte | Role dans le projet |
|---|---|---|
| Corpus / dataset | Donnees | Ensemble de textes et labels utilises pour entrainer ou evaluer. |
| Tokenizer | Composant de pretraitement | Decoupe le texte en tokens et produit des identifiants. Ce n'est pas un modele de classification. |
| Bag of Words (BoW) | Representation vectorielle lexicale | Compte les occurrences des termes. BoW seul ne predit aucune classe. |
| TF-IDF | Methode de ponderation et vectorisation lexicale | Produit des vecteurs creux fondes sur les termes et leur rarete. Ce ne sont pas des embeddings appris. |
| Regression logistique | Modele statistique lineaire / algorithme de classification | Apprend a predire positif ou negatif a partir des vecteurs BoW. |
| BoW + regression logistique | Pipeline de classification | Enchaine la representation BoW et le classifieur lineaire. |
| Embedding | Representation vectorielle dense apprise | Encode un token, une phrase ou un document dans un espace vectoriel appris. |
| Sentence Transformer | Modele encodeur | Produit des embeddings semantiques de phrases ou documents. |
| LSTM | Architecture recurrente | Definit des cellules et connexions recurrentes ; le classifieur LSTM complet est un modele entraine. |
| Transformer | Architecture neuronale | Utilise notamment l'attention ; une architecture n'est pas un checkpoint entraine. |
| CamemBERT | Modele de langue pre-entraine de type Transformer | Le checkpoint est adapte ici avec une tete de classification. |
| Fine-tuning | Procedure d'entrainement | Adapte les parametres d'un modele pre-entraine a une tache cible. |
| FAISS | Bibliotheque de recherche vectorielle | Construit et interroge un index de vecteurs. FAISS n'est ni un modele ni un embedding. |
| Index FAISS | Structure de donnees de recherche | Stocke les vecteurs et retourne leurs plus proches voisins. |
| Retrieval | Composant de recherche | Selectionne les documents ou passages pertinents avant la generation. |
| RAG | Pipeline ou systeme | Combine retrieval, construction de contexte et generation. Le RAG n'est pas un modele unique. |
| LLM | Modele de generation | Genere du texte a partir du prompt et du contexte recuperes. |
| Loss | Fonction objectif et valeur d'optimisation | Mesure l'erreur differentiable minimisee pendant l'entrainement. |
| Accuracy, precision, recall, F1, MRR, NDCG | Metriques d'evaluation | Mesurent la classification ou le classement ; elles ne sont pas optimisees de la meme facon que la loss. |
| Baseline | Point de comparaison experimental | Peut designer un pipeline simple complet, mais son contenu doit toujours etre precise. |

## Nommage retenu

Dans ce depot, la comparaison Allocine oppose exactement :

1. le pipeline `Bag of Words + regression logistique` ;
2. le classifieur `CamemBERT fine-tune`.

Pour le RAG local, TF-IDF produit des **vecteurs lexicaux**, FAISS les indexe,
le composant de retrieval retourne les documents et une etape distincte produit
la reponse. Le terme **embedding semantique** est reserve aux vecteurs appris
par un encodeur comme Sentence Transformers.
