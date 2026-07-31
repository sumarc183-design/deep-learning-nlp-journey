"""
Corpus de connaissances pour les demos RAG.

Le corpus contient des paragraphes courts sur les notions vues dans le
projet, plus quelques notes issues des exercices realises.
"""

DOCUMENTS_BY_ID = {
    "backpropagation": "La backpropagation est l'algorithme qui permet de calculer les gradients "
    "de la fonction de cout par rapport a chaque poids du reseau, en appliquant "
    "la regle de derivation en chaine de la sortie vers l'entree, couche par couche.",

    "embeddings": "Un embedding est une representation vectorielle d'un mot ou d'un token, "
    "apprise de telle sorte que des elements au sens proche aient des vecteurs "
    "proches dans l'espace vectoriel, mesuree par la similarite cosinus.",

    "attention": "Le mecanisme d'attention calcule, pour chaque mot d'une phrase, un score "
    "de pertinence par rapport a tous les autres mots via la formule "
    "softmax(QK^T / racine(d)) V, ou Q, K et V sont des projections apprises.",

    "lstm": "Le LSTM (Long Short-Term Memory) est une architecture recurrente utilisee "
    "dans un reseau pour traiter une sequence mot par mot avec un etat cache, ce qui lui "
    "permet de capturer l'ordre des mots, contrairement a un simple bag-of-words.",

    "fine_tuning": "Le fine-tuning consiste a repartir d'un modele deja pre-entraine sur un "
    "immense corpus, puis a l'adapter a une tache specifique avec peu de "
    "donnees et un taux d'apprentissage faible, pour eviter d'oublier ce qu'il sait deja.",

    "rag": "Le RAG (Retrieval-Augmented Generation) combine un systeme de recherche "
    "d'information, appele retrieval, avec un modele de generation de texte, "
    "afin que les reponses generees s'appuient sur des documents reels plutot "
    "que sur la seule memoire du modele.",

    "overfitting": "Le sur-apprentissage, ou overfitting, se produit quand un modele memorise "
    "les donnees d'entrainement plutot que d'apprendre des motifs generalisables, "
    "ce qui se traduit par de bonnes performances a l'entrainement mais de "
    "mauvaises performances sur des donnees jamais vues.",

    "tokenization": "Un token n'est pas toujours un mot entier : les tokenizers modernes comme "
    "SentencePiece ou BPE decoupent le texte en sous-mots, ce qui permet de "
    "gerer des mots rares ou inconnus en les decomposant en morceaux connus.",

    "xor": "Dans la phase 1 du projet, les portes logiques AND, OR et XOR servent a "
    "comprendre la capacite d'un reseau de neurones. AND et OR sont faciles, "
    "mais XOR montre pourquoi une couche cachee et une non-linearite sont utiles.",

    "bow_allocine": "Dans la phase 2, le pipeline Bag of Words plus regression logistique "
    "sur Allocine montre qu'un classifieur lineaire peut etre performant. Avec "
    "5000 avis d'entrainement, la regression logistique atteint environ 89% "
    "d'accuracy sur un echantillon de test.",

    "camembert_comparison": "Dans la phase 3, le classifieur CamemBERT fine-tune est compare "
    "au pipeline Bag of Words plus regression logistique sur Allocine. Avec 200 avis "
    "d'entrainement, CamemBERT atteint 90.5% d'accuracy contre 77.5% pour le pipeline lexical.",

    "rag_local": "Dans la phase 4 du projet, le mini chatbot RAG local utilise FAISS pour "
    "retrouver les documents pertinents, construit un prompt avec le contexte, "
    "puis produit une reponse extractive sans cle API.",
}

DOCUMENT_IDS = list(DOCUMENTS_BY_ID)
DOCUMENTS = list(DOCUMENTS_BY_ID.values())
