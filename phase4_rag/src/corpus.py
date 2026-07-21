"""
Corpus de connaissances pour la démo RAG.

On utilise ici des petits paragraphes sur des concepts de deep learning
(un clin d'œil aux phases précédentes du projet) plutôt qu'un vrai corpus
d'entreprise, pour rester cohérent avec le reste du projet et pouvoir
tester facilement avec des questions dont on connaît déjà la réponse.

Dans un vrai projet RAG, ce corpus serait remplacé par : de la documentation
interne, des tickets support, des contrats, des articles de blog, etc.
"""

DOCUMENTS = [
    "La backpropagation est l'algorithme qui permet de calculer les gradients "
    "de la fonction de coût par rapport à chaque poids du réseau, en appliquant "
    "la règle de dérivation en chaîne de la sortie vers l'entrée, couche par couche.",

    "Un embedding est une représentation vectorielle d'un mot ou d'un token, "
    "apprise de telle sorte que des éléments au sens proche aient des vecteurs "
    "proches dans l'espace vectoriel, mesurée par la similarité cosinus.",

    "Le mécanisme d'attention calcule, pour chaque mot d'une phrase, un score "
    "de pertinence par rapport à tous les autres mots via la formule "
    "softmax(QK^T / racine(d)) V, où Q, K et V sont des projections apprises.",

    "Un LSTM (Long Short-Term Memory) est un réseau de neurones récurrent qui "
    "traite une séquence mot par mot en maintenant un état caché, ce qui lui "
    "permet de capturer l'ordre des mots, contrairement à un simple bag-of-words.",

    "Le fine-tuning consiste à repartir d'un modèle déjà pré-entraîné sur un "
    "immense corpus, puis à l'adapter à une tâche spécifique avec peu de "
    "données et un taux d'apprentissage faible, pour éviter d'oublier ce qu'il sait déjà.",

    "Le RAG (Retrieval-Augmented Generation) combine un système de recherche "
    "d'information (retrieval) avec un modèle de génération de texte (un LLM), "
    "afin que les réponses générées s'appuient sur des documents réels plutôt "
    "que sur la seule mémoire du modèle.",

    "Le sur-apprentissage (overfitting) se produit quand un modèle mémorise "
    "les données d'entraînement plutôt que d'apprendre des motifs généralisables, "
    "ce qui se traduit par de bonnes performances à l'entraînement mais de "
    "mauvaises performances sur des données jamais vues.",

    "Un token n'est pas toujours un mot entier : les tokenizers modernes comme "
    "SentencePiece ou BPE découpent le texte en sous-mots, ce qui permet de "
    "gérer des mots rares ou inconnus en les décomposant en morceaux connus.",
]
