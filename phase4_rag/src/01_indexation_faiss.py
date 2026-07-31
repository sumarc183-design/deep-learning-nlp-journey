"""
PHASE 4 - Étape 1 : Indexation et recherche vectorielle avec FAISS
======================================================================

Avant de générer une réponse (étape 2), il faut d'abord pouvoir RETROUVER
les documents pertinents dans un corpus, potentiellement énorme (des
milliers, voire des millions de documents). Parcourir tout le corpus à
chaque requête serait bien trop lent.

FAISS (Facebook AI Similarity Search) est une librairie optimisée pour
faire de la recherche de similarité dans de grands volumes de vecteurs,
en un temps raisonnable.

Le pipeline complet :
    1. Chaque document est transformé en représentation vectorielle
    2. Tous les vecteurs sont indexés dans FAISS
    3. Une question est elle aussi transformée en vecteur
    4. FAISS retrouve les documents dont le vecteur est le plus proche

Note sur les représentations utilisées ici : dans un vrai système RAG en
production, on pourrait utiliser un encodeur d'embeddings dédié et pré-entraîné
(ex: `sentence-transformers`, ou l'API d'embeddings d'OpenAI/Voyage/Cohere).
Ici, pour rester 100% testable sans dépendance réseau externe, on utilise
TF-IDF (vu que c'est du texte assez court et technique, ça fonctionne
raisonnablement bien). Le README de cette phase explique comment
brancher des embeddings sémantiques appris.
"""

import numpy as np
import faiss
from sklearn.feature_extraction.text import TfidfVectorizer

from corpus import DOCUMENTS

# ============================================================
# 1. VECTORISATION LEXICALE DU CORPUS (vecteurs TF-IDF)
# ============================================================
vectorizer = TfidfVectorizer()
document_vectors = vectorizer.fit_transform(DOCUMENTS).toarray().astype("float32")

print(f"Nombre de documents indexés : {len(DOCUMENTS)}")
print(f"Dimension des vecteurs TF-IDF : {document_vectors.shape[1]}")

# ============================================================
# 2. NORMALISATION
# ============================================================
# On normalise les vecteurs pour que le produit scalaire (dot product)
# soit équivalent à une similarité cosinus. C'est une pratique standard
# en recherche vectorielle.
faiss.normalize_L2(document_vectors)

# ============================================================
# 3. CRÉATION DE L'INDEX FAISS
# ============================================================
# IndexFlatIP = recherche EXACTE (pas d'approximation) par produit scalaire
# ("IP" = Inner Product). Pour des corpus énormes (millions de documents),
# on utiliserait plutôt un index approximatif (ex: IndexIVFFlat, HNSW)
# pour un compromis vitesse/précision.
dimension = document_vectors.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(document_vectors)

print(f"Index FAISS créé avec {index.ntotal} vecteurs.")


# ============================================================
# 4. FONCTION DE RECHERCHE
# ============================================================
def rechercher(question, k=2):
    """Retourne les k documents les plus pertinents pour une question donnée."""
    vecteur_question = vectorizer.transform([question]).toarray().astype("float32")
    faiss.normalize_L2(vecteur_question)

    # index.search retourne les distances (scores de similarité) et les
    # indices des k documents les plus proches
    scores, indices = index.search(vecteur_question, k)

    resultats = []
    for score, idx in zip(scores[0], indices[0]):
        resultats.append({"document": DOCUMENTS[idx], "score": float(score)})
    return resultats


# ============================================================
# 5. DÉMONSTRATION
# ============================================================
questions_test = [
    "Comment fonctionne l'algorithme de backpropagation ?",
    "Qu'est-ce que le RAG ?",
    "Comment un modèle peut-il éviter d'oublier ce qu'il sait déjà pendant le fine-tuning ?",
]

for question in questions_test:
    print(f"\n{'=' * 70}")
    print(f"Question : {question}")
    print(f"{'-' * 70}")
    resultats = rechercher(question, k=2)
    for i, res in enumerate(resultats, 1):
        print(f"\n  [{i}] (score: {res['score']:.3f})")
        print(f"      {res['document']}")

print(f"""
{'=' * 70}
--- Points clés ---
1. La recherche est vectorielle et lexicale : TF-IDF compare les termes
   partagés et leur importance, sans comprendre seul leur sens.
2. FAISS permet de scaler cette recherche à des millions de documents
   tout en restant rapide (index optimisés en C++).
3. Ici on utilise TF-IDF par simplicité (100% local, pas de téléchargement).
   En production, des embeddings sémantiques produits par `sentence-transformers` ou une
   API d'embeddings (OpenAI, Voyage, Cohere...) donneraient des résultats
   sémantiquement bien plus fins (ex: comprendre que "backprop" et
   "rétropropagation" désignent la même chose, même sans mot commun).
""")
