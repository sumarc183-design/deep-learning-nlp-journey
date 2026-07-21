"""
Dataset partagé pour la Phase 2.

On utilise un petit corpus fait main (avis sur des produits, en français)
plutôt qu'un dataset externe volumineux, pour deux raisons :
1. Pédagogique : on veut comprendre le mécanisme, pas attendre un téléchargement
2. Pratique : ça tourne instantanément, même sur une machine modeste

Dans un vrai projet, tu remplacerais ça par un dataset réel
(ex: Allociné reviews, Amazon reviews FR, ton propre corpus d'entreprise...).
"""

# Avis positifs (label 1) et négatifs (label 0)
PHRASES = [
    # Positifs
    "ce produit est vraiment excellent",
    "je suis très content de mon achat",
    "super qualité je recommande",
    "livraison rapide et produit parfait",
    "un très bon rapport qualité prix",
    "je suis satisfait à cent pour cent",
    "excellent service client",
    "produit conforme à la description parfait",
    "je recommande vivement cet article",
    "très bonne expérience globale",
    # Négatifs
    "ce produit est vraiment décevant",
    "je suis très déçu de mon achat",
    "mauvaise qualité je ne recommande pas",
    "livraison en retard et produit cassé",
    "un très mauvais rapport qualité prix",
    "je ne suis pas satisfait du tout",
    "service client catastrophique",
    "produit non conforme à la description",
    "je déconseille vivement cet article",
    "très mauvaise expérience globale",
]

LABELS = [1] * 10 + [0] * 10  # 1 = positif, 0 = négatif

# Petit jeu de test (phrases jamais vues à l'entraînement)
PHRASES_TEST = [
    "excellent produit je suis ravi",
    "quel gâchis très mauvaise qualité",
    "parfait rapide et fiable",
    "décevant et mal emballé",
]
LABELS_TEST = [1, 0, 1, 0]
