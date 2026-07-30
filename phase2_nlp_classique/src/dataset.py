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

# Jeu de validation CamemBERT utilise pour suivre l'apprentissage par epoch.
# Il est distinct de l'entrainement et du test final publie ci-dessous.
PHRASES_VALIDATION_CAMEMBERT = [
    # Positifs
    "interface claire et prise en main immediate",
    "commande conforme et finitions soignees",
    "support aimable et solution trouvee rapidement",
    "tres bonne surprise a la reception",
    "resultat au dela de mes attentes",
    # Negatifs
    "notice incomprehensible et installation impossible",
    "commande incomplete et finitions baclees",
    "support desagreable et aucune solution proposee",
    "tres mauvaise surprise a la reception",
    "resultat bien en dessous de mes attentes",
]
LABELS_VALIDATION_CAMEMBERT = [1] * 5 + [0] * 5

# Jeu plus large reserve a l'evaluation CamemBERT. Il reste pedagogique, mais
# evite de publier une matrice de confusion fondee sur seulement 4 exemples.
PHRASES_TEST_CAMEMBERT = PHRASES_TEST + [
    # Positifs
    "service impeccable et equipe tres reactive",
    "colis recu rapidement en parfait etat",
    "article robuste et agreable a utiliser",
    "achat reussi je suis pleinement satisfait",
    "fonctionne parfaitement depuis le premier jour",
    "qualite remarquable pour ce tarif",
    "experience fluide et tres positive",
    "je racheterais ce produit sans hesiter",
    # Negatifs
    "produit inutilisable des la premiere utilisation",
    "colis arrive en retard et fortement endommage",
    "article fragile et desagreable a utiliser",
    "je regrette vraiment cet achat",
    "service lent et equipe impossible a joindre",
    "ne fonctionne deja plus apres un jour",
    "qualite mediocre pour un prix excessif",
    "experience penible je ne recommande absolument pas",
]
LABELS_TEST_CAMEMBERT = LABELS_TEST + [1] * 8 + [0] * 8
