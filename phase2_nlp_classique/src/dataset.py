"""
Shared dataset for Phase 2.

We use a small hand-made corpus (product reviews, in French) rather than a
large external dataset, for two reasons:
1. Teaching: we want to understand the mechanism, not wait for a download
2. Practical: it runs instantly, even on a modest machine

In a real project, you would replace it with a real dataset
(e.g. Allociné reviews, French Amazon reviews, your own company corpus...).
"""

# Positive (label 1) and negative (label 0) reviews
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
    # Negative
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

LABELS = [1] * 10 + [0] * 10  # 1 = positive, 0 = negative

# Small test set (sentences never seen during training)
PHRASES_TEST = [
    "excellent produit je suis ravi",
    "quel gâchis très mauvaise qualité",
    "parfait rapide et fiable",
    "décevant et mal emballé",
]
LABELS_TEST = [1, 0, 1, 0]

# CamemBERT validation set used to track learning per epoch.
# It is separate from the training set and from the final test set below.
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

# Larger set reserved for the CamemBERT evaluation. It is still for teaching, but
# avoids publishing a confusion matrix based on only 4 examples.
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
