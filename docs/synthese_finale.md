# Synthèse finale - Deep Learning NLP Journey

Ce document résume en une lecture ce que le projet démontre, les améliorations
apportées, les preuves mesurées, les limites actuelles et les prochaines étapes.
Les choix techniques détaillés restent dans `docs/decisions.md` et les limites
par phase dans `docs/limitations.md`.

## Résumé technique

Le projet fournit un parcours exécutable allant d'un réseau NumPy code à la
main jusqu'à CamemBERT et à un RAG local TF-IDF + FAISS. Les expériences
offline sont reproductibles sans clé API et couvertes par une suite de tests. Le
retrieval retrouve la bonne source au premier rang sur 24 questions annotées.
Au seuil lexical `0.16`, les 24 questions connues sont acceptées et les 10
questions hors corpus sont refusées.

Ces résultats valident le fonctionnement du projet sur son corpus pédagogique.
Ils ne prouvent pas une performance de production ni une généralisation à des
données réelles de grande taille.

## Résultats valides

| Composant | Mesure | Résultat | Périmètre |
|---|---|---:|---|
| Tests offline | Suite pytest | 32 tests passes | Sans modèle ou dataset à télécharger |
| Réseau XOR | Convergences | 5/5 | Seeds 1, 7, 21, 42, 99 |
| Réseau XOR | Loss finale | 0.001980 +/- 0.000400 | Moyenne et écart-type sur 5 seeds |
| CamemBERT | Accuracy validation | 0.900 | 10 phrases distinctes de l'entraînement et du test final |
| CamemBERT | Accuracy / F1 macro test | 1.000 / 1.000 | 20 phrases de test final, matrice `[[10, 0], [0, 10]]` |
| Allociné - pipeline BoW + régression logistique | Accuracy / F1 macro | 0.775 / 0.772 | 200 train, 200 test final |
| Allociné - classifieur CamemBERT fine-tune | Accuracy / F1 macro | 0.905 / 0.904 | 200 train, 100 validation, 200 test final |
| Retrieval RAG | Precision@3 | 0.333 | Une source pertinente sur 3 résultats |
| Retrieval RAG | Recall@3 / MRR | 1.000 / 1.000 | 24 questions, bonne source toujours première |
| Refus RAG | Acceptation valide | 1.000 | 24 questions connues |
| Refus RAG | Refus hors corpus | 1.000 | 10 questions hors corpus |
| Refus RAG | Balanced accuracy | 1.000 | Seuil lexical 0.16 |

La Precision@3 de `0.333` est mécanique : chaque question possède une seule
source pertinente attendue et le moteur retourne trois documents. Recall@3 et
MRR sont donc plus informatifs pour juger respectivement la couverture et le
classement.

## Améliorations apportées

| Problème initial | Amélioration | Preuve obtenue |
|---|---|---|
| Commandes surtout Windows | Chemins `/` et équivalents PowerShell/Bash/zsh | Catalogue de commandes multiplateforme |
| CI sans vérification des figures | Installation de Matplotlib et génération réelle de PNG en test | Courbes XOR et figures RAG couvertes en CI |
| Résultats liés à une seule initialisation | Seeds explicites et expérience sur 5 seeds | 5/5 convergences XOR, dispersion publiée |
| Évaluation CamemBERT limitée à 4 phrases | Jeu de test dédié porté à 20 phrases équilibrées | 20/20 prédictions correctes, F1 macro = 1.000 |
| Apprentissage CamemBERT peu observable | Historique JSON et courbes par epoch | Accuracy de validation de 0.50 à 0.90, losses journalisées |
| Validation et test confondus | 10 phrases de validation et 20 phrases de test final distinctes | Suivi sans consulter le test final pendant les epochs |
| Preuve CamemBERT limitée au corpus fabrique | Expérience sur le dataset réel Allociné | +13 points face au pipeline BoW + régression logistique sur le même test |
| Évaluation RAG limitée à 12 formulations | Jeu porté à 24 questions annotées | Recall@3 = 1.000 |
| Deux sources parfois classées deuxièmes | Retrieval lexical mots + caractères et normalisation NFKD | MRR passe de 0.958 à 1.000 |
| Refus testé sur une seule question | 10 questions hors corpus et métrique équilibrée | Balanced accuracy passe de 0.879 à 1.000 après amélioration lexicale |
| Peu de preuves visuelles | Courbes XOR, métriques RAG et matrice CamemBERT | Figures versionnées et régénérables |
| Checkpoint CamemBERT volumineux sauvegardé inutilement | `save_strategy="no"` | Plus de copie locale de 1.27 Go lors des prochaines exécutions |
| Démonstration limitée au terminal et au README | Interface Streamlit offline | Résultats, figures, RAG local et glossaire réunis dans une application |
| Environnements flottants | Versions directes épinglées et dépendances CI séparées | Installation locale et CI plus prévisibles |
| Logique RAG dupliquée | Moteur `LocalRAG` partage | Terminal, évaluations et Streamlit utilisent le même retrieval |

## Méthodes et définitions

**Stabilité XOR** : cinq entraînements utilisent la même architecture et les
mêmes hyperparamètres. Seule l'initialisation des poids change. La moyenne et
l'écart-type de la loss finale mesurent la sensibilite à cette initialisation.

**Retrieval RAG** : le vectorizer combine des mots et bigrammes avec des
n-grammes de caractères. La normalisation Unicode réduit l'effet des accents,
et les caractères rapprochent notamment `embedding` de `embeddings`. FAISS
classe ensuite les documents par similarité cosinus.

**Refus RAG** : une question est refusée lorsque le meilleur score est inférieur
à `0.16`. Le score valide minimum observé est `0.1912` et le score hors corpus
maximum `0.1523`. La séparation est correcte sur le jeu actuel, mais la marge
reste faible et devra être revalidée si le corpus change.

**CamemBERT** : le modèle pré-entraîné reçoit une nouvelle tête de
classification binaire. Le fine-tuning utilise une seed fixe, un faible taux
d'apprentissage et 20 epochs sur 20 phrases d'entraînement. Le suivi porte sur
10 phrases de validation, puis l'évaluation finale sur 20 autres phrases,
équilibrées entre 10 avis positifs et 10 négatifs. L'accuracy de validation
atteint 0.90 à l'epoch 9 et reste stable ; les losses d'entraînement et de
validation diminuent ensuite sans dégradation visible de la validation.

**Allociné réel** : les deux pipelines utilisent les mêmes 200 avis
d'entraînement et 200 avis de test. Le classifieur CamemBERT est suivi sur 100 avis de
validation distincts. Le pipeline BoW + régression logistique atteint `0.775`
d'accuracy et le classifieur CamemBERT `0.905` ; la
matrice CamemBERT `[[99, 12], [7, 82]]` montre 19 erreurs sur 200 avis.

## Limites assumées

- Les corpus sont petits et fabriques à des fins pédagogiques.
- Les 24 questions RAG couvrent seulement deux formulations par document.
- Les 10 questions hors corpus ne représentent pas toutes les formulations
  adversariales possibles.
- Le seuil `0.16` est calibré sur 34 questions et sa marge de séparation est
  modeste ; il ne doit pas être traité comme universel.
- Le retrieval lexical reste moins robuste aux synonymes sans recouvrement de
  mots ou de caractères qu'un bon modèle d'embeddings sémantiques.
- L'expérience Allociné apporte une preuve réelle, mais 200 avis d'entraînement
  et une seule seed restent insuffisants pour estimer finement la performance.
- Les entraînements Hugging Face sont lents sur CPU et absents de la CI pour
  éviter les téléchargements lourds.
- La génération avec un LLM externe dépend d'une clé API créditée ; les
  évaluations principales restent donc locales et extractives.
- Les scores mesures sur ce dépôt ne doivent pas être présentés comme des
  performances de production.

## Ce qui serait fait en production

1. Construire un corpus versionné plus grand, découpé en passages et accompagné
   de métadonnées de provenance.
2. Faire annoter les questions et sources pertinentes par plusieurs personnes.
3. Comparer le retrieval lexical aux embeddings sémantiques sur le même jeu.
4. Calibrer le seuil de refus sur un jeu de validation distinct du jeu final.
5. Évaluer les réponses générées : faithfulness, pertinence, citations et taux
   d'abstention correct.
6. Évaluer CamemBERT sur un dataset réel avec validation croisée, intervalles de
   confiance et analyse des erreurs par classe.
7. Versionner les configurations et artefacts de modèle dans un registre dédié,
   sans stocker les poids volumineux directement dans Git.

## Commandes principales

```bash
pytest -q
python phase1_fondamentaux/03_experience_seeds_numpy.py --output reports/xor_seed_results.json --save-figure reports/figures/xor_seed_stability.png
python phase3_transformers/src/02_fine_tuning_camembert.py --epochs 20 --metrics-output reports/camembert_metrics.json --history-output reports/camembert_training_history.json --save-confusion-matrix reports/figures/camembert_confusion_matrix.png --save-training-curve reports/figures/camembert_training_curve.png
python phase3_transformers/exercices/02_comparer_bow_camembert_allocine.py --max-train 200 --max-validation 100 --max-test 200 --epochs 3 --metrics-output reports/allocine_model_comparison.json --save-figure reports/figures/allocine_model_comparison.png
python phase4_rag/evaluate_retrieval.py --output reports/rag_retrieval_metrics.json --save-figure reports/figures/rag_retrieval_metrics.png
python phase4_rag/evaluate_refusal.py --output reports/rag_refusal_metrics.json --save-figure reports/figures/rag_refusal_metrics.png
```

## En une phrase

Le projet montre une progression technique complète et exécutable, avec des
résultats mesures, des échecs diagnostiques puis corrigés, des preuves
reproductibles et des limites documentées sans présenter un prototype
pédagogique comme un système de production.
