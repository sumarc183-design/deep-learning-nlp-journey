# Synthese finale - Deep Learning NLP Journey

Ce document resume en une lecture ce que le projet demontre, les ameliorations
apportees, les preuves mesurees, les limites actuelles et les prochaines etapes.
Les choix techniques detailles restent dans `docs/decisions.md` et les limites
par phase dans `docs/limitations.md`.

## Resume technique

Le projet fournit un parcours executable allant d'un reseau NumPy code a la
main jusqu'a CamemBERT et a un RAG local TF-IDF + FAISS. Les experiences
offline sont reproductibles sans cle API et couvertes par une suite de tests. Le
retrieval retrouve la bonne source au premier rang sur 24 questions annotees.
Au seuil lexical `0.16`, les 24 questions connues sont acceptees et les 10
questions hors corpus sont refusees.

Ces resultats valident le fonctionnement du projet sur son corpus pedagogique.
Ils ne prouvent pas une performance de production ni une generalisation a des
donnees reelles de grande taille.

## Resultats valides

| Composant | Mesure | Resultat | Perimetre |
|---|---|---:|---|
| Tests offline | Suite pytest | 32 tests passes | Sans modele ou dataset a telecharger |
| Reseau XOR | Convergences | 5/5 | Seeds 1, 7, 21, 42, 99 |
| Reseau XOR | Loss finale | 0.001980 +/- 0.000400 | Moyenne et ecart-type sur 5 seeds |
| CamemBERT | Accuracy validation | 0.900 | 10 phrases distinctes de l'entrainement et du test final |
| CamemBERT | Accuracy / F1 macro test | 1.000 / 1.000 | 20 phrases de test final, matrice `[[10, 0], [0, 10]]` |
| Allocine - pipeline BoW + regression logistique | Accuracy / F1 macro | 0.775 / 0.772 | 200 train, 200 test final |
| Allocine - classifieur CamemBERT fine-tune | Accuracy / F1 macro | 0.905 / 0.904 | 200 train, 100 validation, 200 test final |
| Retrieval RAG | Precision@3 | 0.333 | Une source pertinente sur 3 resultats |
| Retrieval RAG | Recall@3 / MRR | 1.000 / 1.000 | 24 questions, bonne source toujours premiere |
| Refus RAG | Acceptation valide | 1.000 | 24 questions connues |
| Refus RAG | Refus hors corpus | 1.000 | 10 questions hors corpus |
| Refus RAG | Balanced accuracy | 1.000 | Seuil lexical 0.16 |

La Precision@3 de `0.333` est mecanique : chaque question possede une seule
source pertinente attendue et le moteur retourne trois documents. Recall@3 et
MRR sont donc plus informatifs pour juger respectivement la couverture et le
classement.

## Ameliorations apportees

| Probleme initial | Amelioration | Preuve obtenue |
|---|---|---|
| Commandes surtout Windows | Chemins `/` et equivalents PowerShell/Bash/zsh | Catalogue de commandes multiplateforme |
| CI sans verification des figures | Installation de Matplotlib et generation reelle de PNG en test | Courbes XOR et figures RAG couvertes en CI |
| Resultats lies a une seule initialisation | Seeds explicites et experience sur 5 seeds | 5/5 convergences XOR, dispersion publiee |
| Evaluation CamemBERT limitee a 4 phrases | Jeu de test dedie porte a 20 phrases equilibrees | 20/20 predictions correctes, F1 macro = 1.000 |
| Apprentissage CamemBERT peu observable | Historique JSON et courbes par epoch | Accuracy de validation de 0.50 a 0.90, losses journalisees |
| Validation et test confondus | 10 phrases de validation et 20 phrases de test final distinctes | Suivi sans consulter le test final pendant les epochs |
| Preuve CamemBERT limitee au corpus fabrique | Experience sur le dataset reel Allocine | +13 points face au pipeline BoW + regression logistique sur le meme test |
| Evaluation RAG limitee a 12 formulations | Jeu porte a 24 questions annotees | Recall@3 = 1.000 |
| Deux sources parfois classees deuxiemes | Retrieval lexical mots + caracteres et normalisation NFKD | MRR passe de 0.958 a 1.000 |
| Refus teste sur une seule question | 10 questions hors corpus et metrique equilibree | Balanced accuracy passe de 0.879 a 1.000 apres amelioration lexicale |
| Peu de preuves visuelles | Courbes XOR, metriques RAG et matrice CamemBERT | Figures versionnees et regenerables |
| Checkpoint CamemBERT volumineux sauvegarde inutilement | `save_strategy="no"` | Plus de copie locale de 1.27 Go lors des prochaines executions |
| Demonstration limitee au terminal et au README | Interface Streamlit offline | Resultats, figures, RAG local et glossaire reunis dans une application |
| Environnements flottants | Versions directes epinglees et dependances CI separees | Installation locale et CI plus previsibles |
| Logique RAG dupliquee | Moteur `LocalRAG` partage | Terminal, evaluations et Streamlit utilisent le meme retrieval |

## Methodes et definitions

**Stabilite XOR** : cinq entrainements utilisent la meme architecture et les
memes hyperparametres. Seule l'initialisation des poids change. La moyenne et
l'ecart-type de la loss finale mesurent la sensibilite a cette initialisation.

**Retrieval RAG** : le vectorizer combine des mots et bigrammes avec des
n-grammes de caracteres. La normalisation Unicode reduit l'effet des accents,
et les caracteres rapprochent notamment `embedding` de `embeddings`. FAISS
classe ensuite les documents par similarite cosinus.

**Refus RAG** : une question est refusee lorsque le meilleur score est inferieur
a `0.16`. Le score valide minimum observe est `0.1912` et le score hors corpus
maximum `0.1523`. La separation est correcte sur le jeu actuel, mais la marge
reste faible et devra etre revalidee si le corpus change.

**CamemBERT** : le modele pre-entraine recoit une nouvelle tete de
classification binaire. Le fine-tuning utilise une seed fixe, un faible taux
d'apprentissage et 20 epochs sur 20 phrases d'entrainement. Le suivi porte sur
10 phrases de validation, puis l'evaluation finale sur 20 autres phrases,
equilibrees entre 10 avis positifs et 10 negatifs. L'accuracy de validation
atteint 0.90 a l'epoch 9 et reste stable ; les losses d'entrainement et de
validation diminuent ensuite sans degradation visible de la validation.

**Allocine reel** : les deux pipelines utilisent les memes 200 avis
d'entrainement et 200 avis de test. Le classifieur CamemBERT est suivi sur 100 avis de
validation distincts. Le pipeline BoW + regression logistique atteint `0.775`
d'accuracy et le classifieur CamemBERT `0.905` ; la
matrice CamemBERT `[[99, 12], [7, 82]]` montre 19 erreurs sur 200 avis.

## Limites assumees

- Les corpus sont petits et fabriques a des fins pedagogiques.
- Les 24 questions RAG couvrent seulement deux formulations par document.
- Les 10 questions hors corpus ne representent pas toutes les formulations
  adversariales possibles.
- Le seuil `0.16` est calibre sur 34 questions et sa marge de separation est
  modeste ; il ne doit pas etre traite comme universel.
- Le retrieval lexical reste moins robuste aux synonymes sans recouvrement de
  mots ou de caracteres qu'un bon modele d'embeddings semantiques.
- L'experience Allocine apporte une preuve reelle, mais 200 avis d'entrainement
  et une seule seed restent insuffisants pour estimer finement la performance.
- Les entrainements Hugging Face sont lents sur CPU et absents de la CI pour
  eviter les telechargements lourds.
- La generation avec un LLM externe depend d'une cle API creditee ; les
  evaluations principales restent donc locales et extractives.
- Les scores mesures sur ce depot ne doivent pas etre presentes comme des
  performances de production.

## Ce qui serait fait en production

1. Construire un corpus versionne plus grand, decoupe en passages et accompagne
   de metadonnees de provenance.
2. Faire annoter les questions et sources pertinentes par plusieurs personnes.
3. Comparer le retrieval lexical aux embeddings semantiques sur le meme jeu.
4. Calibrer le seuil de refus sur un jeu de validation distinct du jeu final.
5. Evaluer les reponses generees : faithfulness, pertinence, citations et taux
   d'abstention correct.
6. Evaluer CamemBERT sur un dataset reel avec validation croisee, intervalles de
   confiance et analyse des erreurs par classe.
7. Versionner les configurations et artefacts de modele dans un registre dedie,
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

Le projet montre une progression technique complete et executable, avec des
resultats mesures, des echecs diagnostiques puis corriges, des preuves
reproductibles et des limites documentees sans presenter un prototype
pedagogique comme un systeme de production.
