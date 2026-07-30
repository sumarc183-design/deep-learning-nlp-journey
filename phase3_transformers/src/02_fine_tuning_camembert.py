"""
PHASE 3 - Étape 2 : Fine-tuning d'un modèle pré-entraîné (Hugging Face)
==========================================================================

Jusqu'ici (Phase 2), on entraînait TOUT depuis zéro : embeddings compris.
Avec seulement 20 phrases, c'est très limité.

Le fine-tuning change complètement l'approche : on part d'un modèle DÉJÀ
entraîné sur des milliards de mots (ici CamemBERT, un BERT français),
qui a déjà une excellente compréhension de la langue. On ne fait
qu'ADAPTER ce modèle à notre tâche spécifique, avec très peu de données.

C'est LA technique la plus utilisée en entreprise aujourd'hui : quasi
personne ne réentraîne un Transformer depuis zéro (ça coûte des millions
de dollars), on fine-tune plutôt un modèle existant.
"""

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    set_seed,
)
import numpy as np

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "phase2_nlp_classique", "src"))
from dataset import PHRASES, LABELS, PHRASES_TEST, LABELS_TEST

# ============================================================
# 1. CHARGER LE MODÈLE PRÉ-ENTRAÎNÉ ET SON TOKENIZER
# ============================================================
# CamemBERT : un modèle BERT entraîné spécifiquement sur du français
# (Facebook AI / Inria). "distilbert-base-multilingual-cased" serait
# une alternative plus légère et multilingue.
NOM_MODELE = "camembert-base"
SEED = 42

set_seed(SEED)

print(f"Téléchargement du tokenizer et du modèle '{NOM_MODELE}'...")
tokenizer = AutoTokenizer.from_pretrained(NOM_MODELE)
model = AutoModelForSequenceClassification.from_pretrained(NOM_MODELE, num_labels=2)
print("Modèle chargé avec succès.")

# ============================================================
# 2. PRÉPARATION DES DONNÉES
# ============================================================
# Le tokenizer de CamemBERT ne fait pas un simple split() comme en Phase 2 :
# il utilise du "subword tokenization" (SentencePiece), qui découpe même
# les mots inconnus en morceaux plus petits mais reconnaissables.
train_dataset = Dataset.from_dict({"text": PHRASES, "label": LABELS})
test_dataset = Dataset.from_dict({"text": PHRASES_TEST, "label": LABELS_TEST})


def tokenize(batch):
    return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=32)


train_dataset = train_dataset.map(tokenize, batched=True)
test_dataset = test_dataset.map(tokenize, batched=True)

# Exemple de tokenisation pour illustrer le "subword tokenization"
exemple = tokenizer.tokenize("excellent produit je suis ravi")
print(f"\nExemple de tokenisation CamemBERT : {exemple}")

# ============================================================
# 3. CONFIGURATION DE L'ENTRAÎNEMENT (fine-tuning)
# ============================================================
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    accuracy = (predictions == labels).mean()
    return {"accuracy": accuracy}


training_args = TrainingArguments(
    output_dir="./resultats_finetuning",
    num_train_epochs=20,          # la tête de classification est neuve (non pré-entraînée) :
                                    # avec seulement 20 phrases, 5 epochs ne suffisent pas
                                    # pour qu'elle converge (accuracy restait bloquée à 0.5)
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    learning_rate=2e-5,            # taux d'apprentissage BAS : on ne veut pas
                                    # "détruire" ce que le modèle a déjà appris
    eval_strategy="epoch",
    logging_steps=5,
    report_to="none",
    seed=SEED,
    data_seed=SEED,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics,
)

# ============================================================
# 4. FINE-TUNING
# ============================================================
print("\n--- Début du fine-tuning ---")
trainer.train()

# ============================================================
# 5. ÉVALUATION FINALE
# ============================================================
resultats = trainer.evaluate()
print(f"\n--- Résultats finaux ---")
print(resultats)

print("""
--- Points clés ---
1. On n'a quasiment rien codé du modèle lui-même : on a réutilisé un
   Transformer déjà entraîné, et on l'a juste adapté à notre tâche
   (une nouvelle "tête" de classification a été ajoutée par-dessus).
2. Le tokenizer CamemBERT gère automatiquement le découpage en sous-mots,
   le padding, la troncature — tout ce qu'on codait à la main en Phase 2.
3. Le learning_rate très bas (2e-5) est important : trop haut, on
   détruirait les connaissances déjà apprises par le modèle
   ("catastrophic forgetting").
""")
