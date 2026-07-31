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

import argparse
import json
import os
from pathlib import Path
import sys

from datasets import Dataset
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    set_seed,
)

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "phase2_nlp_classique", "src"))
from dataset import (
    PHRASES,
    LABELS,
    PHRASES_VALIDATION_CAMEMBERT,
    LABELS_VALIDATION_CAMEMBERT,
    PHRASES_TEST_CAMEMBERT,
    LABELS_TEST_CAMEMBERT,
)
from training_history import extract_training_history, save_training_curve


parser = argparse.ArgumentParser(description="Fine-tune CamemBERT et evalue ses predictions.")
parser.add_argument("--epochs", type=int, default=20)
parser.add_argument("--output-dir", type=Path, default=Path("resultats_finetuning"))
parser.add_argument("--metrics-output", type=Path)
parser.add_argument("--save-confusion-matrix", type=Path)
parser.add_argument("--history-output", type=Path)
parser.add_argument("--save-training-curve", type=Path)
args = parser.parse_args()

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
# Le tokenizer SentencePiece associe au checkpoint CamemBERT ne fait pas un simple split() :
# il utilise du "subword tokenization" (SentencePiece), qui découpe même
# les mots inconnus en morceaux plus petits mais reconnaissables.
train_dataset = Dataset.from_dict({"text": PHRASES, "label": LABELS})
validation_dataset = Dataset.from_dict({
    "text": PHRASES_VALIDATION_CAMEMBERT,
    "label": LABELS_VALIDATION_CAMEMBERT,
})
test_dataset = Dataset.from_dict({
    "text": PHRASES_TEST_CAMEMBERT,
    "label": LABELS_TEST_CAMEMBERT,
})


def tokenize(batch):
    return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=32)


train_dataset = train_dataset.map(tokenize, batched=True)
validation_dataset = validation_dataset.map(tokenize, batched=True)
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
    output_dir=str(args.output_dir),
    num_train_epochs=args.epochs,  # la tête de classification est neuve (non pré-entraînée) :
                                    # avec seulement 20 phrases, 5 epochs ne suffisent pas
                                    # pour qu'elle converge (accuracy restait bloquée à 0.5)
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    learning_rate=2e-5,            # taux d'apprentissage BAS : on ne veut pas
                                    # "détruire" ce que le modèle a déjà appris
    eval_strategy="epoch",
    save_strategy="no",
    logging_steps=5,
    report_to="none",
    seed=SEED,
    data_seed=SEED,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=validation_dataset,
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
validation_results = trainer.evaluate()
print(f"\n--- Résultats finaux ---")
print(validation_results)
print("Jeu de validation suivi pendant l'entrainement")

prediction_output = trainer.predict(test_dataset, metric_key_prefix="test")
predictions = np.argmax(prediction_output.predictions, axis=-1)
training_history = extract_training_history(trainer.state.log_history)
matrix = confusion_matrix(LABELS_TEST_CAMEMBERT, predictions, labels=[0, 1])
precision, recall, f1, _ = precision_recall_fscore_support(
    LABELS_TEST_CAMEMBERT,
    predictions,
    average="macro",
    zero_division=0,
)

print("\n--- Matrice de confusion ---")
print("Jeu de test final, distinct de la validation")
print("Lignes = vraies classes, colonnes = classes predites")
print("Ordre des classes : 0=negatif, 1=positif")
print(matrix)
print(f"Accuracy        : {prediction_output.metrics['test_accuracy']:.3f}")
print(f"Precision macro : {precision:.3f}")
print(f"Recall macro    : {recall:.3f}")
print(f"F1 macro        : {f1:.3f}")

metrics_payload = {
    "configuration": {
        "model": NOM_MODELE,
        "epochs": args.epochs,
        "seed": SEED,
        "train_size": len(PHRASES),
        "validation_size": len(PHRASES_VALIDATION_CAMEMBERT),
        "test_size": len(PHRASES_TEST_CAMEMBERT),
    },
    "validation_metrics": {
        "loss": round(float(validation_results["eval_loss"]), 4),
        "accuracy": round(float(validation_results["eval_accuracy"]), 4),
    },
    "metrics": {
        "accuracy": round(float(prediction_output.metrics["test_accuracy"]), 4),
        "precision_macro": round(float(precision), 4),
        "recall_macro": round(float(recall), 4),
        "f1_macro": round(float(f1), 4),
    },
    "confusion_matrix": matrix.tolist(),
    "label_order": ["negatif", "positif"],
    "training_history": training_history,
    "predictions": [
        {
            "text": text,
            "expected_label": int(expected),
            "predicted_label": int(predicted),
        }
        for text, expected, predicted in zip(
            PHRASES_TEST_CAMEMBERT,
            LABELS_TEST_CAMEMBERT,
            predictions,
        )
    ],
}

if args.metrics_output:
    args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_output.write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Metriques ecrites dans : {args.metrics_output}")

if args.history_output:
    args.history_output.parent.mkdir(parents=True, exist_ok=True)
    history_payload = {
        "configuration": metrics_payload["configuration"],
        "history": training_history,
    }
    args.history_output.write_text(
        json.dumps(history_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Historique ecrit dans : {args.history_output}")

if args.save_training_curve:
    save_training_curve(
        training_history,
        args.save_training_curve,
        model_name=NOM_MODELE,
        seed=SEED,
    )
    print(f"Courbe d'apprentissage enregistree dans : {args.save_training_curve}")

if args.save_confusion_matrix:
    import matplotlib.pyplot as plt

    args.save_confusion_matrix.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, int(matrix.max())))
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks([0, 1], labels=["Negatif", "Positif"])
    ax.set_yticks([0, 1], labels=["Negatif", "Positif"])
    ax.set_xlabel("Classe predite")
    ax.set_ylabel("Classe reelle")
    for row in range(2):
        for column in range(2):
            value = matrix[row, column]
            color = "white" if value > matrix.max() / 2 else "#111827"
            ax.text(column, row, str(value), ha="center", va="center", color=color, fontsize=18)
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    left = ax.get_position().x0
    fig.suptitle(
        "Matrice de confusion - CamemBERT",
        x=left,
        y=0.97,
        ha="left",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        left,
        0.89,
        f"Jeu pedagogique : {len(PHRASES_TEST_CAMEMBERT)} phrases de test, seed {SEED}",
        color="#4B5563",
        fontsize=10,
    )
    fig.savefig(
        args.save_confusion_matrix,
        dpi=160,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)
    print(f"Matrice enregistree dans : {args.save_confusion_matrix}")

print("""
--- Points clés ---
1. On n'a quasiment rien codé du modèle lui-même : on a réutilisé un
   Transformer déjà entraîné, et on l'a juste adapté à notre tâche
   (une nouvelle "tête" de classification a été ajoutée par-dessus).
2. Le tokenizer SentencePiece associe a CamemBERT gere le decoupage en sous-mots,
   le padding, la troncature — tout ce qu'on codait à la main en Phase 2.
3. Le learning_rate très bas (2e-5) est important : trop haut, on
   détruirait les connaissances déjà apprises par le modèle
   ("catastrophic forgetting").
""")
