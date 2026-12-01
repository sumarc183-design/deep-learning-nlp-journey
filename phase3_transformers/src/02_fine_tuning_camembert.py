"""
PHASE 3 - Step 2: Fine-tuning a pre-trained model (Hugging Face)
==========================================================================

Until now (Phase 2), we trained EVERYTHING from scratch, embeddings included.
With only 20 sentences, this is very limited.

Fine-tuning changes the approach completely: we start from a model ALREADY
trained on billions of words (here CamemBERT, a French BERT), which already
has an excellent understanding of the language. We only ADAPT this model to
our specific task, with very little data.

It is THE most widely used technique in industry today: almost nobody
retrains a Transformer from scratch (it costs millions of dollars); an
existing model is fine-tuned instead.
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


parser = argparse.ArgumentParser(description="Fine-tunes CamemBERT and evaluates its predictions.")
parser.add_argument("--epochs", type=int, default=20)
parser.add_argument("--output-dir", type=Path, default=Path("resultats_finetuning"))
parser.add_argument("--metrics-output", type=Path)
parser.add_argument("--save-confusion-matrix", type=Path)
parser.add_argument("--history-output", type=Path)
parser.add_argument("--save-training-curve", type=Path)
args = parser.parse_args()

# ============================================================
# 1. LOAD THE PRE-TRAINED MODEL AND ITS TOKENIZER
# ============================================================
# CamemBERT: a BERT model trained specifically on French
# (Facebook AI / Inria). "distilbert-base-multilingual-cased" would be
# a lighter, multilingual alternative.
NOM_MODELE = "camembert-base"
SEED = 42

set_seed(SEED)

print(f"Downloading the tokenizer and the model '{NOM_MODELE}'...")
tokenizer = AutoTokenizer.from_pretrained(NOM_MODELE)
model = AutoModelForSequenceClassification.from_pretrained(NOM_MODELE, num_labels=2)
print("Model loaded successfully.")

# ============================================================
# 2. DATA PREPARATION
# ============================================================
# The SentencePiece tokenizer that comes with the CamemBERT checkpoint does not just split():
# it uses "subword tokenization" (SentencePiece), which splits even
# unknown words into smaller but recognisable pieces.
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

# Tokenisation example to illustrate "subword tokenization"
exemple = tokenizer.tokenize("excellent produit je suis ravi")
print(f"\nCamemBERT tokenisation example: {exemple}")

# ============================================================
# 3. TRAINING CONFIGURATION (fine-tuning)
# ============================================================
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    accuracy = (predictions == labels).mean()
    return {"accuracy": accuracy}


training_args = TrainingArguments(
    output_dir=str(args.output_dir),
    num_train_epochs=args.epochs,  # the classification head is new (not pre-trained):
                                    # with only 20 sentences, 5 epochs are not enough
                                    # for it to converge (accuracy stayed stuck at 0.5)
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    learning_rate=2e-5,            # LOW learning rate: we do not want to
                                    # "destroy" what the model has already learnt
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
print("\n--- Fine-tuning start ---")
trainer.train()

# ============================================================
# 5. FINAL EVALUATION
# ============================================================
validation_results = trainer.evaluate()
print(f"\n--- Final results ---")
print(validation_results)
print("Validation set tracked during training")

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

print("\n--- Confusion matrix ---")
print("Final test set, separate from validation")
print("Rows = true classes, columns = predicted classes")
print("Class order: 0=negative, 1=positive")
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
    print(f"Metrics written to: {args.metrics_output}")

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
    print(f"History written to: {args.history_output}")

if args.save_training_curve:
    save_training_curve(
        training_history,
        args.save_training_curve,
        model_name=NOM_MODELE,
        seed=SEED,
    )
    print(f"Learning curve saved to: {args.save_training_curve}")

if args.save_confusion_matrix:
    import matplotlib.pyplot as plt

    args.save_confusion_matrix.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, int(matrix.max())))
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks([0, 1], labels=["Negative", "Positive"])
    ax.set_yticks([0, 1], labels=["Negative", "Positive"])
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    for row in range(2):
        for column in range(2):
            value = matrix[row, column]
            color = "white" if value > matrix.max() / 2 else "#111827"
            ax.text(column, row, str(value), ha="center", va="center", color=color, fontsize=18)
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    left = ax.get_position().x0
    fig.suptitle(
        "Confusion matrix - CamemBERT",
        x=left,
        y=0.97,
        ha="left",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        left,
        0.89,
        f"Teaching set: {len(PHRASES_TEST_CAMEMBERT)} test sentences, seed {SEED}",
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
    print(f"Matrix saved to: {args.save_confusion_matrix}")

print("""
--- Key points ---
1. We coded almost nothing of the model itself: we reused an already
   trained Transformer, and only adapted it to our task
   (a new classification "head" was added on top).
2. The SentencePiece tokenizer that comes with CamemBERT handles subword
   splitting, padding, truncation - everything we coded by hand in Phase 2.
3. The very low learning_rate (2e-5) matters: too high, and we would
   destroy the knowledge the model has already learnt
   ("catastrophic forgetting").
""")
