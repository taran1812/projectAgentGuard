from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from datasets import load_from_disk
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments

from agentguard.constants import DECISION_LABELS


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the trained AgentGuard decision model.")
    parser.add_argument("--model-dir", default="outputs/models/decision_model")
    parser.add_argument("--dataset-dir", default="data/processed/decision_dataset")
    parser.add_argument("--output-dir", default="outputs/evaluation/decision")
    parser.add_argument("--max-length", type=int, default=384)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ds = load_from_disk(args.dataset_dir)["test"].rename_column("label", "labels")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=args.max_length)

    remove_columns = [c for c in ds.column_names if c not in {"labels"}]
    tokenized = ds.map(tokenize, batched=True, remove_columns=remove_columns)

    trainer = Trainer(
        model=model,
        args=TrainingArguments(output_dir=str(output_dir / "tmp"), report_to="none"),
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    )
    prediction = trainer.predict(tokenized)
    logits = prediction.predictions
    labels = prediction.label_ids
    preds = np.argmax(logits, axis=-1)

    metrics = {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(labels, preds, average="weighted", zero_division=0)),
    }
    report = classification_report(labels, preds, target_names=DECISION_LABELS, zero_division=0)
    cm = confusion_matrix(labels, preds, labels=list(range(len(DECISION_LABELS))))

    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output_dir / "classification_report.txt").write_text(report, encoding="utf-8")
    (output_dir / "confusion_matrix.json").write_text(json.dumps(cm.tolist(), indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm)
    ax.figure.colorbar(im, ax=ax)
    ax.set_xticks(range(len(DECISION_LABELS)), labels=DECISION_LABELS, rotation=35, ha="right")
    ax.set_yticks(range(len(DECISION_LABELS)), labels=DECISION_LABELS)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("AgentGuard Decision Model Confusion Matrix")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=180)
    plt.close(fig)

    print(json.dumps(metrics, indent=2))
    print(report)
    print(f"Saved evaluation artifacts to {output_dir}")


if __name__ == "__main__":
    main()
