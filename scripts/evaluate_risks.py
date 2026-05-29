from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import json
from pathlib import Path

import numpy as np
from datasets import load_from_disk
from sklearn.metrics import classification_report, f1_score, precision_recall_fscore_support
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments

from agentguard.constants import RISK_LABELS
from agentguard.training_utils import sigmoid


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the trained AgentGuard risk model.")
    parser.add_argument("--model-dir", default="outputs/models/risk_model")
    parser.add_argument("--dataset-dir", default="data/processed/risk_dataset")
    parser.add_argument("--output-dir", default="outputs/evaluation/risks")
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--max-length", type=int, default=384)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ds = load_from_disk(args.dataset_dir)["test"]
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
    labels = np.asarray(prediction.label_ids).astype(int)
    probs = sigmoid(np.asarray(logits))
    preds = (probs >= args.threshold).astype(int)

    micro_f1 = f1_score(labels, preds, average="micro", zero_division=0)
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, preds, average=None, zero_division=0
    )
    per_label = []
    for idx, label in enumerate(RISK_LABELS):
        per_label.append(
            {
                "label": label,
                "precision": float(precision[idx]),
                "recall": float(recall[idx]),
                "f1": float(f1[idx]),
                "support": int(support[idx]),
            }
        )

    metrics = {
        "threshold": args.threshold,
        "micro_f1": float(micro_f1),
        "macro_f1": float(macro_f1),
        "per_label": per_label,
    }
    report = classification_report(labels, preds, target_names=RISK_LABELS, zero_division=0)

    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output_dir / "classification_report.txt").write_text(report, encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(report)
    print(f"Saved evaluation artifacts to {output_dir}")


if __name__ == "__main__":
    main()
