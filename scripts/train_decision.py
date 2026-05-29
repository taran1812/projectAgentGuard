from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
from pathlib import Path

from datasets import load_from_disk
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
)

from agentguard.constants import DECISION_LABELS, ID_TO_DECISION, DECISION_TO_ID
from agentguard.training_utils import build_training_args, compute_decision_metrics, load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AgentGuard decision classifier.")
    parser.add_argument("--config", default="configs/train_decision.yaml")
    parser.add_argument("--dataset-dir", default="data/processed/decision_dataset")
    args = parser.parse_args()

    config = load_yaml(args.config)
    ds = load_from_disk(args.dataset_dir)
    ds = ds.rename_column("label", "labels")

    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=int(config["max_length"]))

    removable = [c for c in ds["train"].column_names if c not in {"labels"}]
    tokenized = ds.map(tokenize, batched=True, remove_columns=removable)

    model = AutoModelForSequenceClassification.from_pretrained(
        config["model_name"],
        num_labels=len(DECISION_LABELS),
        id2label=ID_TO_DECISION,
        label2id=DECISION_TO_ID,
    )

    training_args = build_training_args(config)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_decision_metrics,
    )

    trainer.train()
    metrics = trainer.evaluate(tokenized["test"], metric_key_prefix="test")
    print(metrics)

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    trainer.log_metrics("test", metrics)
    trainer.save_metrics("test", metrics)
    trainer.save_state()
    print(f"Saved decision model to {output_dir}")


if __name__ == "__main__":
    main()
