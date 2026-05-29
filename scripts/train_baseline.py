from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import json
from pathlib import Path

from datasets import load_from_disk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.pipeline import Pipeline
import joblib

from agentguard.constants import DECISION_LABELS


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TF-IDF + Logistic Regression baseline.")
    parser.add_argument("--dataset-dir", default="data/processed/decision_dataset")
    parser.add_argument("--output-dir", default="outputs/baseline")
    args = parser.parse_args()

    ds = load_from_disk(args.dataset_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=50000, ngram_range=(1, 2))),
        ("clf", LogisticRegression(max_iter=3000, class_weight="balanced")),
    ])
    model.fit(ds["train"]["text"], ds["train"]["label"])
    preds = model.predict(ds["test"]["text"])
    labels = ds["test"]["label"]

    all_label_ids = list(range(len(DECISION_LABELS)))

    metrics = {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(
            labels,
            preds,
            labels=all_label_ids,
            average="macro",
            zero_division=0,
        ),
        "weighted_f1": f1_score(
            labels,
            preds,
            labels=all_label_ids,
            average="weighted",
            zero_division=0,
        ),
    }

    report = classification_report(
        labels,
        preds,
        labels=all_label_ids,
        target_names=DECISION_LABELS,
        zero_division=0,
    )

    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output_dir / "classification_report.txt").write_text(report, encoding="utf-8")
    joblib.dump(model, output_dir / "tfidf_logreg.joblib")

    print(json.dumps(metrics, indent=2))
    print(report)
    print(f"Saved baseline artifacts to {output_dir}")


if __name__ == "__main__":
    main()
