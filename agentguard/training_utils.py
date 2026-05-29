from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from transformers import TrainingArguments


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def build_training_args(config: Dict[str, Any], report_to: str = "none") -> TrainingArguments:
    kwargs: Dict[str, Any] = {
        "output_dir": config["output_dir"],
        "learning_rate": float(config["learning_rate"]),
        "per_device_train_batch_size": int(config["train_batch_size"]),
        "per_device_eval_batch_size": int(config["eval_batch_size"]),
        "num_train_epochs": float(config["num_train_epochs"]),
        "weight_decay": float(config["weight_decay"]),
        "warmup_ratio": float(config["warmup_ratio"]),
        "seed": int(config["seed"]),
        "logging_steps": int(config["logging_steps"]),
        "save_strategy": config.get("save_strategy", "epoch"),
        "load_best_model_at_end": bool(config.get("load_best_model_at_end", True)),
        "metric_for_best_model": config.get("metric_for_best_model", "macro_f1"),
        "greater_is_better": bool(config.get("greater_is_better", True)),
        "report_to": report_to,
        "save_total_limit": 2,
    }
    sig = inspect.signature(TrainingArguments.__init__)
    if "eval_strategy" in sig.parameters:
        kwargs["eval_strategy"] = config.get("eval_strategy", "epoch")
    else:
        kwargs["evaluation_strategy"] = config.get("eval_strategy", "epoch")
    return TrainingArguments(**kwargs)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / exps.sum(axis=-1, keepdims=True)


def sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-logits))


def compute_decision_metrics(eval_pred: Any) -> Dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )
    weighted_f1 = f1_score(labels, preds, average="weighted", zero_division=0)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "weighted_f1": float(weighted_f1),
    }


def compute_risk_metrics(eval_pred: Any, threshold: float = 0.50) -> Dict[str, float]:
    logits, labels = eval_pred
    probabilities = sigmoid(np.asarray(logits))
    preds = (probabilities >= threshold).astype(int)
    labels = np.asarray(labels).astype(int)
    micro_f1 = f1_score(labels, preds, average="micro", zero_division=0)
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    return {
        "micro_f1": float(micro_f1),
        "macro_f1": float(macro_f1),
    }
