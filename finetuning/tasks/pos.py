from typing import Dict, Any
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
)
import numpy as np
from .token import TokenClassificationTask


class POSTask(TokenClassificationTask):
    TASK_NAME = "pos"
    MAX_LENGTH = 128
    DATA_ROOT = "pos"
    DATA_FILES = {
        "train": f"{DATA_ROOT}/train.json",
        "validation": f"{DATA_ROOT}/dev.json",
        "test": f"{DATA_ROOT}/test.json",
    }
    DESTAND_FILES = {
        "train": f"{DATA_ROOT}/destand/train.json",
        "validation": f"{DATA_ROOT}/destand/dev.json",
        "test": f"{DATA_ROOT}/destand/test.json",
    }
    text_field: str = "tokens"
    label_field: str = "pos_tags"

    TRAINING_OVERRIDES: Dict[str, Any] = {}

    def build_compute_metrics(self):
        def compute_metrics(p):
            preds, labels = p
            preds = np.argmax(preds, axis=-1)

            flat_preds = []
            flat_labels = []
            for pred_seq, label_seq in zip(preds, labels):
                for pr, lb in zip(pred_seq, label_seq):
                    if lb == -100:
                        continue
                    flat_preds.append(pr)
                    flat_labels.append(lb)

            return {
                "precision": precision_score(
                    flat_labels, flat_preds, average="macro", zero_division=0
                ),
                "recall": recall_score(
                    flat_labels, flat_preds, average="macro", zero_division=0
                ),
                "f1": f1_score(
                    flat_labels, flat_preds, average="macro", zero_division=0
                ),
            }

        return compute_metrics


def build_task() -> POSTask:
    return POSTask()
