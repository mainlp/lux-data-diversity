from typing import Dict, Any, List
import pandas as pd
from datasets import DatasetDict
from sklearn.metrics import classification_report as sk_classification_report

from .sequence import SequenceClassificationTask


class RTETask(SequenceClassificationTask):
    """
    Recognising Textual Entailment (binary).

    Expects TSV with:
      - sentence1: str
      - sentence2: str
      - label: 0 or 1 (0 = not entailed, 1 = entailed)
    """

    TASK_NAME = "rte"

    DATA_FILES = {
        "train": "rte/train.tsv",
        "validation": "rte/dev.tsv",
        "test": "rte/test.tsv",
    }
    DESTAND_FILES = {
        "test": "rte/destand/test.tsv",
    }
    TRAINING_OVERRIDES: Dict[str, Any] = {
        # e.g. "num_train_epochs": 4,
    }

    def __init__(
        self,
        sent1_field: str = "sentence1",
        sent2_field: str = "sentence2",
        label_field: str = "label",
    ):
        super().__init__()
        self.sent1_field = sent1_field
        self.sent2_field = sent2_field
        self.label_field = label_field

        # 0 -> not_entailed, 1 -> entailed
        self.label_list: List[str] = ["not_entailed", "entailed"]
        self.label2id: Dict[str, int] = {
            "not_entailed": 0,
            "entailed": 1,
        }
        self.metric_average = "binary"
        self.num_labels = len(self.label_list)

    @property
    def required_fields(self) -> List[str]:
        return [self.sent1_field, self.sent2_field, self.label_field]

    def _read_split(self, path: str):
        df = pd.read_csv(path, sep="\t")
        for col in self.required_fields:
            if col not in df.columns:
                raise ValueError(f"Required column '{col}' missing in {path}")
        return df[self.required_fields].to_dict(orient="records")

    def _setup_labels_impl(self, raw_datasets: DatasetDict):
        labels = set(raw_datasets["train"][self.label_field])
        bad = {l for l in labels if l not in (0, 1)}
        if bad:
            raise ValueError(f"Unexpected labels in RTE data: {bad}")

    def preprocess(self, examples, tokenizer):
        def to_int_label(v):
            if isinstance(v, bool):
                return 1 if v else 0
            if isinstance(v, (int, float)):
                return 1 if int(v) == 1 else 0
            if isinstance(v, str):
                s = v.strip().lower()
                if s in ("1", "true", "entailed", "yes", "y"):
                    return 1
                if s in ("0", "false", "not_entailed", "no", "n"):
                    return 0
            raise ValueError(f"Unexpected label value in RTE: {repr(v)}")

        labels = [to_int_label(v) for v in examples[self.label_field]]
        tokenized = tokenizer(
            examples[self.sent1_field], examples[self.sent2_field], truncation=True
        )
        tokenized["labels"] = labels
        return tokenized


def build_task() -> RTETask:
    return RTETask()


classification_report = sk_classification_report
