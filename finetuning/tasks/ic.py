from typing import Dict, Any, List
from .sequence import SequenceClassificationTask


class ICTask(SequenceClassificationTask):
    """
    Intent classification for IC.

    Dataset fields (JSON):
      - text: str
      - label: str (intent)
    """

    TASK_NAME = "ic"

    DATA_FILES = {
        "train": "ic/train.json",
        "validation": "ic/dev.json",
        "test": "ic/test.json",
    }

    DESTAND_FILES = {
        "train": "ic/destand/train_ic.json",
        "validation": "ic/destand/dev_ic.json",
        "test": "ic/destand/test.json",
    }

    TRAINING_OVERRIDES: Dict[str, Any] = {
        # e.g. "num_train_epochs": 5,
    }

    def __init__(self, text_field: str = "text", label_field: str = "label"):
        super().__init__()
        self.text_field = text_field
        self.label_field = label_field
        self.label_list: List[str] = []
        self.label2id: Dict[str, int] = {}
        self.metric_average = "macro"

    def preprocess(self, examples, tokenizer):
        texts = examples[self.text_field]
        raw_labels = examples[self.label_field]

        labels = []
        for v in raw_labels:
            if v not in self.label2id:
                raise ValueError(f"Unseen intent label: {v!r}")
            labels.append(self.label2id[v])

        tokenized = tokenizer(texts, truncation=True)
        tokenized["labels"] = labels
        return tokenized


def build_task() -> ICTask:
    return ICTask()
