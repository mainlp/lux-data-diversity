from typing import Dict, Any, List
from .sequence import SequenceClassificationTask


class SIDTask(SequenceClassificationTask):
    """
    Intent classification for SID (cross-lingual: trained on German projected
    data, validated/tested on Luxembourgish).

    Dataset fields (JSON):
      - text: str
      - label: str (intent)
    """

    TASK_NAME = "sid"
    DATA_FILES = {
        "train": "sid/de.projectedTrain.json",
        "validation": "sid/lb.valid.json",
        "test": "sid/lb.test.json",
    }
    DESTAND_FILES = {
        "test": "sid/destand/lb.test.json",
    }

    TRAINING_OVERRIDES: Dict[str, Any] = {}

    def __init__(self, text_field: str = "text", label_field: str = "label"):
        super().__init__()
        self.text_field = text_field
        self.label_field = label_field
        self.label_list: List[str] = []
        self.label2id: Dict[str, int] = {}
        self.metric_average = "macro"

    def preprocess(self, examples, tokenizer):
        labels = []
        for v in examples[self.label_field]:
            if v not in self.label2id:
                raise ValueError(f"Unseen intent label: {v!r}")
            labels.append(self.label2id[v])
        tokenized = tokenizer(examples[self.text_field], truncation=True)
        tokenized["labels"] = labels
        return tokenized


def build_task() -> SIDTask:
    return SIDTask()
