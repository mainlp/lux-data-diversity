from typing import Dict, Any, List
from .sequence import SequenceClassificationTask


class SATask(SequenceClassificationTask):
    """
    Sentiment analysis (3-way).

    Expects JSON with:
      - "sentence": str
      - "label": str in {"positive", "neutral", "negative"}
    """

    TASK_NAME = "sa"

    DATA_FILES = {
        "train": "sa/train.json",
        "validation": "sa/dev.json",
        "test": "sa/test.json",
    }

    DESTAND_FILES = {
        "test": "sa/destand/test.json",
    }

    TRAINING_OVERRIDES: Dict[str, Any] = {
        "learning_rate": 1e-05,
    }

    def __init__(
        self,
        text_field: str = "sentence",
        label_field: str = "label",
    ):
        super().__init__()
        self.text_field = text_field
        self.label_field = label_field
        self.label_list: List[str] = ["positive", "neutral", "negative"]
        self.label2id: Dict[str, int] = {
            lbl: i for i, lbl in enumerate(self.label_list)
        }
        self.use_class_weights = True
        self.num_labels = len(self.label_list)
        self.metric_average = "macro"

    def preprocess(self, examples, tokenizer):
        mapping = {
            "positive": 0,
            "pos": 0,
            "neutral": 1,
            "neu": 1,
            "negative": 2,
            "neg": 2,
        }
        labels = []
        for v in examples[self.label_field]:
            s = v.strip().lower()
            if s not in mapping:
                raise ValueError(f"Unexpected SA label: {repr(v)}")
            labels.append(mapping[s])
        tokenized = tokenizer(
            examples[self.text_field], truncation=True, max_length=512, padding=False
        )
        tokenized["labels"] = labels
        return tokenized


def build_task() -> SATask:
    return SATask()
