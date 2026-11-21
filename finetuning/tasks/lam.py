from typing import Dict, Any, List
from .sequence import SequenceClassificationTask


class LACMTask(SequenceClassificationTask):
    """
    Linguistic acceptability (multiclass).

    Expects JSON with:
      - "text": str
      - "label": str in {"verb", "adj", "syntax", "ortho", "correct"}
    """

    TASK_NAME = "lacm"

    DATA_FILES = {
        "train": "la/multi/train.json",
        "validation": "la/multi/dev.json",
        "test": "la/multi/test.json",
    }

    # Optional training overrides for this task (otherwise global settings are used)
    TRAINING_OVERRIDES: Dict[str, Any] = {
        "learning_rate": 1e-05,
    }

    def __init__(
        self,
        text_field: str = "text",
        label_field: str = "label",
    ):
        super().__init__()
        self.text_field = text_field
        self.label_field = label_field
        self.label_list: List[str] = ["verb", "adj", "syntax", "ortho", "correct"]
        self.label2id: Dict[str, int] = {
            lbl: i for i, lbl in enumerate(self.label_list)
        }
        self.use_class_weights = True
        self.num_labels = len(self.label_list)
        self.metric_average = "macro"

    def preprocess(self, examples, tokenizer):
        labels = []
        for v in examples[self.label_field]:
            if v not in self.label2id:
                raise ValueError(f"Unexpected label value in LACM: {repr(v)}")
            labels.append(self.label2id[v])
        tokenized = tokenizer(examples[self.text_field], truncation=True)
        tokenized["labels"] = labels
        return tokenized


def build_task() -> LACMTask:
    return LACMTask()
