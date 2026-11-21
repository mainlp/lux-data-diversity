from typing import Dict, Any
from .sequence import SequenceClassificationTask


class TCTask(SequenceClassificationTask):
    """
    Topic classification.

    Expects:
      text: str
      category_name: str ∈ {sports, culture, business, technology, animals}
    """

    TASK_NAME = "tc"

    DATA_FILES = {
        "train": "tc/train.json",
        "validation": "tc/dev.json",
        "test": "tc/test.json",
    }

    DESTAND_FILES = {
        "test": "tc/destand/test.json",
    }

    TRAINING_OVERRIDES: Dict[str, Any] = {}

    def __init__(
        self,
        text_field="text",
        label_field="category_name",
    ):
        super().__init__()
        self.text_field = text_field
        self.label_field = label_field
        self.label_list = ["sports", "culture", "business", "technology", "animals"]
        self.label2id = {lbl: i for i, lbl in enumerate(self.label_list)}
        self.metric_average = "macro"
        self.num_labels = len(self.label_list)

    def preprocess(self, examples, tokenizer):
        labels = []
        for v in examples[self.label_field]:
            if v not in self.label2id:
                raise ValueError(f"Unknown label: {v}")
            labels.append(self.label2id[v])
        tokenized = tokenizer(
            examples[self.text_field], truncation=True, max_length=512, padding=False
        )
        tokenized["labels"] = labels
        return tokenized


def build_task():
    return TCTask()
