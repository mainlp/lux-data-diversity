from typing import Dict, Any, List
from .token import TokenClassificationTask


class NERTask(TokenClassificationTask):
    """
    NER with token-level labels.

    Expects JSON with:
      - "tokens": list[str]
      - "ner_tags": list[str] or list[int]
    """

    TASK_NAME = "ner"

    DATA_FILES = {
        "train": "ner/train.json",
        "validation": "ner/dev.json",
        "test": "ner/test.json",
    }
    DESTAND_FILES = {
        "test": "ner/destand/test.json",
    }

    TRAINING_OVERRIDES: Dict[str, Any] = {}

    MAX_LENGTH = 256

    def __init__(self, text_field: str = "tokens", label_field: str = "ner_tags"):
        super().__init__()
        self.text_field = text_field
        self.label_field = label_field
        self.label_list: List[str] = []
        self.label2id: Dict[str, int] = {}
        self.labels_are_int: bool = True


def build_task() -> NERTask:
    return NERTask()
