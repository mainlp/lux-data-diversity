from typing import Dict, Any, List
from .sequence import SequenceClassificationTask


class LACBTask(SequenceClassificationTask):
    """
    Linguistic acceptability (binary).

    Expects JSON with:
      - "text": str
      - "label": int (0 or 1)
    """

    TASK_NAME = "lacb"

    DATA_FILES = {
        "train": "la/binary/train.json",
        "validation": "la/binary/dev.json",
        "test": "la/binary/test.json",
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
        self.label_list: List[int] = [0, 1]
        self.label2id: Dict[int, int] = {0: 0, 1: 1}
        self.use_class_weights = True
        self.num_labels = len(self.label_list)
        self.metric_average = "macro"

    def preprocess(self, examples, tokenizer):
        def to_int_label(v):
            # We expect 0 or 1, but be generous.
            if isinstance(v, bool):
                return 1 if v else 0
            if isinstance(v, (int, float)):
                return 1 if int(v) == 1 else 0
            if isinstance(v, str):
                s = v.strip().lower()
                if s in ("1", "true", "yes", "y", "acceptable"):
                    return 1
                if s in ("0", "false", "no", "n", "unacceptable"):
                    return 0
            raise ValueError(f"Unexpected label value in LACB: {repr(v)}")

        labels = [to_int_label(v) for v in examples[self.label_field]]
        tokenized = tokenizer(examples[self.text_field], truncation=True)
        tokenized["labels"] = labels
        return tokenized


def build_task() -> LACBTask:
    return LACBTask()
