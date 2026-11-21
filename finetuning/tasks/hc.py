from typing import Dict, Any, List
from datasets import DatasetDict
from .sequence import SequenceClassificationTask


class HCTask(SequenceClassificationTask):
    """
    Headline correctness / acceptability task.

    Expects JSON with:
      - "text_long": str  (article body)
      - "title": str      (headline)
      - "is_correct": bool (or 0/1)
    """

    TASK_NAME = "hc"
    # Optional training overrides for this task (otherwise global settings are used)
    TRAINING_OVERRIDES: Dict[str, Any] = {
        # Example:
        # "num_train_epochs": 4,
        # "
        # per_device_train_batch_size": 16,
    }
    DATA_FILES = {
        "train": "hc/train.json",
        "validation": "hc/dev.json",
        "test": "hc/test.json",
    }
    DESTAND_FILES = {
        "test": "hc/destand/test.json",
    }

    def __init__(
        self,
        text_field: str = "text_long",
        title_field: str = "title",
        label_field: str = "is_correct",
    ):
        super().__init__()
        self.text_field = text_field
        self.title_field = title_field
        self.label_field = label_field

        # For reporting / id2label:
        # 0 -> incorrect, 1 -> correct
        self.label_list: List[str] = ["incorrect", "correct"]
        self.label2id: Dict[str, int] = {
            "incorrect": 0,
            "correct": 1,
        }
        self.num_labels = len(self.label_list)
        self.metric_average = "binary"

    @property
    def required_fields(self) -> List[str]:
        return [self.text_field, self.title_field, self.label_field]

    def _setup_labels_impl(self, raw_datasets: DatasetDict):
        pass  # fixed label set, nothing to infer

    def preprocess(self, examples, tokenizer):
        """
        Encode (title, text_long) as a sentence pair and normalise labels to 0/1.
        """
        texts = examples[self.text_field]
        titles = examples[self.title_field]
        raw_labels = examples[self.label_field]

        def to_int_label(v):
            # Booleans
            if isinstance(v, bool):
                return 1 if v else 0

            # Numeric 0/1
            if isinstance(v, (int, float)):
                return 1 if int(v) == 1 else 0

            # Strings: "True"/"False", "1"/"0", etc.
            if isinstance(v, str):
                s = v.strip().lower()
                if s in ("true", "1", "yes", "y", "correct"):
                    return 1
                if s in ("false", "0", "no", "n", "incorrect"):
                    return 0

            # If we ever hit this, we really have something unexpected
            raise ValueError(f"Unexpected label value: {repr(v)}")

        labels = [to_int_label(v) for v in raw_labels]

        tokenized = tokenizer(
            titles,
            texts,
            truncation=True,
        )
        tokenized["labels"] = labels
        return tokenized


def build_task() -> HCTask:
    return HCTask()
