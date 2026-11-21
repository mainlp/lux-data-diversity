from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple, List
import numpy as np
from datasets import Dataset, DatasetDict

from .task_helpers import _read_json_list, data_path


class BaseTask(ABC):
    TASK_NAME: str = ""
    TRAINING_OVERRIDES: Dict[str, Any] = {}
    # paths are relative to $FT_DATA_DIR
    DATA_FILES: Dict[str, str] = {}
    DESTAND_FILES: Dict[str, str] = {}

    def __init__(self):
        self.label_list: List[str] = []
        self.label2id: Dict[str, int] = {}

    @property
    def required_fields(self) -> List[str]:
        return [self.text_field, self.label_field]

    def load_raw_datasets(self, destandard: bool = False) -> DatasetDict:
        if destandard and not self.DESTAND_FILES:
            raise ValueError(f"{self.TASK_NAME} has no destandardized data")

        files = self.DESTAND_FILES if destandard else self.DATA_FILES

        splits = {}
        for split, path in files.items():
            records = self._read_split(data_path(path))
            splits[split] = self._to_dataset(records)

        if not destandard and set(splits) != set(self.DATA_FILES):
            missing = set(self.DATA_FILES) - set(splits)
            raise ValueError(f"{self.TASK_NAME}: missing required splits: {missing}")

        return DatasetDict(splits)

    def _read_split(self, path: str):
        return _read_json_list(path)

    def _to_dataset(self, records) -> Dataset:
        for f in self.required_fields:
            if f not in records[0]:
                raise ValueError(
                    f"Required field '{f}' missing in {self.TASK_NAME} data"
                )
        return Dataset.from_dict(
            {f: [r[f] for r in records] for f in self.required_fields}
        )

    def setup_labels(self, raw_datasets: DatasetDict):
        if "train" not in raw_datasets:
            # destand case: load standard data just for label setup
            raw_datasets = self.load_raw_datasets(destandard=False)
        self._setup_labels_impl(raw_datasets)

    def _setup_labels_impl(self, raw_datasets: DatasetDict):
        return

    @abstractmethod
    def preprocess(self, examples, tokenizer):
        pass

    @abstractmethod
    def build_compute_metrics(self):
        pass

    @abstractmethod
    def get_data_collator(self, tokenizer):
        pass

    @abstractmethod
    def create_model_and_tokenizer(self, model_name: str):
        pass

    def decode_predictions(
        self, predictions: np.ndarray, labels: np.ndarray
    ) -> Tuple[List[str], List[str]]:
        pred_ids = np.argmax(predictions, axis=-1)
        pred_labels = [self.label_list[i] for i in pred_ids]
        true_labels = [self.label_list[i] for i in labels]
        return pred_labels, true_labels
