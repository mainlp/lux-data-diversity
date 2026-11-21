import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.metrics import classification_report as sk_classification_report
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
)
from datasets import DatasetDict

from .base import BaseTask


class SequenceClassificationTask(BaseTask):
    classification_report = sk_classification_report

    def _setup_labels_impl(self, raw_datasets: DatasetDict):
        if self.label_list:
            # fixed label set: just sanity-check
            unknown = set(raw_datasets["train"][self.label_field]) - set(
                self.label_list
            )
            if unknown:
                raise ValueError(f"Unknown labels in {self.TASK_NAME} data: {unknown}")
        else:
            # infer from train
            all_labels = set(raw_datasets["train"][self.label_field])
            if not all_labels:
                raise ValueError(f"No labels found in {self.TASK_NAME} train split.")
            self.label_list = sorted(all_labels)
            self.label2id = {lbl: i for i, lbl in enumerate(self.label_list)}
            self.num_labels = len(self.label_list)

    def build_compute_metrics(self):
        def compute_metrics(p):
            preds, labels = p
            pred_ids = np.argmax(preds, axis=-1)

            acc = accuracy_score(labels, pred_ids)
            precision, recall, f1, _ = precision_recall_fscore_support(
                labels,
                pred_ids,
                average=self.metric_average,
                zero_division=0,
            )

            return {
                "accuracy": acc,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }

        return compute_metrics

    def get_data_collator(self, tokenizer):
        return DataCollatorWithPadding(tokenizer=tokenizer)

    def create_model_and_tokenizer(self, model_name: str):
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=self.num_labels,
            id2label={i: l for i, l in enumerate(self.label_list)},
            label2id=self.label2id,
        )
        return model, tokenizer
