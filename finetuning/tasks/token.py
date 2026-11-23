from seqeval.metrics import precision_score, recall_score, f1_score
from seqeval.metrics import classification_report as sk_classification_report
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
)
import numpy as np
from typing import List, Tuple
from datasets import DatasetDict

from .base import BaseTask


class TokenClassificationTask(BaseTask):
    classification_report = sk_classification_report
    # prepend a space to every word but the first, so that byte-level BPE
    # tokenizers with add_prefix_space=False see the words as in running text;
    # off by default, which reproduces the paper (see finetuning/README.md)
    word_prefix_space = False

    def _setup_labels_impl(self, raw_datasets: DatasetDict):
        """Shared for NER and POS: infer from HF ClassLabel features if present, else from strings."""
        feat = raw_datasets["train"].features[self.label_field]
        sub = getattr(feat, "feature", None)

        if sub is not None and hasattr(sub, "names"):
            self.label_list = list(sub.names)
            self.labels_are_int = True
        else:
            all_labels = set()
            for tags in raw_datasets["train"][self.label_field]:
                all_labels.update(tags)
            self.label_list = sorted(all_labels)
            self.labels_are_int = False

        self.label2id = {label: i for i, label in enumerate(self.label_list)}
        self.num_labels = len(self.label_list)

    def get_data_collator(self, tokenizer):
        return DataCollatorForTokenClassification(tokenizer=tokenizer)

    def create_model_and_tokenizer(self, model_name: str):
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        model = AutoModelForTokenClassification.from_pretrained(
            model_name,
            num_labels=len(self.label_list),
            id2label={i: l for i, l in enumerate(self.label_list)},
            label2id=self.label2id,
        )
        return model, tokenizer

    def decode_predictions(
        self, predictions: np.ndarray, labels: np.ndarray
    ) -> Tuple[List[List[str]], List[List[str]]]:
        preds = np.argmax(predictions, axis=-1)
        true_predictions = []
        true_labels = []

        for pred_seq, label_seq in zip(preds, labels):
            pred_tags = []
            label_tags = []
            for p, l in zip(pred_seq, label_seq):
                if l == -100:
                    continue
                label_tags.append(self.label_list[l])
                pred_tags.append(self.label_list[p])
            true_predictions.append(pred_tags)
            true_labels.append(label_tags)

        return true_predictions, true_labels

    def preprocess(self, examples, tokenizer):
        words = examples[self.text_field]
        if self.word_prefix_space:
            words = [[w if j == 0 else " " + w for j, w in enumerate(ws)] for ws in words]

        # Tokenise with word alignment
        tokenized_inputs = tokenizer(
            words,
            truncation=True,
            max_length=self.MAX_LENGTH,
            is_split_into_words=True,
            padding=False,
        )

        labels_batch = examples[self.label_field]
        new_labels = []

        for i, labels in enumerate(labels_batch):
            word_ids = tokenized_inputs.word_ids(batch_index=i)
            previous_word_idx = None
            label_ids = []

            for word_idx in word_ids:
                if word_idx is None:
                    label_ids.append(-100)
                elif word_idx != previous_word_idx:
                    orig_label = labels[word_idx]
                    if self.labels_are_int:
                        label_ids.append(int(orig_label))
                    else:
                        label_ids.append(self.label2id[orig_label])
                else:
                    label_ids.append(-100)
                previous_word_idx = word_idx

            new_labels.append(label_ids)

        tokenized_inputs["labels"] = new_labels
        return tokenized_inputs

    def build_compute_metrics(self):
        label_list = self.label_list

        def compute_metrics(p):
            preds, labels = p
            preds = np.argmax(preds, axis=-1)

            true_predictions = []
            true_labels = []

            for pred_seq, label_seq in zip(preds, labels):
                pred_tags = []
                label_tags = []
                for pr, lb in zip(pred_seq, label_seq):
                    if lb == -100:
                        continue
                    label_tags.append(label_list[lb])
                    pred_tags.append(label_list[pr])
                true_predictions.append(pred_tags)
                true_labels.append(label_tags)

            return {
                "precision": precision_score(true_labels, true_predictions),
                "recall": recall_score(true_labels, true_predictions),
                "f1": f1_score(true_labels, true_predictions),
            }

        return compute_metrics
