import json
import logging
import os
import time
from typing import Dict, Any
import torch
from transformers import EarlyStoppingCallback, Trainer

from constants import EARLY_STOPPING_PATIENCE, BASE_OUTPUT_DIR
from weighted_trainer import WeightedTrainer, compute_class_weights


def save_json(obj: Dict[str, Any], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


PREPROCESS_ARGS_FILE = "preprocess_args.json"


def str2bool(value: str) -> bool:
    """For flags that W&B sweeps pass as --flag=True/False."""
    if value.lower() in ("1", "true", "yes"):
        return True
    if value.lower() in ("0", "false", "no"):
        return False
    raise ValueError(f"Not a boolean: {value}")


def set_word_prefix_space(task, enabled: bool):
    if not enabled:
        return
    if not hasattr(task, "word_prefix_space"):
        raise ValueError("--word_prefix_space only applies to ner and pos")
    task.word_prefix_space = True


def load_model_and_tokenizer(task, model_name, checkpoint_path, logger):
    logger.info("Loading model and tokenizer")
    model, tokenizer = task.create_model_and_tokenizer(model_name)

    max_pos = getattr(model.config, "max_position_embeddings", None)
    if max_pos is not None:
        tokenizer.model_max_length = max_pos

    model_type = getattr(model.config, "model_type", None)
    if model_type == "modernbert":
        if hasattr(model.config, "reference_compile"):
            model.config.reference_compile = False
        if hasattr(model.config, "_attn_implementation"):
            model.config._attn_implementation = "eager"

    if checkpoint_path:
        logger.info(f"Loading checkpoint: {checkpoint_path}")
        state_dict_path = os.path.join(checkpoint_path, "pytorch_model.bin")
        if os.path.exists(state_dict_path):
            model.load_state_dict(torch.load(state_dict_path, map_location="cpu"))
        else:
            try:
                from safetensors.torch import load_file

                state_dict_path = os.path.join(checkpoint_path, "model.safetensors")
                model.load_state_dict(load_file(state_dict_path))
            except Exception as e:
                logger.warning(f"Could not load checkpoint weights, {e}")

    return model, tokenizer


def setup_logger(log_file: str):
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logger = logging.getLogger("eval")
    logger.setLevel(logging.INFO)

    if logger.handlers:
        logger.handlers = []

    fh = logging.FileHandler(log_file, mode="a")
    ch = logging.StreamHandler()
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def prepare_datasets(task, tokenizer, debug: bool, raw_datasets=None):
    if raw_datasets is None:
        raw_datasets = task.load_raw_datasets()
    task.setup_labels(raw_datasets)

    first_split = next(iter(raw_datasets.values()))
    tokenized_datasets = raw_datasets.map(
        lambda examples: task.preprocess(examples, tokenizer),
        batched=True,
        remove_columns=first_split.column_names,
    )

    if debug:
        debug_sizes = {"train": 320, "validation": 80, "test": 80}
        for split in tokenized_datasets:
            n = debug_sizes.get(split, 80)
            tokenized_datasets[split] = tokenized_datasets[split].select(
                range(min(n, len(tokenized_datasets[split])))
            )

    return tokenized_datasets


def build_trainer(
    *,
    model,
    tokenizer,
    training_args,
    tokenized_datasets,
    task,
):
    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": tokenized_datasets.get("train"),
        "eval_dataset": tokenized_datasets.get("validation"),
        "tokenizer": tokenizer,
        "data_collator": task.get_data_collator(tokenizer),
        "compute_metrics": task.build_compute_metrics(),
        "callbacks": [
            EarlyStoppingCallback(early_stopping_patience=EARLY_STOPPING_PATIENCE)
        ],
    }

    use_class_weights = getattr(task, "use_class_weights", False)
    if use_class_weights:
        num_labels = getattr(task, "num_labels", None)
        if num_labels is None:
            raise ValueError("use_class_weights=True but num_labels is undefined")

        class_weights = compute_class_weights(
            tokenized_datasets["train"],
            num_labels=num_labels,
        )

        trainer_kwargs["class_weights"] = class_weights
        TrainerClass = WeightedTrainer
    else:
        TrainerClass = Trainer

    return TrainerClass(**trainer_kwargs)


def get_model_base(model_name: str) -> str:
    if model_name.endswith("/") or model_name.endswith("huggingface/"):
        model_name = model_name[:-1]
    if model_name.endswith("huggingface"):
        return model_name.split("/")[-2]
    return model_name.split("/")[-1]


def get_parent_output_dir(
    task: str,
    model_name: str,
    base_output_dir: str = BASE_OUTPUT_DIR,
):
    model_base = get_model_base(model_name)
    parent = os.path.join(base_output_dir, f"{task}_{model_base}")
    return parent


def get_sweep_dir(
    task: str,
    model_name: str,
    sweep_id: str,
    base_output_dir: str = BASE_OUTPUT_DIR,
):
    parent = get_parent_output_dir(task, model_name, base_output_dir)
    sweep_dir = os.path.join(parent, sweep_id)
    return sweep_dir


def get_run_dir(
    task: str,
    model_name: str,
    run_id: str | None = None,
    sweep_id: str | None = None,
    base_output_dir: str = BASE_OUTPUT_DIR,
):
    if sweep_id is not None:
        sweep_dir = get_sweep_dir(task, model_name, sweep_id, base_output_dir)
        print(f"Sweep dir: {sweep_dir}")
        run_dir = os.path.join(sweep_dir, run_id)
    else:
        parent = get_parent_output_dir(task, model_name, base_output_dir)
        if run_id is None:
            run_id = str(time.time_ns())
        run_dir = os.path.join(parent, run_id)
    return run_dir
