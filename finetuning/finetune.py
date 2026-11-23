import os
import gc
import glob
import shutil
import torch
import argparse
import wandb
import numpy as np

from typing import Dict, Any, Optional
from transformers import TrainingArguments

from utils import (
    build_trainer,
    load_model_and_tokenizer,
    prepare_datasets,
    save_json,
    setup_logger,
    get_run_dir,
    set_word_prefix_space,
    str2bool,
    PREPROCESS_ARGS_FILE,
)
from constants import GLOBAL_TRAINING_ARGS
from tasks import TASK_REGISTRY


SEEDS = [42, 123, 456]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task", type=str, required=True, choices=list(TASK_REGISTRY.keys())
    )
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--checkpoint_path", type=str, default=None)
    parser.add_argument(
        "--debug", action="store_true", help="Use tiny data subset for quick testing"
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=",".join(str(s) for s in SEEDS),
        help="Comma-separated random seeds to use for training.",
    )
    parser.add_argument(
        "--word_prefix_space",
        type=str2bool,
        nargs="?",
        const=True,
        default=False,
        help="ner/pos only: prepend a space to every word but the first before "
        "tokenizing (fixes byte-level BPE tokenizers with add_prefix_space=False; "
        "off reproduces the paper). eval.py picks the setting up from the run directory.",
    )

    # Sweep hyperparameters
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_epochs", type=int, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--warmup_ratio", type=float, default=None)
    return parser.parse_args()


def get_sweep_config(args) -> Dict[str, Any]:
    sweep_params = {}

    if args.learning_rate:
        sweep_params["learning_rate"] = args.learning_rate

    if args.batch_size:
        sweep_params["per_device_train_batch_size"] = args.batch_size

    if args.num_epochs:
        sweep_params["num_train_epochs"] = args.num_epochs

    if args.weight_decay is not None:
        sweep_params["weight_decay"] = args.weight_decay

    if args.warmup_ratio is not None:
        sweep_params["warmup_ratio"] = args.warmup_ratio

    return sweep_params


def merge_training_args(
    base: Dict[str, Any],
    overrides: Dict[str, Any],
    output_dir: str,
    logging_dir: str,
    sweep_config: Optional[Dict[str, Any]] = None,
) -> TrainingArguments:
    merged = dict(base)
    merged.update(overrides or {})
    if sweep_config:
        merged.update(sweep_config)
    merged["output_dir"] = output_dir
    merged["logging_dir"] = logging_dir
    return TrainingArguments(**merged)


def train_model(args):
    task_cfg = TASK_REGISTRY[args.task]
    task = task_cfg["build_task"]()
    set_word_prefix_space(task, args.word_prefix_space)
    training_overrides = task_cfg["training_overrides"]

    output_dir = get_run_dir(
        args.task,
        args.model_name,
        run_id=wandb.run.id,
        sweep_id=wandb.run.sweep_id,
    )

    logger = setup_logger(os.path.join(output_dir, "train.log"))

    raw_datasets = task.load_raw_datasets()
    task.setup_labels(raw_datasets)

    _, tokenizer = load_model_and_tokenizer(
        task, args.model_name, args.checkpoint_path, logger
    )

    tokenized_datasets = prepare_datasets(
        task, tokenizer, args.debug, raw_datasets=raw_datasets
    )

    training_args = merge_training_args(
        GLOBAL_TRAINING_ARGS,
        training_overrides,
        output_dir=output_dir,
        logging_dir=os.path.join(output_dir, "logs"),
        sweep_config=get_sweep_config(args),
    )
    training_args_dict = training_args.to_dict()
    save_json(training_args_dict, os.path.join(output_dir, "training_args.json"))
    save_json(
        {"word_prefix_space": args.word_prefix_space},
        os.path.join(output_dir, PREPROCESS_ARGS_FILE),
    )

    all_f1s = []

    for seed_str in args.seeds.split(","):
        seed = int(seed_str)
        logger.info(f"Training with seed {seed}")

        training_args.seed = seed
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        seed_dir = os.path.join(output_dir, f"seed-{seed}")
        os.makedirs(seed_dir, exist_ok=True)
        training_args.output_dir = seed_dir
        training_args.logging_dir = os.path.join(seed_dir, "logs")

        model, _ = load_model_and_tokenizer(
            task, args.model_name, args.checkpoint_path, logger
        )

        trainer = build_trainer(
            model=model,
            tokenizer=tokenizer,
            training_args=training_args,
            tokenized_datasets=tokenized_datasets,
            task=task,
        )

        trainer.train()

        best_f1 = trainer.state.best_metric
        all_f1s.append(best_f1)

        save_json(
            {"best_f1": best_f1},
            os.path.join(seed_dir, "train_metrics.json"),
        )

        trainer.save_model(os.path.join(seed_dir, "best_model"))
        # intermediate checkpoints were only needed to restore the best epoch
        for ckpt in glob.glob(os.path.join(seed_dir, "checkpoint-*")):
            shutil.rmtree(ckpt)

        del trainer
        gc.collect()
        torch.cuda.empty_cache()

    wandb.run.summary["f1_mean"] = float(np.mean(all_f1s))
    wandb.run.summary["f1_std"] = float(np.std(all_f1s))
    wandb.run.summary["f1_min"] = float(np.min(all_f1s))
    wandb.run.summary["f1_max"] = float(np.max(all_f1s))


def get_sweep_run_name(args) -> str:
    run_name_parts = []

    if args.learning_rate:
        run_name_parts.append(f"lr{args.learning_rate:.0e}")

    if args.batch_size:
        run_name_parts.append(f"bs{args.batch_size}")

    if args.num_epochs:
        run_name_parts.append(f"ep{args.num_epochs}")

    if args.weight_decay is not None:
        run_name_parts.append(f"wd{args.weight_decay:.0e}")

    if args.warmup_ratio is not None:
        run_name_parts.append(f"wr{args.warmup_ratio}")

    if args.word_prefix_space:
        run_name_parts.append("wps")

    return "-".join(run_name_parts)


def main():
    args = parse_args()
    run_name = get_sweep_run_name(args)
    wandb.init(name=run_name, settings=wandb.Settings(_disable_stats=True))
    train_model(args)


if __name__ == "__main__":
    main()
