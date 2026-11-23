import argparse
import json
import os
import torch

from transformers import Trainer, TrainingArguments

from tasks import TASK_REGISTRY
from utils import (
    load_model_and_tokenizer,
    prepare_datasets,
    save_json,
    setup_logger,
    set_word_prefix_space,
    PREPROCESS_ARGS_FILE,
)


@torch.no_grad()
def evaluate_model(
    trainer,
    tokenized_datasets,
    task,
    classification_report,
    split,
    output_dir,
    logger,
    destandard=False,
):
    suffix = "_destand" if destandard else ""
    if destandard and split not in tokenized_datasets:
        if split == "test":
            raise ValueError(
                f"Split '{split}' not found in tokenized datasets; check configuration"
            )
        logger.warning(f"Split '{split}' not found in tokenized datasets; skipping")
        return
    logger.info(f"Evaluating on {split}{suffix} with output dir {output_dir}")
    metrics = trainer.evaluate(tokenized_datasets[split], metric_key_prefix=split)
    save_json(metrics, os.path.join(output_dir, f"{split}{suffix}_metrics.json"))

    predictions_output = trainer.predict(tokenized_datasets[split])
    true_preds, true_labels = task.decode_predictions(
        predictions_output.predictions, predictions_output.label_ids
    )

    report_str = classification_report(true_labels, true_preds, digits=4)
    with open(os.path.join(output_dir, f"{split}{suffix}_report.txt"), "w") as f:
        f.write(report_str)

    return metrics


def evaluate_from_checkpoint(
    checkpoint_dir,
    tokenized_datasets,
    task,
    classification_report,
    eval_args,
    model_name,
    tokenizer,
    logger,
    splits=("train", "validation", "test"),
    destandard=False,
):
    model, _ = load_model_and_tokenizer(task, model_name, checkpoint_dir, logger)

    trainer = Trainer(
        model=model,
        args=eval_args,
        tokenizer=tokenizer,
        data_collator=task.get_data_collator(tokenizer),
        compute_metrics=task.build_compute_metrics(),
    )

    for split in splits:
        evaluate_model(
            trainer,
            tokenized_datasets,
            task,
            classification_report,
            split,
            eval_args.output_dir,
            logger,
            destandard=destandard,
        )


def derive_eval_args(training_args: TrainingArguments, output_dir: str):
    eval_args = TrainingArguments(**training_args.to_dict())

    eval_args.output_dir = output_dir
    eval_args.logging_dir = os.path.join(output_dir, "logs")

    # evaluation only: no periodic evaluation, saving or logging to W&B
    eval_args.eval_strategy = "no"
    eval_args.save_strategy = "no"
    eval_args.load_best_model_at_end = False
    eval_args.report_to = []

    return eval_args


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task", type=str, required=True, choices=list(TASK_REGISTRY.keys())
    )
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        required=True,
        help="Path to a .../<run_id>/seed-<seed>/best_model directory",
    )
    parser.add_argument(
        "--debug", action="store_true", help="Use tiny data subset for quick testing"
    )
    parser.add_argument("--destandard", action="store_true")
    args = parser.parse_args()

    if "best_model" not in args.checkpoint_path:
        raise NotImplementedError(
            "Currently only evaluation from 'best_model' checkpoints is supported"
        )
    return args


def main(args):
    task_cfg = TASK_REGISTRY[args.task]
    task = task_cfg["build_task"]()
    classification_report = task_cfg["classification_report"]

    # the checkpoint path ends with ".../<run_id>/seed-<seed>/best_model";
    # metrics and reports are written to the seed directory
    output_dir = os.path.dirname(os.path.normpath(args.checkpoint_path))

    # training args are stored in the run directory ".../<run_id>/training_args.json"
    training_args_file = os.path.join(os.path.dirname(output_dir), "training_args.json")
    with open(training_args_file) as f:
        training_args = TrainingArguments(**json.load(f))

    # preprocessing as in training; runs from before the flag existed have no file (= off)
    preprocess_args_file = os.path.join(os.path.dirname(output_dir), PREPROCESS_ARGS_FILE)
    if os.path.exists(preprocess_args_file):
        with open(preprocess_args_file) as f:
            set_word_prefix_space(task, json.load(f).get("word_prefix_space", False))

    eval_args = derive_eval_args(training_args, output_dir)
    logger = setup_logger(os.path.join(output_dir, "eval.log"))
    raw_datasets = task.load_raw_datasets(destandard=args.destandard)
    task.setup_labels(raw_datasets)

    _, tokenizer = load_model_and_tokenizer(
        task, args.model_name, args.checkpoint_path, logger
    )
    logger.info("Evaluation only")
    torch.manual_seed(eval_args.seed)
    torch.cuda.manual_seed_all(eval_args.seed)
    tokenized_datasets = prepare_datasets(
        task, tokenizer, debug=args.debug, raw_datasets=raw_datasets
    )

    evaluate_from_checkpoint(
        checkpoint_dir=args.checkpoint_path,
        tokenized_datasets=tokenized_datasets,
        task=task,
        classification_report=classification_report,
        eval_args=eval_args,
        model_name=args.model_name,
        tokenizer=tokenizer,
        logger=logger,
        destandard=args.destandard,
    )


if __name__ == "__main__":
    args = parse_args()
    main(args)
