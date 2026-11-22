import argparse
import json
import os
import subprocess
import sys
import numpy as np
import wandb
from collections import defaultdict

from utils import get_run_dir, get_sweep_dir
from dotenv import load_dotenv


SPLITS = ("train", "validation", "test")


def get_best_run(sweep_id, entity, project):
    """The finished run with the best value of the sweep's metric (f1_mean)."""
    sweep = wandb.Api().sweep(f"{entity}/{project}/{sweep_id}")
    metric_name = sweep.config.get("metric", {}).get("name", "f1_mean")
    goal = sweep.config.get("metric", {}).get("goal", "maximize")

    runs = [
        run
        for run in sweep.runs
        if run.state == "finished" and run.summary.get(metric_name) is not None
    ]
    if not runs:
        raise ValueError(f"No finished runs with '{metric_name}' in sweep {sweep_id}")

    pick = max if goal == "maximize" else min
    return pick(runs, key=lambda run: run.summary[metric_name])


def get_best_run_dir(sweep_id, entity, project, task, model_name):
    best_run = get_best_run(sweep_id, entity, project)
    run_dir = get_run_dir(task, model_name, run_id=best_run.id, sweep_id=sweep_id)
    if not os.path.exists(run_dir):
        raise FileNotFoundError(f"Best run {best_run.id} not found locally: {run_dir}")
    return run_dir


def evaluate_all_seeds(
    best_run_dir,
    task,
    model_name,
    extra_args=None,
):
    for seed_dir in sorted(os.listdir(best_run_dir)):
        if not seed_dir.startswith("seed-"):
            continue

        checkpoint_path = os.path.join(best_run_dir, seed_dir, "best_model")
        if not os.path.exists(checkpoint_path):
            continue

        cmd = [
            sys.executable,
            "eval.py",
            "--task",
            task,
            "--model_name",
            model_name,
            "--checkpoint_path",
            checkpoint_path,
        ]

        if extra_args:
            cmd.extend(extra_args)

        print(f"\n=== Evaluating {checkpoint_path} ===")
        subprocess.run(cmd, check=True)


def aggregate_metrics(best_run_dir):
    # final[variant][split][metric], variant in {"standard", "destandard"}
    # reads seed-*/{split}_metrics.json and seed-*/{split}_destand_metrics.json
    aggregated = {
        "standard": defaultdict(lambda: defaultdict(dict)),
        "destandard": defaultdict(lambda: defaultdict(dict)),
    }

    for seed_dir in os.listdir(best_run_dir):
        if not seed_dir.startswith("seed-"):
            continue

        seed_path = os.path.join(best_run_dir, seed_dir)

        for fname in os.listdir(seed_path):
            if not fname.endswith("_metrics.json"):
                continue

            base = fname[: -len("_metrics.json")]
            if base.endswith("_destand"):
                variant = "destandard"
                split = base[: -len("_destand")]
            else:
                variant = "standard"
                split = base
            if split not in SPLITS:
                raise ValueError(
                    f"Unexpected metrics filename '{fname}'. Expected "
                    "'{split}_metrics.json' or '{split}_destand_metrics.json' "
                    f"with split in {SPLITS}."
                )

            with open(os.path.join(seed_path, fname)) as f:
                metrics = json.load(f)

            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    aggregated[variant][split][key][seed_dir] = float(value)

    final = {}
    for variant, splits_dict in aggregated.items():
        final[variant] = {}
        for split, metrics in splits_dict.items():
            final[variant][split] = {}
            for metric_name, per_seed in metrics.items():
                values = np.array(list(per_seed.values()), dtype=float)
                final[variant][split][metric_name] = {
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)),  # sample std over seeds
                    "min": float(values.min()),
                    "max": float(values.max()),
                    "per_seed": per_seed,
                }

    return final


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, required=True)
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--sweep_id", type=str, required=True)
    parser.add_argument("--destandard", action="store_true")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Pass --debug to eval.py",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    load_dotenv()
    entity = os.getenv("ENTITY")
    project = os.getenv("PROJECT")
    best_run_dir = get_best_run_dir(
        args.sweep_id, entity, project, args.task, args.model_name
    )

    print("===================================")
    print(f"Best run: {best_run_dir}")
    print("===================================")

    extra_args = []
    if args.debug:
        extra_args.append("--debug")
    if args.destandard:
        extra_args.append("--destandard")

    evaluate_all_seeds(
        best_run_dir=best_run_dir,
        task=args.task,
        model_name=args.model_name,
        extra_args=extra_args,
    )

    # aggregates all metrics files present in the best run, i.e. both the
    # standard and the destandardized results once both evaluations have run
    aggregated_metrics = aggregate_metrics(best_run_dir)
    sweep_dir = get_sweep_dir(args.task, args.model_name, args.sweep_id)
    output_path = os.path.join(sweep_dir, "aggregated_metrics.json")
    with open(output_path, "w") as f:
        json.dump(
            {
                "best_run": os.path.basename(best_run_dir),
                "selection_metric": "mean_validation_best_f1",
                "metrics": aggregated_metrics,
            },
            f,
            indent=2,
        )

    print(f"\nAggregated metrics written to: {output_path}")


if __name__ == "__main__":
    main()
