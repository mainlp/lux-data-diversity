"""Hyperparameters of the best run of every sweep under outputs/.

The best run is looked up via the W&B API (ENTITY / PROJECT from .env), as in
evaluate_best_sweep.py. Writes one row per (task, model_name); rows already in
--out_csv are kept and not fetched again.

    python summarize_hyperparams_to_csv.py --outputs_dir outputs --out_csv sweep_hyperparams.csv
"""

import argparse
import csv
import os

from dotenv import load_dotenv

from evaluate_best_sweep import get_best_run

SWEEP_PARAMS = ["batch_size", "learning_rate", "num_epochs", "warmup_ratio", "weight_decay"]
FIELDNAMES = ["task", "model_name", *SWEEP_PARAMS]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs_dir", type=str, default="outputs")
    parser.add_argument("--out_csv", type=str, default="sweep_hyperparams.csv")
    return parser.parse_args()


def load_existing(out_csv):
    if not os.path.exists(out_csv):
        return []
    with open(out_csv, newline="") as f:
        return list(csv.DictReader(f))


def main():
    load_dotenv()
    entity = os.getenv("ENTITY")
    project = os.getenv("PROJECT")
    args = parse_args()

    rows = load_existing(args.out_csv)
    done = {(row["task"], row["model_name"]) for row in rows}

    for task_model in sorted(os.listdir(args.outputs_dir)):
        task_model_dir = os.path.join(args.outputs_dir, task_model)
        if not os.path.isdir(task_model_dir) or "_" not in task_model:
            continue
        task, model_name = task_model.split("_", 1)
        if (task, model_name) in done:
            print(f"Skipping {task_model}, already in {args.out_csv}")
            continue

        sweep_ids = sorted(
            d for d in os.listdir(task_model_dir) if os.path.isdir(os.path.join(task_model_dir, d))
        )
        if len(sweep_ids) != 1:
            print(f"Skipping {task_model}: expected one sweep dir, found {sweep_ids}")
            continue

        print(f"Fetching best run for {task_model} (sweep {sweep_ids[0]})...")
        run = get_best_run(sweep_ids[0], entity, project)
        rows.append(
            {"task": task, "model_name": model_name,
             **{k: run.config.get(k) for k in SWEEP_PARAMS}}
        )

    if not rows:
        raise RuntimeError(f"No sweeps found in {args.outputs_dir}")

    rows.sort(key=lambda r: (r["task"], r["model_name"]))
    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.out_csv}")


if __name__ == "__main__":
    main()
