import argparse
import csv
import json
import os


SPLITS = ("train", "validation", "test")
VARIANTS = ("standard", "destandard")
MIN_SEEDS = 3


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs_dir", type=str, default="outputs")
    parser.add_argument("--out_csv", type=str, default="sweep_summary.csv")
    parser.add_argument(
        "--out_seeds_csv",
        type=str,
        default="sweep_per_seed.csv",
        help="Long-format CSV with one row per (task, model, variant, split, seed).",
    )
    return parser.parse_args()


def extract_f1(split_metrics):
    if not split_metrics:
        return None, None, None

    f1_stats = None
    for k in split_metrics:
        if "f1" in k:
            f1_stats = split_metrics[k]
            break

    if not f1_stats:
        return None, None, None

    return f1_stats.get("mean"), f1_stats.get("std"), f1_stats.get("per_seed")


def find_aggregated_metrics(task_model_dir):
    paths = [
        os.path.join(task_model_dir, d, "aggregated_metrics.json")
        for d in sorted(os.listdir(task_model_dir))
    ]
    paths = [p for p in paths if os.path.exists(p)]
    if len(paths) > 1:
        raise RuntimeError(
            f"Several evaluated sweeps in {task_model_dir}: {paths}; keep only one"
        )
    return paths[0] if paths else None


def main():
    args = parse_args()

    rows = []
    per_seed_rows = []  # long-format raw per-seed scores

    for task_model in sorted(os.listdir(args.outputs_dir)):
        task_model_dir = os.path.join(args.outputs_dir, task_model)
        if not os.path.isdir(task_model_dir) or "_" not in task_model:
            continue

        task, model_name = task_model.split("_", 1)

        agg_path = find_aggregated_metrics(task_model_dir)
        if agg_path is None:
            continue

        with open(agg_path) as f:
            metrics = json.load(f).get("metrics", {})

        row = {
            "task": task,
            "model_name": model_name,
        }
        print(f"Processing {task} {model_name} with variants: {list(metrics.keys())}")
        per_seed = {}

        for variant in VARIANTS:
            variant_metrics = metrics.get(variant, {})

            for split in SPLITS:
                split_metrics = variant_metrics.get(split, {})
                if not split_metrics:
                    continue
                mean, std, seeds = extract_f1(split_metrics)
                if seeds is None:
                    raise RuntimeError(
                        f"No F1 metric for {task} {model_name} {variant} {split}"
                    )

                prefix = split if variant == "standard" else f"{split}_destand"

                row[f"{prefix}_f1_mean"] = mean
                row[f"{prefix}_f1_std"] = std
                per_seed[prefix] = seeds  # dict: seed_id -> f1
                if len(seeds) < MIN_SEEDS:
                    exit(
                        f"Only {len(seeds)} seeds for {task} {model_name} {variant} {split}"
                    )

                for seed_id, f1_val in seeds.items():
                    per_seed_rows.append(
                        {
                            "task": task,
                            "model_name": model_name,
                            "variant": variant,
                            "split": split,
                            "seed": seed_id,
                            "f1": f1_val,
                        }
                    )

        # compute delta (standard - destandard) per seed, then aggregate
        for split in SPLITS:
            std_seeds = per_seed.get(f"{split}")
            dest_seeds = per_seed.get(f"{split}_destand")

            if std_seeds and dest_seeds:
                common_seeds = set(std_seeds.keys()) & set(dest_seeds.keys())
                deltas = [std_seeds[s] - dest_seeds[s] for s in sorted(common_seeds)]
                row[f"{split}_delta_mean"] = sum(deltas) / len(deltas)
                row[f"{split}_delta_std"] = (
                    (
                        sum((x - row[f"{split}_delta_mean"]) ** 2 for x in deltas)
                        / (len(deltas) - 1)
                    )
                    ** 0.5
                    if len(deltas) > 1
                    else 0.0
                )
            else:
                row[f"{split}_delta_mean"] = None
                row[f"{split}_delta_std"] = None

        rows.append(row)

    if not rows:
        raise RuntimeError("No aggregated_metrics.json files found")

    fieldnames = ["task", "model_name"]
    for split in SPLITS:
        fieldnames += [
            f"{split}_f1_mean",
            f"{split}_f1_std",
            f"{split}_destand_f1_mean",
            f"{split}_destand_f1_std",
            f"{split}_delta_mean",
            f"{split}_delta_std",
        ]

    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {args.out_csv}")

    with open(args.out_seeds_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["task", "model_name", "variant", "split", "seed", "f1"]
        )
        writer.writeheader()
        writer.writerows(per_seed_rows)
    print(f"Wrote {len(per_seed_rows)} rows to {args.out_seeds_csv}")


if __name__ == "__main__":
    main()
