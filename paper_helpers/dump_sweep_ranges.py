"""Hyperparameter search space per task (from the sweep config templates),
LaTeX-escaped for the paper's appendix table.

    python dump_sweep_ranges.py --out_csv sweep_ranges.csv
"""

import argparse
import csv
import os
import yaml


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sweep_configs_dir", type=str, default="../finetuning/sweep_configs/templates"
    )
    parser.add_argument("--out_csv", type=str, default="sweep_ranges.csv")
    return parser.parse_args()


def format_value(param_cfg):
    if "values" in param_cfg:
        vals = param_cfg["values"]
        if len(vals) == 1:
            return str(vals[0])
        return r"\{" + ",".join(str(v) for v in vals) + r"\}"
    if "value" in param_cfg:
        return str(param_cfg["value"])
    if "min" in param_cfg and "max" in param_cfg:
        return r"\{" + f"{param_cfg['min']},{param_cfg['max']}" + r"\}"
    return ""


def main():
    args = parse_args()
    rows = []
    all_params = set()

    for fname in sorted(os.listdir(args.sweep_configs_dir)):
        if not fname.endswith(".yaml"):
            continue
        task = fname[: -len(".yaml")]
        path = os.path.join(args.sweep_configs_dir, fname)
        with open(path) as f:
            cfg = yaml.safe_load(f)

        params = cfg.get("parameters", {})
        row = {"task": task}
        for param, param_cfg in params.items():
            if param in {"model_name", "task"}:
                continue
            row[param] = format_value(param_cfg)
            all_params.add(param)
        rows.append(row)

    if not rows:
        raise RuntimeError("No yaml files found")

    fieldnames = ["task"] + sorted(all_params)
    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {args.out_csv}")


if __name__ == "__main__":
    main()
