"""ASO significance tests on the per-seed test F1 (run from analysis/).

For each task and metric (standard / destandardised test F1), every pair of
the research question's models is compared with Almost Stochastic Order; a
model confidently beats another when eps_min < 0.2. The confidence level is Bonferroni-corrected across the
tasks and, within a task, across the model pairs of the run.

    python significance.py paper --out ../results/aso   # all ASO tables, wins lists, eps_min dumps, figure
    python significance.py figure --out figs            # win/loss figure (standard + destandardised)
    python significance.py table pairs --rq 2 --metric destandard_f1 --format latex
    python significance.py table tasks --rq 1
    python significance.py table wins --rq 2 --metric destandard_f1
    python significance.py dump eps_min_rq1.csv --rq 1

Tables:
    pairs  model x model: tasks on which the row model beats the column model
           / tasks compared, plus Wins (row sum) and Losses (column sum)
    tasks  model x task: opponents the model beats on that task / opponents
    wins   per model pair: on which tasks one model beats the other
"""

import argparse
from pathlib import Path

import pandas as pd

from aso.naming import MODEL_ORDER, NAME_MAP, RQ_MODELS, rename_grid
from aso.stats import (
    METRICS,
    AsoConfig,
    alpha_label,
    build_summary_matrices,
    build_task_win_counts,
    compute_task_matrices,
    eps_dump_table,
    summarize_across_tasks,
)
from aso.tables import (
    FORMATS,
    LOSSES,
    WINS,
    format_pairs_table,
    format_tasks_table,
    format_wins_list,
)

TABLES = ["pairs", "tasks", "wins"]
FIGURE_PANELS = [("standard", "standard_f1"), ("destandardised", "destandard_f1")]


def parse_args(argv=None):
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--csv", default="../results/sweep_per_seed.csv")
    shared.add_argument("--confidence-level", type=float, default=0.95)
    shared.add_argument("--seed", type=int, default=1234, help="ASO bootstrap seed")
    shared.add_argument("--jobs", type=int, default=-1,
                        help="threads for the ASO bootstrap; -1 = all cores")
    shared.add_argument("--cache-dir", default=".aso_cache",
                        help="ASO results are cached here, keyed by scores and settings")
    shared.add_argument("--no-cache", action="store_true")

    rq = argparse.ArgumentParser(add_help=False)
    rq.add_argument("--rq", choices=sorted(RQ_MODELS), default="3",
                    help="research question; selects the models (3 = all models)")

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("table", parents=[shared, rq], help="print one table")
    t.add_argument("kind", choices=TABLES)
    t.add_argument("--metric", default="standard_f1", choices=METRICS)
    t.add_argument("--format", default="text", choices=FORMATS)

    f = sub.add_parser("figure", parents=[shared, rq],
                       help="win/loss figure, standard and destandardised panels")
    f.add_argument("--out", default="figs", help="output directory (PDF + PNG)")

    d = sub.add_parser("dump", parents=[shared, rq],
                       help="every eps_min (both metrics) as a long CSV")
    d.add_argument("path")

    a = sub.add_parser("paper", parents=[shared],
                       help="write the pairs, tasks and wins tables for every RQ and metric, "
                            "the eps_min dumps and the 12-model figure")
    a.add_argument("--out", default="../results/aso")
    return p.parse_args(argv)


def load_data(csv, rq):
    df = pd.read_csv(csv)
    df = df[df.split == "test"]
    unmapped = sorted(set(df.model_name.unique()) - set(NAME_MAP))
    if unmapped:
        print(f"NAME_MAP: no entry for {unmapped}, leaving those names as-is")
    return df[df.model_name.isin(RQ_MODELS[rq])]


def make_table(df, kind, metric, fmt, cfg):
    """(table string, description of the test level) for one table."""
    task_matrices, adj_confidence = compute_task_matrices(df, metric, cfg)
    label = f"{len(task_matrices)} tasks, {alpha_label(adj_confidence, task_matrices)}"
    if kind == "pairs":
        counts = rename_grid(build_summary_matrices(task_matrices),
                             row_order=MODEL_ORDER, col_order=MODEL_ORDER + [WINS, LOSSES])
        return format_pairs_table(counts, fmt), label
    if kind == "tasks":
        return format_tasks_table(*build_task_win_counts(task_matrices), fmt), label
    return format_wins_list(summarize_across_tasks(task_matrices), fmt), label


def make_figure(df, out_dir, name, cfg):
    from aso.plots import plot_counts, plot_winloss  # matplotlib only when plotting

    panels = []
    for title, metric in FIGURE_PANELS:
        task_matrices, _ = compute_task_matrices(df, metric, cfg)
        if task_matrices:
            panels.append((title, plot_counts(task_matrices)))
    plot_winloss(panels, out_dir, name)


def make_dump(df, path, cfg):
    table = pd.concat([eps_dump_table(df, m, cfg) for m in METRICS], ignore_index=True)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    print(f"wrote {path} ({len(table)} rows)")


def write_paper(args, cfg):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for rq in sorted(RQ_MODELS):
        df = load_data(args.csv, rq)
        for metric in METRICS:
            for kind in TABLES:
                # pairs/tasks: LaTeX tables; wins: lines with the paper's macros
                path = out / f"rq{rq}_{metric}_{kind}.{'txt' if kind == 'wins' else 'tex'}"
                table, label = make_table(df, kind, metric, "latex", cfg)
                path.write_text(f"% RQ {rq}, {metric}, {kind}: {label}\n{table}\n")
                print(f"wrote {path}")
        make_dump(df, out / f"eps_min_rq{rq}.csv", cfg)
    make_figure(load_data(args.csv, "3"), out, "aso_winloss", cfg)


def main(argv=None):
    args = parse_args(argv)
    cfg = AsoConfig(
        confidence_level=args.confidence_level,
        jobs=args.jobs,
        seed=args.seed,
        cache_dir=None if args.no_cache else args.cache_dir,
    )
    if args.command == "paper":
        write_paper(args, cfg)
        return

    df = load_data(args.csv, args.rq)
    if args.command == "table":
        table, label = make_table(df, args.kind, args.metric, args.format, cfg)
        print(f"RQ {args.rq}, {args.metric}, {args.kind} ({label}):")
        print(table)
    elif args.command == "figure":
        make_figure(df, args.out, f"aso_winloss_rq{args.rq}", cfg)
    elif args.command == "dump":
        make_dump(df, args.path, cfg)


if __name__ == "__main__":
    main()
