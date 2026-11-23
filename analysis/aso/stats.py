"""Computation: score pivots, cached ASO, and the cross-task aggregates every
table and figure is built from."""

import hashlib
import itertools
import json
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Optional

import pandas as pd
from deepsig import multi_aso

from .naming import aso_order, order_tasks

if tuple(int(x) for x in version("deepsig").split(".")[:3]) < (1, 2, 9):
    raise ImportError("deepsig >= 1.2.9 is required (earlier versions apply the Bonferroni "
                      "correction incorrectly); pip install -r ../requirements.txt")

METRICS = ["standard_f1", "destandard_f1"]

# eps_min below this counts as "row confidently beats column".
WIN_THRESHOLD = 0.2


@dataclass
class AsoConfig:
    """Everything that controls how a task's ASO matrix gets computed."""

    confidence_level: float = 0.95
    jobs: int = 1
    seed: int = 1234
    cache_dir: Optional[str] = ".aso_cache"


# --------------------------------------------------------------------------
# Pivoting
# --------------------------------------------------------------------------


def _pivot(df, block_col):
    return df.pivot_table(index=block_col, columns="model_name", values="f1")


def build_wide(df, metric, block_col="seed"):
    """Pivot to (block x model) F1 matrix, models with full coverage only.
    Returns (wide, excluded_models)."""
    wide = _pivot(df[df.variant == metric.replace("_f1", "")], block_col)
    complete = wide.columns[wide.notna().all()]
    return wide[complete].dropna(), sorted(set(wide.columns) - set(complete))


def task_wides(df, metric):
    """{task: wide} for every task that gets an ASO test under `metric`.

    - 0 fully-covered models: the task has no scores for this metric (e.g.
      some tasks have no destandardised data), so it's skipped with a note.
    - exactly 1: something is missing (e.g. a model lacking a seed), so this
      raises instead of silently dropping the comparison.

    Callers must Bonferroni-correct over len(result), not over all tasks in
    df, so skipped tasks don't make the correction stricter than needed."""
    wides = {}
    skipped = []
    for task in sorted(df.task.unique()):
        wide, _ = build_wide(df[df.task == task], metric)
        if wide.shape[1] == 0:
            skipped.append(task)
            continue
        if wide.shape[1] < 2:
            raise ValueError(
                f"[{metric}/{task}] only 1 model with full coverage "
                f"({list(wide.columns)}); check for missing runs/seeds"
            )
        wides[task] = wide
    if skipped:
        print(f"[{metric}] no scores, skipped: {skipped}")
    return wides


# --------------------------------------------------------------------------
# Caching
# --------------------------------------------------------------------------


def _cache_key(scores, confidence_level, seed, label):
    """Keeps the dict's order: ASO results depend on it (see naming.ASO_ORDER)."""
    parts = [f"{m}:{','.join(f'{v:.10f}' for v in scores[m])}" for m in scores]
    raw = "|".join(parts) + f"|cl={confidence_level}|seed={seed}|bonf={label}"
    return hashlib.md5(raw.encode()).hexdigest()


def _cached(cache_dir, filename, compute):
    """Return the eps_min matrix cached in cache_dir/filename, else compute +
    store it. Stored as plain JSON (names + floats), not a pickle, so the cache
    survives pandas upgrades. cache_dir=None disables caching."""
    if not cache_dir:
        return compute()
    path = Path(cache_dir) / filename
    if path.exists():
        d = json.loads(path.read_text())
        return pd.DataFrame(d["values"], index=d["models"], columns=d["models"])
    result = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "models": [str(m) for m in result.index],
        "values": result.astype(float).values.tolist(),
    }))
    return result


# --------------------------------------------------------------------------
# Significance level
# --------------------------------------------------------------------------


def _num_pairs(num_models):
    return max(num_models * (num_models - 1) // 2, 1)


def pair_alpha(task_confidence, num_models):
    """Alpha each model pair is actually tested at: the per-task alpha,
    Bonferroni-divided over the task's K = n(n-1)/2 model pairs."""
    return (1 - task_confidence) / _num_pairs(num_models)


def task_confidence(confidence_level, num_tasks):
    """Per-task confidence level, Bonferroni-corrected across tasks."""
    return 1 - (1 - confidence_level) / max(num_tasks, 1)


def alpha_label(task_confidence, task_matrices):
    """Human-readable description of the effective test level, for output
    headers. K can differ between tasks if model coverage differs, so the
    per-pair alpha is reported as a range in that case."""
    task_alpha = 1 - task_confidence
    ks = sorted({_num_pairs(m.shape[0]) for m in task_matrices.values()})
    if not ks:
        return f"alpha={task_alpha:.4g} per task"
    if len(ks) == 1:
        return (
            f"alpha={task_alpha / ks[0]:.4g} per pair = {task_alpha:.4g} per task "
            f"/ {ks[0]} model pairs, Bonferroni-corrected"
        )
    return (
        f"alpha={task_alpha / ks[-1]:.4g}-{task_alpha / ks[0]:.4g} per pair = "
        f"{task_alpha:.4g} per task / {ks[0]}-{ks[-1]} model pairs, "
        "Bonferroni-corrected"
    )


# --------------------------------------------------------------------------
# ASO
# --------------------------------------------------------------------------


def aso_matrix(wide, confidence_level, num_jobs=1, seed=1234, cache_dir=".aso_cache"):
    """eps_min matrix for one task (row vs column), cached on disk."""
    scores = {m: wide[m].values for m in aso_order(wide.columns)}
    # Bonferroni over the task's K = n(n-1)/2 model pairs, i.e. each pair is
    # tested at alpha / K (see pair_alpha). Needs deepsig >= 1.2.9; earlier
    # versions computed cl += (1 - cl) / K, which barely corrects at all.
    return _cached(
        cache_dir,
        f"{_cache_key(scores, confidence_level, seed, 'deepsig>=1.2.9')}.json",
        lambda: multi_aso(
            scores,
            confidence_level=confidence_level,
            return_df=True,
            show_progress=False,
            use_bonferroni=True,
            num_jobs=num_jobs,
            seed=seed,
        ),
    )


def compute_task_matrices(df, metric, cfg: AsoConfig, wides=None):
    """Per-task ASO matrices for one metric, Bonferroni-corrected across
    tasks (and, inside aso_matrix, across each task's model pairs). The
    single entry point every table and figure uses. Pass precomputed
    `wides` (from task_wides) to avoid rebuilding them.
    Returns (task_matrices, per-task confidence level)."""
    if wides is None:
        wides = task_wides(df, metric)
    adj_confidence = task_confidence(cfg.confidence_level, len(wides))
    task_matrices = {
        task: aso_matrix(wide, adj_confidence, cfg.jobs, cfg.seed, cfg.cache_dir)
        for task, wide in wides.items()
    }
    return task_matrices, adj_confidence


def eps_dump_table(df, metric, cfg: AsoConfig):
    """Long-format export of one metric's ASO results: one row per (task,
    ordered model pair a != b) with eps_min(a beats b), whether that counts
    as a confident win, the Bonferroni-corrected alpha the pair was tested at,
    and each side's n / mean / std over the scores that went into the test."""
    wides = task_wides(df, metric)
    task_matrices, adj_confidence = compute_task_matrices(df, metric, cfg, wides=wides)
    rows = []
    for task, matrix in task_matrices.items():
        wide = wides[task]
        alpha = pair_alpha(adj_confidence, wide.shape[1])
        for a, b in itertools.permutations(matrix.index, 2):
            eps = float(matrix.loc[a, b])
            rows.append({
                "metric": metric, "task": task, "model_a": a, "model_b": b,
                "eps_min": eps, "a_beats_b": eps < WIN_THRESHOLD,
                "alpha_pair": alpha,
                "n_a": int(wide[a].count()), "mean_a": wide[a].mean(), "std_a": wide[a].std(),
                "n_b": int(wide[b].count()), "mean_b": wide[b].mean(), "std_b": wide[b].std(),
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Cross-task aggregates (all derived from task_matrices; no new testing)
# --------------------------------------------------------------------------


def _all_models(task_matrices):
    return sorted(set().union(*[m.columns for m in task_matrices.values()]))


def summarize_across_tasks(task_matrices):
    """One row per ordered model pair (a, b): on how many of the tasks where
    both were compared a confidently beats b, and on which tasks (in
    naming.TASK_ORDER). No blended eps_min: averaging or min/max-ing eps_min
    across independent per-task tests isn't a valid statistic. The count is
    the only sound cross-task summary."""
    columns = ["model_a", "model_b", "n_confident", "n_tasks", "confident_tasks"]
    if not task_matrices:
        return pd.DataFrame(columns=columns)

    rows = []
    for a, b in itertools.permutations(_all_models(task_matrices), 2):
        eps_by_task = {
            t: m.loc[a, b] for t, m in task_matrices.items() if a in m.index and b in m.columns
        }
        if not eps_by_task:
            continue
        rows.append({
            "model_a": a,
            "model_b": b,
            "n_confident": sum(e < WIN_THRESHOLD for e in eps_by_task.values()),
            "n_tasks": len(eps_by_task),
            "confident_tasks": order_tasks(t for t, e in eps_by_task.items() if e < WIN_THRESHOLD),
        })
    return pd.DataFrame(rows, columns=columns)


def build_summary_matrices(task_matrices, add_wins_losses=True, wins_label="Wins",
                           losses_label="Losses"):
    """Square DataFrame of (n_confident, n_tasks) tuples: tasks where row
    confidently beats column / tasks compared. If add_wins_losses, appends
    two trailing columns (no matching rows): Wins(m) sums m's row,
    Losses(m) sums m's column."""
    summary = summarize_across_tasks(task_matrices)
    models = _all_models(task_matrices)
    counts = pd.DataFrame(index=models, columns=models, dtype=object)
    for row in summary.itertuples():
        counts.loc[row.model_a, row.model_b] = (row.n_confident, row.n_tasks)

    if add_wins_losses:
        counts = add_wins_losses_cols(counts, wins_label, losses_label)
    return counts


def add_wins_losses_cols(counts, wins_label="Wins", losses_label="Losses"):
    """Append 'Wins' and 'Losses' columns to a square (n_confident, n_tasks)
    matrix -- not a matching row, just two extra per-row columns."""
    models = list(counts.index)

    def sum_cells(cells):
        cells = [c for c in cells if isinstance(c, tuple)]
        return (sum(c[0] for c in cells), sum(c[1] for c in cells))

    counts = counts.copy()
    counts[wins_label] = pd.Series(
        {m: sum_cells(counts.loc[m, o] for o in models if o != m) for m in models}
    )
    counts[losses_label] = pd.Series(
        {m: sum_cells(counts.loc[o, m] for o in models if o != m) for m in models}
    )
    return counts


def build_task_win_counts(task_matrices, win_threshold=WIN_THRESHOLD):
    """Model x task: how many of the OTHER models in that task's matrix the
    model confidently beats (eps_min(model, other) < win_threshold).
    n_opponents is the per-(model, task) denominator, since not every model
    has full coverage on every task. Returns (counts, n_opponents)."""
    tasks = sorted(task_matrices)
    models = sorted(set().union(*[m.index for m in task_matrices.values()]))
    counts = pd.DataFrame(0, index=models, columns=tasks, dtype=int)
    n_opponents = pd.DataFrame(0, index=models, columns=tasks, dtype=int)

    for task, matrix in task_matrices.items():
        for a in matrix.index:
            opponents = [b for b in matrix.columns if b != a]
            n_opponents.loc[a, task] = len(opponents)
            counts.loc[a, task] = sum(1 for b in opponents if matrix.loc[a, b] < win_threshold)
    return counts, n_opponents
