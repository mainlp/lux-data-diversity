"""Rendering of the stats.* aggregates as plain text or LaTeX.

Every format_* function returns a string; nothing here runs ASO. The pairs
table expects display names already (see naming.rename_grid); the tasks
table and the wins list take raw model names and rename themselves.
"""

import pandas as pd

from .naming import display_name, order_models, order_tasks, rename_index, split_group_variant

WINS, LOSSES = "Wins", "Losses"
FORMATS = ["text", "latex"]


# --------------------------------------------------------------------------
# Generic helpers
# --------------------------------------------------------------------------


def _bold(s, fmt):
    return r"\textbf{" + s + "}" if fmt == "latex" else s


# Same white -> green scale as the F1 results tables
# (paper_helpers/make_latex_tables.py), but on a fixed [0, 1] range since
# every value colored here is already a ratio.
COLOR_MIN = (0xFF, 0xFF, 0xFF)
COLOR_MAX = (0x57, 0xBB, 0x8A)
# Losses: white -> red, the red of the delta cells in the destandardised table.
LOSS_COLOR_MAX = (0xE6, 0x7C, 0x73)


def _heat(s, t, fmt, color_max=COLOR_MAX):
    """Prefix a LaTeX cell with a \\cellcolor for strength t in [0, 1]
    (0 = white, 1 = full color_max). No-op outside LaTeX or for t=None."""
    if fmt != "latex" or t is None:
        return s
    t = max(0.0, min(1.0, t))
    hex_ = "".join(f"{round(lo + t * (hi - lo)):02X}" for lo, hi in zip(COLOR_MIN, color_max))
    return r"\cellcolor[HTML]{" + hex_ + "}" + s


def _run_lengths(keys):
    """{start_index: run_length} for each run of equal consecutive keys."""
    spans = {}
    i = 0
    while i < len(keys):
        j = i
        while j < len(keys) and keys[j] == keys[i]:
            j += 1
        spans[i] = j - i
        i = j
    return spans


def _latex_grouped_rows(df, row_models, cols):
    """Body rows for the custom LaTeX tables: a \\multirow group column
    (\\mini/\\base) + a variant column, then df's values for `cols`, with a
    \\midrule wherever the group changes."""
    groups = [split_group_variant(m)[0] for m in row_models]
    span = _run_lengths(groups)
    lines = []
    for i, m in enumerate(row_models):
        group, variant = split_group_variant(m)
        if i > 0 and group != groups[i - 1]:
            lines.append(r"\midrule")
        group_cell = (
            r"\multirow{" + str(span[i]) + "}{*}{" + group + "}" if i in span and group else ""
        )
        row_vals = " & ".join(str(df.loc[m, c]) for c in cols)
        lines.append(f"{group_cell} & {variant} & {row_vals} " + r"\\")
    return lines


# --------------------------------------------------------------------------
# pairs: model x model, tasks won
# --------------------------------------------------------------------------


def _to_latex_grid(df, row_models, col_models):
    """Custom LaTeX styled like the F1-scores table: \\multirow group column
    + variant column on the left, a \\multicolumn group header (\\mini/\\base)
    spanning the matching data columns on top, a vertical rule between
    column groups. Trailing Wins/Losses columns (no matching row) form their
    own ungrouped block, separated from LuxemBERT/mmBERT by a rule."""

    def group_key(c):
        # Wins/Losses always start a new column block even though they show
        # no group label: distinct key, same (empty) label.
        return "\x00wins_losses" if c in (WINS, LOSSES) else split_group_variant(c)[0]

    col_span = _run_lengths([group_key(c) for c in col_models])
    col_labels = [split_group_variant(c)[0] for c in col_models]
    col_format = "ll" + "".join("|" + "c" * col_span[i] for i in sorted(col_span))

    group_cells = ["", ""]
    for i in sorted(col_span):
        length = col_span[i]
        text = col_labels[i] or ""
        fmt_spec = "c" if i + length == len(col_models) else "c|"
        group_cells.append(
            r"\multicolumn{" + str(length) + "}{" + fmt_spec + "}{" + text + "}"
            if length > 1
            else text
        )

    variant_labels = [split_group_variant(c)[1] for c in col_models]
    if len(col_models) > 8:
        variant_labels = [
            v if c in (WINS, LOSSES) else r"\rotatebox{90}{" + v + "}"
            for c, v in zip(col_models, variant_labels)
        ]

    lines = [
        r"\begin{tabular}{" + col_format + "}",
        " & ".join(group_cells) + r" \\",
        " & ".join(["", "", *variant_labels]) + r" \\",
        r"\midrule",
        *_latex_grouped_rows(df, row_models, col_models),
        r"\bottomrule",
        r"\end{tabular}",
    ]
    return "\n".join(lines)


def _ratio(val):
    if val is None:
        return None
    n_confident, n_tasks = val
    return n_confident / n_tasks if n_tasks else None


def _best_in_column(counts, col, pick):
    """Row whose (n, total) ratio in `col` is picked by `pick` (max/min);
    ties go to whichever row comes first."""
    if col not in counts.columns:
        return None
    ratios = {m: r for m in counts.index if (r := _ratio(counts.loc[m, col])) is not None}
    return pick(ratios, key=ratios.get) if ratios else None


def format_pairs_table(counts, fmt="text"):
    """Cell = tasks on which the row model confidently beats the column model
    / tasks compared (from stats.build_summary_matrices), plus Wins (row sum)
    and Losses (column sum). The highest Wins and lowest Losses ratio are
    bolded. LaTeX cells are shaded white -> green by the won/compared ratio;
    Losses are shaded white -> red by the lost/compared ratio."""
    best = {
        WINS: _best_in_column(counts, WINS, max),
        LOSSES: _best_in_column(counts, LOSSES, min),
    }

    def cell(a, b):
        if a == b:
            return ""
        val = counts.loc[a, b]
        if val is None:
            return ""
        n_confident, n_tasks = val
        s = f"{n_confident}/{n_tasks}"
        if b in best and a == best[b]:
            s = _bold(s, fmt)
        return _heat(s, _ratio(val), fmt, LOSS_COLOR_MAX if b == LOSSES else COLOR_MAX)

    rows, cols = list(counts.index), list(counts.columns)
    df = pd.DataFrame({c: [cell(m, c) for m in rows] for c in cols}, index=rows)
    return _to_latex_grid(df, rows, cols) if fmt == "latex" else df.to_string()


# --------------------------------------------------------------------------
# tasks: model x task, opponents beaten
# --------------------------------------------------------------------------


def _to_latex_task_grid(df, row_models, col_tasks):
    """Model x task LaTeX: rows grouped by \\mini/\\base like the other
    tables, plain task columns (rendered as bold task macros)."""
    task_cells = [r"\textbf{" + "\\" + t + "}" for t in col_tasks]
    lines = [
        r"\begin{tabular}{" + "ll|" + "c" * len(col_tasks) + "}",
        r"\toprule",
        " & ".join(["", "", *task_cells]) + r" \\",
        r"\midrule",
        *_latex_grouped_rows(df, row_models, col_tasks),
        r"\bottomrule",
        r"\end{tabular}",
    ]
    return "\n".join(lines)


def format_tasks_table(counts, n_opponents, fmt="text"):
    """m/n cells (opponents confidently beaten / opponents compared), from
    stats.build_task_win_counts. Bold = that task's tied-best model(s);
    LaTeX cells shaded green by m/n. All-zero columns get no bold.
    Takes RAW model names."""
    counts = rename_index(counts)
    n_opponents = rename_index(n_opponents)
    models = order_models(counts.index)
    tasks = order_tasks(counts.columns)

    def ratio(m, t):
        n = n_opponents.loc[m, t]
        return counts.loc[m, t] / n if n else None

    col_best = {}
    for t in tasks:
        ratios = [r for m in models if (r := ratio(m, t)) is not None]
        if ratios and max(ratios) > 0:
            col_best[t] = max(ratios)

    def cell(m, t):
        n = n_opponents.loc[m, t]
        if n == 0:
            return ""
        s = f"{counts.loc[m, t]}/{n}"
        if t in col_best and ratio(m, t) == col_best[t]:
            s = _bold(s, fmt)
        return _heat(s, ratio(m, t), fmt)

    df = pd.DataFrame({t: [cell(m, t) for m in models] for t in tasks}, index=models)
    return _to_latex_task_grid(df, models, tasks) if fmt == "latex" else df.to_string()


# --------------------------------------------------------------------------
# wins: which tasks each model beats each other model on
# --------------------------------------------------------------------------


def format_wins_list(summary, fmt="text"):
    """One line per ordered pair (a, b) where a confidently beats b on at
    least one task, from stats.summarize_across_tasks: "a > b: k/n (tasks)".
    LaTeX uses the paper's model and task macros. Rows are ordered by
    naming.MODEL_ORDER for a, then b. Takes RAW model names."""
    summary = summary[summary.n_confident > 0]
    pos = {m: i for i, m in enumerate(order_models({display_name(m) for m in
                                                    set(summary.model_a) | set(summary.model_b)}))}
    summary = summary.assign(
        _a=summary.model_a.map(lambda m: pos[display_name(m)]),
        _b=summary.model_b.map(lambda m: pos[display_name(m)]),
    ).sort_values(["_a", "_b"])

    def task(t):
        return "\\" + t if fmt == "latex" else t

    lines = []
    for r in summary.itertuples():
        a, b = (display_name(r.model_a), display_name(r.model_b)) if fmt == "latex" else (r.model_a, r.model_b)
        tasks = ", ".join(task(t) for t in r.confident_tasks)
        lines.append(f"{a} > {b}: {r.n_confident}/{r.n_tasks} ({tasks})")
    return "\n".join(lines)
