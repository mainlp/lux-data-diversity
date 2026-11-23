"""LaTeX results tables (standard test F1, and destandardised F1 + delta)
from sweep_summary.csv.

    python make_latex_tables.py ../results/sweep_summary.csv --mode f1
    python make_latex_tables.py ../results/sweep_summary.csv --mode destand
    python make_latex_tables.py ../results/embedding_alignment.csv --mode alignment

Cells use the paper's macros (\\fonesd, \\Fone, one macro per task and
setting); define them in the LaTeX preamble.
"""

import argparse
import sys

import pandas as pd

TASKS_F1 = ["hc", "lab", "lam", "ner", "rte", "sa", "id", "tc", "ic", "pos"]
TASKS_DESTAND = ["hc", "ner", "rte", "sa", "id", "tc", "ic", "pos"]
TASK_MACRO = {t: f"\\{t}" for t in TASKS_F1}

SETTING_ORDER = ["luni", "diverse", "para", "vanilla", "ltz-e1"]
SETTING_MACRO = {
    "luni": r"\luni",
    "diverse": r"\diverse",
    "para": r"\para",
    "vanilla": r"\vanilla",
    "ltz-e1": r"\textsc{ltz-E1}",
}

GROUP_LABEL = {"mini": r"\mini", "base": r"\base"}

COLOR_MIN = (0xFF, 0xFF, 0xFF)
COLOR_MAX = (0x57, 0xBB, 0x8A)

DELTA_COLOR_LOW = (0xE6, 0x7C, 0x73)
DELTA_COLOR_HIGH = (0xFF, 0xFF, 0xFF)


def lerp_color(value, vmin, vmax, cmin=COLOR_MIN, cmax=COLOR_MAX):
    """Linearly interpolate an RGB hex color between cmin and cmax for `value`
    scaled between vmin and vmax (Google Sheets 2-color scale semantics)."""
    if vmax == vmin:
        t = 1.0
    else:
        t = (value - vmin) / (vmax - vmin)
    t = max(0.0, min(1.0, t))
    r = round(cmin[0] + t * (cmax[0] - cmin[0]))
    g = round(cmin[1] + t * (cmax[1] - cmin[1]))
    b = round(cmin[2] + t * (cmax[2] - cmin[2]))
    return f"{r:02X}{g:02X}{b:02X}"


def fmt_cell(mean, std, color_hex=None):
    if mean is None or pd.isna(mean):
        return "--"
    mean_s = f"{mean * 100:.1f}"
    std_s = f"{std * 100:.1f}" if (std is not None and not pd.isna(std)) else "0.0"
    cell = f"\\fonesd{{{mean_s}}}{{{std_s}}}"
    if color_hex is not None:
        cell = f"\\cellcolor[HTML]{{{color_hex}}}{cell}"
    return cell


def fmt_delta_cell(mean, color_hex=None):
    if mean is None or pd.isna(mean):
        return "--"
    val = mean * 100
    rounded = round(val, 1)
    if rounded == 0.0:
        text = "0.0"
    else:
        sign = "+" if rounded > 0 else "-"
        text = f"{sign}{abs(rounded):.1f}"
    cell = f"${text}$"
    if color_hex is not None:
        cell = f"\\cellcolor[HTML]{{{color_hex}}}{cell}"
    return cell


def build_table_f1(df):
    df = df[["task", "model_name", "test_f1_mean", "test_f1_std"]].copy()

    lookup = {}
    for _, row in df.iterrows():
        lookup[(row["task"], row["model_name"])] = (
            row["test_f1_mean"],
            row["test_f1_std"],
        )

    minmax = {}
    for task in TASKS_F1:
        vals = []
        for (t, _), (mean, _) in lookup.items():
            if t != task:
                continue
            if mean is None or pd.isna(mean):
                continue
            vals.append(mean)
        if vals:
            minmax[task] = (min(vals), max(vals))
        else:
            minmax[task] = (0.0, 1.0)

    def get(task, model_name):
        return lookup.get((task, model_name), (None, None))

    def colored_cell(task, model_name):
        mean, std = get(task, model_name)
        if mean is None or pd.isna(mean):
            return "--"
        vmin, vmax = minmax[task]
        color = lerp_color(mean, vmin, vmax)
        return fmt_cell(mean, std, color)

    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\resizebox{\textwidth}{!}{%")
    ncols = "c" * len(TASKS_F1)
    lines.append(r"\begin{tabular}{ll" + ncols + "}")
    lines.append(r"\toprule")
    header = (
        r"\textbf{} & \textbf{Variant} & "
        + " & ".join(f"\\textbf{{{TASK_MACRO[t]}}}" for t in TASKS_F1)
        + r" \\"
    )
    lines.append(header)
    lines.append(r"\midrule")

    for group in ["mini", "base"]:
        prefix = "encoder_" + group + "_"
        lines.append(
            r"\multirow{" + str(len(SETTING_ORDER)) + "}{*}{" + GROUP_LABEL[group] + "}"
        )
        for setting in SETTING_ORDER:
            model_name = prefix + setting
            row_cells = [colored_cell(task, model_name) for task in TASKS_F1]
            row_label = SETTING_MACRO[setting]
            row_str = f" & {row_label} & " + " & ".join(row_cells) + r" \\"
            lines.append(row_str)
        lines.append(r"\midrule")

    lines.append(r"\multirow{2}{*}{}")
    for model_name, disp in [("LuxemBERT", "LuxemBERT"), ("mmBERT-base", "mmBERT")]:
        row_cells = [colored_cell(task, model_name) for task in TASKS_F1]
        row_str = f" & {disp} & " + " & ".join(row_cells) + r" \\"
        lines.append(row_str)

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}%")
    lines.append(r"}")
    lines.append(
        r"\caption{Test \Fone scores (\fonesd{mean}{std} over three seeds) across tasks and models.}"
    )
    lines.append(r"\label{tab:results}")
    lines.append(r"\end{table*}")

    return "\n".join(lines)


def build_table_destand(df):
    cols = [
        "task",
        "model_name",
        "test_destand_f1_mean",
        "test_destand_f1_std",
        "test_delta_mean",
        "test_delta_std",
    ]
    df = df[cols].copy()

    lookup = {}
    for _, row in df.iterrows():
        delta_mean = row["test_delta_mean"]
        lookup[(row["task"], row["model_name"])] = (
            row["test_destand_f1_mean"],
            row["test_destand_f1_std"],
            -delta_mean if pd.notna(delta_mean) else delta_mean,
            row["test_delta_std"],
        )

    f1_minmax = {}
    delta_minmax = {}
    for task in TASKS_DESTAND:
        f1_vals, delta_vals = [], []
        for (t, _), (f1m, _, dm, _) in lookup.items():
            if t != task:
                continue
            if f1m is not None and not pd.isna(f1m):
                f1_vals.append(f1m)
            if dm is not None and not pd.isna(dm):
                delta_vals.append(dm)
        f1_minmax[task] = (min(f1_vals), max(f1_vals)) if f1_vals else (0.0, 1.0)
        delta_minmax[task] = (
            (min(delta_vals), max(delta_vals)) if delta_vals else (0.0, 1.0)
        )

    def get(task, model_name):
        return lookup.get((task, model_name), (None, None, None, None))

    def colored_pair(task, model_name):
        f1m, f1s, dm, ds = get(task, model_name)
        if f1m is None or pd.isna(f1m):
            f1_cell = "--"
        else:
            vmin, vmax = f1_minmax[task]
            f1_cell = fmt_cell(
                f1m, f1s, lerp_color(f1m, vmin, vmax, COLOR_MIN, COLOR_MAX)
            )
        if dm is None or pd.isna(dm):
            delta_cell = "--"
        else:
            vmin, vmax = delta_minmax[task]
            delta_color = lerp_color(dm, vmin, vmax, DELTA_COLOR_LOW, DELTA_COLOR_HIGH)
            delta_cell = fmt_delta_cell(dm, delta_color)
        return f1_cell, delta_cell

    n_tasks = len(TASKS_DESTAND)
    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\resizebox{\textwidth}{!}{%")
    ncols = "c" * (2 * n_tasks)
    lines.append(r"\begin{tabular}{ll" + ncols + "}")
    lines.append(r"\toprule")

    header1 = (
        r"\textbf{} & \textbf{Variant}"
        + "".join(
            f"\n  & \\multicolumn{{2}}{{c}}{{\\textbf{{{TASK_MACRO[t]}}}}}"
            for t in TASKS_DESTAND
        )
        + r" \\"
    )
    lines.append(header1)

    cmidrules = "".join(
        f"\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(n_tasks)
    )
    lines.append(cmidrules)

    header2 = " & & " + " & ".join([r"\Fone & $\Delta$"] * n_tasks) + r" \\"
    lines.append(header2)
    lines.append(r"\midrule")

    for group in ["mini", "base"]:
        prefix = "encoder_" + group + "_"
        lines.append(r"\multirow{" + str(len(SETTING_ORDER)) + "}{*}{" + GROUP_LABEL[group] + "}")
        for setting in SETTING_ORDER:
            model_name = prefix + setting
            row_label = SETTING_MACRO[setting]
            cell_parts = []
            for task in TASKS_DESTAND:
                f1_cell, delta_cell = colored_pair(task, model_name)
                cell_parts.append(f1_cell)
                cell_parts.append(delta_cell)
            row_str = f" & {row_label}\n  & " + "\n  & ".join(cell_parts) + r" \\"
            lines.append(row_str)
        lines.append(r"\midrule")

    lines.append(r"\multirow{2}{*}{}")
    for model_name, disp in [("LuxemBERT", "LuxemBERT"), ("mmBERT-base", "mmBERT")]:
        cell_parts = []
        for task in TASKS_DESTAND:
            f1_cell, delta_cell = colored_pair(task, model_name)
            cell_parts.append(f1_cell)
            cell_parts.append(delta_cell)
        row_str = f"& {disp} & " + " & ".join(cell_parts) + r" \\"
        lines.append(row_str)

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}%")
    lines.append(r"}")
    lines.append(
        r"\caption{\Fone scores for destandardised test data (\fonesd{mean}{std} over three seeds) "
        r"and delta to standard test performance across tasks and models. "
        r"\rte and \id result in some positive deltas, likely due to the higher variance for these tasks.}"
    )
    lines.append(r"\label{tab:results_destand}")
    lines.append(r"\end{table*}")

    return "\n".join(lines)


ALIGN_SETTINGS = ["luni", "diverse", "para", "vanilla"]
# (csv column, header); recall@k = standard form or variant, std_recall@k = standard only
ALIGN_COLS = [
    ("recall@1", r"R\textsubscript{any}@1"),
    ("recall@10", r"R\textsubscript{any}@10"),
    ("std_recall@1", r"R\textsubscript{std}@1"),
    ("std_recall@10", r"R\textsubscript{std}@10"),
]


def build_table_alignment(df, carrier="mean"):
    df = df[df["carrier"] == carrier].set_index("model")
    models = [f"encoder_{g}_{s}" for g in ["mini", "base"] for s in ALIGN_SETTINGS]
    minmax = {c: (df.loc[models, c].min(), df.loc[models, c].max()) for c, _ in ALIGN_COLS}

    def cell(model, col):
        val = df.loc[model, col]
        color = lerp_color(val, *minmax[col])
        return f"\\cellcolor[HTML]{{{color}}}{val:.1f}"

    lines = [
        r"\begin{table}[ht]",
        r"\scriptsize",
        r"\begin{tabular}{p{6pt}l" + "r" * len(ALIGN_COLS) + "}",
        r"\toprule",
        r"\textbf{} & \textbf{Variant} & "
        + " & ".join(f"\\textbf{{{h}}}" for _, h in ALIGN_COLS)
        + r" \\",
        r"\midrule",
    ]
    for i, group in enumerate(["mini", "base"]):
        if i:
            lines.append(r"\midrule")
        lines.append(
            f"\\multirow{{{len(ALIGN_SETTINGS)}}}{{*}}{{\\rotatebox{{90}}{{{GROUP_LABEL[group]}}}}}"
        )
        for setting in ALIGN_SETTINGS:
            model = f"encoder_{group}_{setting}"
            cells = " & ".join(cell(model, c) for c, _ in ALIGN_COLS)
            lines.append(f" & {SETTING_MACRO[setting]} & {cells} \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Retrieval scores (in \%) for the variant embeddings. "
        r"R\textsubscript{any}@1/R\textsubscript{any}@10 denote recall of the standard form "
        r"\emph{or variant} in the top 1/10 results, R\textsubscript{std}@1/R\textsubscript{std}@10 "
        r"denote recall of the standard form only.}\label{tab:word-alignment}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_path", nargs="?", default=None)
    ap.add_argument("-o", "--output", default=None)
    ap.add_argument(
        "--mode",
        choices=["f1", "destand", "alignment"],
        default="f1",
        help="f1: standard test F1 table (default). "
        "destand: destandardised F1 + delta table. "
        "alignment: word embedding alignment table from embedding_alignment.csv.",
    )
    ap.add_argument(
        "--carrier",
        default="mean",
        help="alignment mode: carrier phrase row to report (default: mean over carriers).",
    )
    args = ap.parse_args()

    csv_path = args.csv_path or (
        "../results/embedding_alignment.csv"
        if args.mode == "alignment"
        else "../results/sweep_summary.csv"
    )
    output = args.output or {
        "f1": "results_table.tex",
        "destand": "results_table_destand.tex",
        "alignment": "alignment_table.tex",
    }[args.mode]

    df = pd.read_csv(csv_path)
    if args.mode == "f1":
        table = build_table_f1(df)
    elif args.mode == "destand":
        table = build_table_destand(df)
    else:
        table = build_table_alignment(df, args.carrier)

    with open(output, "w") as f:
        f.write(table + "\n")

    print(table)
    print(f"\n% Written to {output}", file=sys.stderr)


if __name__ == "__main__":
    main()
