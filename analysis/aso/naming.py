"""Display names, ordering, and model groupings.

Everything here is applied at *output* time only. df.model_name stays raw
through all computation, because renaming before computation would change
the ASO cache key and force a full recompute.
"""

# Raw CSV model_name -> display name / LaTeX macro used in every printed
# table and matrix.
NAME_MAP = {
    "LuxemBERT": "LuxemBERT",
    "mmBERT-base": "mmBERT",
    "encoder_base_luni": r"\luni-base",
    "encoder_mini_luni": r"\luni-mini",
    "encoder_base_ltz-e1": r"\encname-base",
    "encoder_mini_ltz-e1": r"\encname-mini",
    "encoder_base_para": r"\para-base",
    "encoder_mini_para": r"\para-mini",
    "encoder_base_diverse": r"\diverse-base",
    "encoder_mini_diverse": r"\diverse-mini",
    "encoder_base_vanilla": r"\vanilla-base",
    "encoder_mini_vanilla": r"\vanilla-mini",
}

# Plain-text labels for figures; LaTeX macros don't render in matplotlib.
# Row order in every figure still follows MODEL_ORDER.
PLOT_NAME_MAP = {
    "LuxemBERT": "LuxemBERT",
    "mmBERT-base": "mmBERT",
    "encoder_base_luni": "LUNI-base",
    "encoder_mini_luni": "LUNI-mini",
    "encoder_base_ltz-e1": "LTZ-E1-base",
    "encoder_mini_ltz-e1": "LTZ-E1-mini",
    "encoder_base_para": "PARA-base",
    "encoder_mini_para": "PARA-mini",
    "encoder_base_diverse": "DIVERSE-base",
    "encoder_mini_diverse": "DIVERSE-mini",
    "encoder_base_vanilla": "VANILLA-base",
    "encoder_mini_vanilla": "VANILLA-mini",
}

# Display order for rows/columns in every square matrix and table (mini
# group, then base group, then LuxemBERT, then mmBERT). Anything produced
# by NAME_MAP but missing from this list gets appended at the end.
MODEL_ORDER = [
    r"\luni-mini",
    r"\diverse-mini",
    r"\para-mini",
    r"\vanilla-mini",
    r"\encname-mini",
    r"\luni-base",
    r"\diverse-base",
    r"\para-base",
    r"\vanilla-base",
    r"\encname-base",
    "LuxemBERT",
    "mmBERT",
]

# Order in which models are passed to ASO. With a fixed seed, deepsig's
# bootstrap for a pair depends on which model comes first, so this order
# must not depend on the model names. It is the order used for the paper
# (alphabetical in the original internal names), so the published eps_min
# values are reproduced exactly. Models not listed are appended alphabetically.
ASO_ORDER = [
    "LuxemBERT",
    "encoder_base_luni",
    "encoder_base_diverse",
    "encoder_base_para",
    "encoder_base_vanilla",
    "encoder_base_ltz-e1",
    "encoder_mini_luni",
    "encoder_mini_diverse",
    "encoder_mini_para",
    "encoder_mini_vanilla",
    "encoder_mini_ltz-e1",
    "mmBERT-base",
]


def aso_order(models):
    pos = {m: i for i, m in enumerate(ASO_ORDER)}
    return sorted(models, key=lambda m: (pos.get(m, len(pos)), m))


# Labels ending in one of these suffixes belong to a \mini/\base group: in
# LaTeX they're split into a \multirow group column + a variant column, and
# figures leave a gap between groups. Labels without a suffix (LuxemBERT,
# mmBERT, Wins, Losses) are ungrouped.
GROUP_SUFFIXES = {"-mini": r"\mini", "-base": r"\base"}

# Column order for the model x task summary. In LaTeX each task is rendered
# as a bold macro, e.g. hc -> \textbf{\hc}. Tasks not listed here are
# appended at the end.
TASK_ORDER = ["hc", "lab", "lam", "ner", "rte", "sa", "id", "tc", "ic", "pos"]

RQ_MODELS = {
    "1": [
        "encoder_mini_vanilla",
        "encoder_mini_diverse",
        "encoder_mini_para",
        "encoder_base_vanilla",
        "encoder_base_diverse",
        "encoder_base_para",
    ],
    "2": [
        "encoder_mini_vanilla",
        "encoder_mini_ltz-e1",
        "encoder_base_vanilla",
        "encoder_base_ltz-e1",
    ],
    "3": list(ASO_ORDER),  # all models (same as no --rq)
}


def split_group_variant(label):
    for suffix, group in GROUP_SUFFIXES.items():
        if label.endswith(suffix):
            return group, label[: -len(suffix)]
    return None, label


def order_models(models, order=MODEL_ORDER):
    """Sort `models` by position in `order`; anything not in `order` is
    appended at the end (alphabetically) with a warning, so a naming
    mismatch is visible instead of silently reordering wrong."""
    models = list(models)
    known = [m for m in order if m in models]
    unknown = sorted(set(models) - set(known))
    if unknown:
        print(f"MODEL_ORDER: no position for {unknown}, appending at the end")
    return known + unknown


def order_tasks(tasks):
    tasks = list(tasks)
    return [t for t in TASK_ORDER if t in tasks] + sorted(set(tasks) - set(TASK_ORDER))


def display_name(model):
    return NAME_MAP.get(model, model)


def rename_index(obj):
    """Relabel a Series/DataFrame's index for display, keeping its existing
    order (used for outputs like ranks/records where order carries meaning,
    e.g. sorted by rank or by net wins)."""
    return obj.rename(index=NAME_MAP)


def rename_grid(df, row_order=MODEL_ORDER, col_order=None):
    """Like rename_square, but for a rectangular DataFrame whose columns are
    a superset of its rows (e.g. models + trailing Wins/Losses columns).
    col_order should list the extra column names too, or they'll just get
    appended at the end via order_models's unknown-label fallback."""
    col_order = row_order if col_order is None else col_order
    df = df.rename(index=NAME_MAP, columns=NAME_MAP)
    return df.loc[order_models(df.index, row_order), order_models(df.columns, col_order)]
