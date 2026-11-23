"""The win/loss figure, built from the same per-task ASO matrices as the
tables, so its counts match the pairs table's Wins/Losses exactly."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from .naming import MODEL_ORDER, NAME_MAP, PLOT_NAME_MAP, split_group_variant
from .stats import build_summary_matrices

WIN, LOSS = "#2a78d6", "#d03b3b"
INK, INK2 = "#0b0b0b", "#52514e"


def plot_counts(task_matrices):
    """Summarise task_matrices into what the figures need, rows/columns in
    MODEL_ORDER with plain-text labels:
      wins[m]   = tasks-won summed over m's row
      losses[m] = tasks-won summed down m's column
      comps[m]  = tasks compared summed over m's row (total comparisons)
      won       = square DataFrame of n_confident (row beats column)
      frac      = won / n_tasks per cell
    """
    counts = build_summary_matrices(task_matrices, add_wins_losses=False)
    pos = {d: i for i, d in enumerate(MODEL_ORDER)}
    known = sorted(
        (m for m in counts.index if NAME_MAP.get(m) in pos), key=lambda m: pos[NAME_MAP[m]]
    )
    order = known + sorted(set(counts.index) - set(known))
    counts = counts.loc[order, order]

    def get(cell, i):
        return cell[i] if isinstance(cell, tuple) else float("nan")

    won = counts.apply(lambda col: col.map(lambda c: get(c, 0))).astype(float)
    n = counts.apply(lambda col: col.map(lambda c: get(c, 1))).astype(float)
    labels = [PLOT_NAME_MAP.get(m, m) for m in order]
    won.index = won.columns = n.index = n.columns = labels
    return {
        "labels": labels,
        "won": won,
        "frac": won / n,
        "wins": won.sum(axis=1).astype(int),
        "losses": won.sum(axis=0).astype(int),
        "comps": n.sum(axis=1).astype(int),
        "n_tasks": len(task_matrices),
    }


def apply_style():
    mpl.rcParams.update(
        {
            "font.size": 8,
            "axes.edgecolor": INK2,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "pdf.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
        }
    )


def _group(label):
    return split_group_variant(label)[0]


def _row_positions(labels):
    """y positions with a small gap between the mini / base / external groups."""
    ys, y = [], 0.0
    for i, label in enumerate(labels):
        if i and _group(label) != _group(labels[i - 1]):
            y += 0.6
        ys.append(-y)
        y += 1
    return ys


def _save(fig, out_dir, name):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=220)
    plt.close(fig)
    print(f"wrote {out_dir / name}.pdf")


def plot_winloss(panels, out_dir, name):
    """One horizontal-bar panel per (title, plot_counts) pair: losses to the
    left of 0, wins to the right."""
    apply_style()
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3, 2.6), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, (title, c) in zip(axes, panels):
        y = _row_positions(c["labels"])
        w, l, comps = c["wins"].values, c["losses"].values, c["comps"].values
        total = int(comps.max())
        ax.barh(y, w, height=0.72, color=WIN, zorder=2)
        ax.barh(y, -l, height=0.72, color=LOSS, zorder=2)
        ax.axvline(0, color=INK2, lw=0.6, zorder=3)
        for yi, wi, li in zip(y, w, l):
            ax.text(wi + 1.5, yi, str(wi), va="center", ha="left", fontsize=5.5, color=INK2)
            ax.text(-li - 1.5, yi, str(li), va="center", ha="right", fontsize=5.5, color=INK2)
        lim = max(w.max(), l.max()) + 14
        ax.set_xlim(-lim, lim)
        ax.set_xticks([])
        for s in ("bottom", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(f"{title}\n{c['n_tasks']} tasks, {total} comp.", fontsize=6.8,
                     color=INK, pad=3, linespacing=1.3)
    labels = panels[0][1]["labels"]
    axes[0].set_yticks(_row_positions(labels), labels, fontsize=6.5)

    handles = [Patch(color=LOSS, label="losses"), Patch(color=WIN, label="wins")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.6, 0.02),
               ncol=len(handles), fontsize=6.5, frameon=False, handlelength=1.0,
               handletextpad=0.4, columnspacing=1.0, borderaxespad=0)
    fig.tight_layout(w_pad=0.4)
    _save(fig, out_dir, name)
