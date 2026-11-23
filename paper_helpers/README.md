# Paper helpers

Regenerate the paper's LaTeX tables: the results tables from [`../results/sweep_summary.csv`](../results/sweep_summary.csv) and the hyperparameter search space from the sweep templates in [`../finetuning/sweep_configs/templates/`](../finetuning/sweep_configs/templates/).
Run from this folder (needs `pandas` and `PyYAML`, see [`../analysis/requirements.txt`](../analysis/requirements.txt)):

```bash
cd paper_helpers
python make_latex_tables.py --mode f1        # -> results_table.tex
python make_latex_tables.py --mode destand   # -> results_table_destand.tex
python dump_sweep_ranges.py                  # -> sweep_ranges.csv (search space per task)
```

The tables use the paper's LaTeX macros (`\fonesd`, `\Fone`, `\mini`, `\base`, one macro per task such as `\ner` or `\id`, and one per setting such as `\luni`); define these in your preamble.
In the destandardised table, the delta column shows destandardised − standard F1 (negative = worse on destandardised text).

The ASO significance tables are written by [`../analysis/significance.py`](../analysis/significance.py) (`python significance.py paper`).
