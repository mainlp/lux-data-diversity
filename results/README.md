# Results

The fine-tuning results reported in the paper, in the format written by [`../finetuning/summarize_sweeps_to_csv.py`](../finetuning/summarize_sweeps_to_csv.py) and [`../finetuning/summarize_hyperparams_to_csv.py`](../finetuning/summarize_hyperparams_to_csv.py).
The scripts in [`../analysis/`](../analysis/) read them by default.

| file | content |
|---|---|
| `sweep_per_seed.csv` | F1 of the best run of every sweep, per task, model, variant (`standard`/`destandard`), split and seed |
| `sweep_summary.csv` | mean and sample std over the 3 seeds; `delta` = standard − destandardised F1, per seed |
| `sweep_hyperparams.csv` | hyperparameters of the selected (best) run per task and model |
| `embedding_alignment.csv` | word-level embedding alignment (recall@1/10, std_recall@1/10 in %) per model and carrier phrase, plus a `mean` row per model averaging the metrics over the three carriers; written by [`../analysis/analyze_embedding_alignment.py`](../analysis/analyze_embedding_alignment.py) |
| `aso/` | ASO significance results, written by `python significance.py paper` in [`../analysis/`](../analysis/) from `sweep_per_seed.csv` |

Models are `encoder_{mini,base}_<setting>` with settings `luni`, `diverse`, `para`, `vanilla`, `ltz-e1`, plus the baselines `LuxemBERT` and `mmBERT-base`.
The baselines use the ltzGLUE hyperparameters, except on `pos` and `ic` (not part of ltzGLUE), where they were swept like the other models.
Destandardised scores exist for all tasks except `lab` and `lam`.

In `aso/`, for each research question (`rq1`: `vanilla`/`diverse`/`para`, `rq2`: `vanilla`/`ltz-e1`, `rq3`: all models) and metric (`standard_f1`, `destandard_f1`):

| file | content |
|---|---|
| `rq<N>_<metric>_pairs.tex` | model × model: tasks on which the row model confidently beats the column model / tasks compared, plus Wins and Losses |
| `rq<N>_<metric>_tasks.tex` | model × task: opponents the model confidently beats / opponents compared |
| `rq<N>_<metric>_wins.txt` | per model pair, the tasks on which one confidently beats the other |
| `eps_min_rq<N>.csv` | every eps_min (both metrics), with the per-pair alpha and each model's n / mean / std |
| `aso_winloss.{pdf,png}` | win/loss figure over all models (`rq3`), standard and destandardised panels |

"Confidently beats" = eps_min < 0.2 at the Bonferroni-corrected level noted in each file's first line. The LaTeX files use the paper's macros (see [`../paper_helpers/`](../paper_helpers/)).
