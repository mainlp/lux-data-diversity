# Fine-tuning

Hyperparameter sweeps (W&B grid search) over the ltzGLUE tasks, with 3 seeds per configuration.

## Setup

```bash
cd finetuning
python -m venv .venv && source .venv/bin/activate   # Python 3.12
pip install -r requirements.txt
wandb login
cp .env.example .env   # fill in your W&B entity and project, used by evaluate_best_sweep.py
export FT_DATA_DIR=/path/to/finetuning-data
```

## Data

The public tasks come from [ltzGLUE](https://github.com/plumaj/ltzGLUE) (commit `30b16b9`), which is byte-identical to the data used in the paper.
Download them into `$FT_DATA_DIR` with

```bash
bash download_data.sh
```

This fetches `hc`, `la` (`lab`, `lam`), `ner`, `rte`, `sa`, `id` and `tc` in their standard versions.
**POS, IC and all destandardized test sets are not public**, so the `pos` and `ic` tasks and evaluation with `--destandard` cannot be reproduced from public data.

## Running a sweep

Each task has a sweep template in `sweep_configs/templates/<task>.yaml` (tasks: `hc`, `ic`, `lab`, `lam`, `ner`, `pos`, `rte`, `sa`, `id`, `tc`).
Fill in the model (HF hub ID or local HF model directory), create the sweep, then start one agent per GPU.
Run all commands from `finetuning/`, since the agents call `finetune.py` from the current directory.

```bash
TASK=ner
MODEL=instilux/luni-mini
sed "s|{MODEL_NAME}|$MODEL|" sweep_configs/templates/$TASK.yaml > sweep_configs/${TASK}_$(basename $MODEL).yaml
wandb sweep --entity <entity> --project <project> sweep_configs/${TASK}_$(basename $MODEL).yaml   # prints the sweep ID
CUDA_VISIBLE_DEVICES=0 wandb agent <entity>/<project>/<sweep_id>   # repeat per GPU; each agent runs until the grid is exhausted
```

Every run trains the seeds 42, 123 and 456, keeps the best checkpoint per seed (validation F1, early stopping patience 3) and reports the mean validation F1 across seeds as `f1_mean`, which is the sweep's selection metric.
Runs are written to `outputs/<task>_<model>/<sweep_id>/<run_id>/seed-<seed>/`.
Only the best checkpoint per seed is kept (`best_model/`); intermediate checkpoints are deleted after training.
Every run's `best_model/` is needed until the sweep is finished and evaluated; afterwards, the runs other than the best one can be deleted.

For a quick test on a tiny data subset, run `finetune.py` directly with `--debug`, for example `WANDB_MODE=offline python finetune.py --task ner --model_name $MODEL --debug --seeds 42`.

## Evaluation

After a sweep has finished, evaluate its best run (highest `f1_mean`, looked up via the W&B API with `ENTITY`/`PROJECT` from `.env`):

```bash
python evaluate_best_sweep.py --task $TASK --model_name $MODEL --sweep_id <sweep_id>
python evaluate_best_sweep.py --task $TASK --model_name $MODEL --sweep_id <sweep_id> --destandard   # optional, needs the destandardized test sets
```

This evaluates every seed's `best_model/` of the best run on the train, validation and test splits (or the destandardized test set), writes `{split}[_destand]_metrics.json` and a classification report into each `seed-<seed>/`, and aggregates mean/std/min/max over seeds into `outputs/<task>_<model>/<sweep_id>/aggregated_metrics.json`.
Each call re-aggregates all metrics files in the best run, so after both calls `aggregated_metrics.json` contains both variants.

F1 is binary for `hc` and `rte`, macro for `sa`, `id`, `ic`, `tc`, `lab` and `lam`, span-level micro F1 (seqeval) for `ner`, and token-level macro F1 for `pos`.

Finally, collect all evaluated sweeps under `outputs/` into CSV files:

```bash
python summarize_sweeps_to_csv.py   # writes sweep_summary.csv (mean/std F1 per task, model and split, plus standard - destandard deltas) and sweep_per_seed.csv
python summarize_hyperparams_to_csv.py   # writes sweep_hyperparams.csv (hyperparameters of each sweep's best run, via the W&B API)
```

All standard deviations are sample standard deviations over the 3 seeds; deltas are standard minus destandardized F1, computed per seed.
