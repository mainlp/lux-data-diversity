import os
import wandb
from constants import BASE_OUTPUT_DIR
from utils import get_run_dir


def get_best_run(
    sweep_id: str,
    entity: str,
    project: str,
):
    api = wandb.Api()
    sweep = api.sweep(f"{entity}/{project}/{sweep_id}")

    runs = sweep.runs
    if not runs:
        raise ValueError(f"No runs found for sweep {sweep_id}")

    metric_name = sweep.config.get("metric", {}).get("name", "f1_mean")
    goal = sweep.config.get("metric", {}).get("goal", "maximize")

    best_run = None
    best_value = float("-inf") if goal == "maximize" else float("inf")

    for run in runs:
        if run.state != "finished":
            continue
        value = run.summary.get(metric_name)
        if value is None:
            continue

        if (goal == "maximize" and value > best_value) or (
            goal != "maximize" and value < best_value
        ):
            best_value = value
            best_run = run

    if best_run is None:
        raise ValueError(f"No successful runs found for sweep {sweep_id}")
    return best_run


def get_best_run_dir(
    sweep_id: str,
    entity: str,
    project: str,
    task: str,
    model_name: str,
    base_output_dir: str = BASE_OUTPUT_DIR,
) -> str:
    best_run = get_best_run(sweep_id, entity, project)

    run_dir = get_run_dir(
        task,
        model_name,
        base_output_dir=base_output_dir,
        run_id=best_run.id,
        sweep_id=sweep_id,
    )

    if not os.path.exists(run_dir):
        exit(f"No best model found in {run_dir}, exiting.")
    return run_dir
