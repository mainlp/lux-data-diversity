from typing import Dict, Any


GLOBAL_TRAINING_ARGS: Dict[str, Any] = {
    "eval_strategy": "epoch",
    "save_strategy": "epoch",
    "learning_rate": 5e-5,
    "per_device_train_batch_size": 8,
    "per_device_eval_batch_size": 16,
    "num_train_epochs": 3,
    "weight_decay": 0.0,
    "warmup_ratio": 0.0,
    "logging_steps": 50,
    "load_best_model_at_end": True,
    "metric_for_best_model": "f1",
    "greater_is_better": True,
    "seed": 42,
}

EARLY_STOPPING_PATIENCE = 3
BASE_OUTPUT_DIR = "./outputs"
