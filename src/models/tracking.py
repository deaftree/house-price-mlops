"""Integrasi MLflow: log parameter, metrik training, dan artifact model."""
from __future__ import annotations

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature

from src.models.trainer import Trainer
from src.utils.config import DEFAULT_CONFIG_PATH
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _flatten(prefix: str, d: dict) -> dict:
    return {f"{prefix}.{k}": v for k, v in d.items()}


def train_with_mlflow(trainer: Trainer, df, run_name: str | None = None) -> str:
    """Latih model di dalam sebuah MLflow run. Return run_id."""
    cfg = trainer.config
    ml_cfg = cfg["mlflow"]
    mlflow.set_tracking_uri(ml_cfg["tracking_uri"])
    mlflow.set_experiment(ml_cfg["experiment_name"])
    model_name = cfg["model"]["name"]

    with mlflow.start_run(run_name=run_name or model_name) as run:
        # 1) parameter model & data
        params = {
            "model_name": model_name,
            "log_target": cfg["model"].get("log_target", True),
            "test_size": cfg["data"]["test_size"],
            "random_state": cfg["data"]["random_state"],
            "missing_threshold": cfg["data"]["missing_threshold"],
            "n_rows": len(df),
            **_flatten("hp", cfg["model"]["params"].get(model_name, {})),
        }
        mlflow.log_params(params)
        logger.info("mlflow_run_started", extra={"stage": "mlflow", "run_id": run.info.run_id,
                                                 "model": model_name})
        # 2) training + metrik
        metrics = trainer.train(df)
        for split, values in metrics.items():
            mlflow.log_metrics({f"{split}_{k}": v for k, v in values.items()})
        # 3) artifact: config + model (opsional)
        mlflow.log_artifact(str(DEFAULT_CONFIG_PATH), artifact_path="config")
        if ml_cfg.get("log_model", True):
            sample = df.drop(columns=[cfg["data"]["target"]]).head(5)
            # kolom int -> float agar signature tidak error saat ada nilai kosong
            int_cols = sample.select_dtypes("integer").columns
            sample = sample.astype({c: "float64" for c in int_cols})
            signature = infer_signature(sample, trainer.model.predict(sample))
            # cloudpickle: pipeline kita memakai class custom (ColumnCleaner)
            mlflow.sklearn.log_model(trainer.model, name="model", signature=signature,
                                     serialization_format="cloudpickle")
        logger.info("mlflow_run_finished", extra={"stage": "mlflow", "run_id": run.info.run_id})
        return run.info.run_id
