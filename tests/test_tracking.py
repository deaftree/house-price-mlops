import mlflow

from src.models.tracking import train_with_mlflow
from src.models.trainer import Trainer


def test_mlflow_logs_params_metrics_and_model(synthetic_df, config, tmp_path):
    cfg = {**config,
           "model": {**config["model"], "name": "ridge"},
           "mlflow": {"enabled": True, "tracking_uri": f"sqlite:///{tmp_path}/t.db",
                      "experiment_name": "test-exp", "log_model": True}}
    run_id = train_with_mlflow(Trainer(cfg), synthetic_df)
    run = mlflow.get_run(run_id)
    assert run.data.params["model_name"] == "ridge"
    assert run.data.params["hp.alpha"] == "10.0"
    for m in ("validation_rmse", "validation_mae", "validation_r2", "train_rmse"):
        assert m in run.data.metrics
    artifacts = [a.path for a in mlflow.MlflowClient().list_artifacts(run_id)]
    assert "config" in artifacts
