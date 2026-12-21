"""Entry point training.

Contoh:
  python -m src.train                      # model default dari config
  python -m src.train --model ridge
  python -m src.train --all                # latih semua model (3 MLflow run)
  python -m src.train --no-mlflow
"""
from __future__ import annotations

import argparse
import copy

from src.data.data_loader import load_csv
from src.models.model import available_models
from src.models.trainer import Trainer
from src.utils.config import load_config, resolve_path
from src.utils.logger import get_logger, setup_logging

logger = get_logger(__name__)


def run(config: dict, df, use_mlflow: bool, save: bool = True) -> dict:
    trainer = Trainer(config)
    if use_mlflow:
        from src.models.tracking import train_with_mlflow  # lazy: butuh paket mlflow

        train_with_mlflow(trainer, df)
    else:
        trainer.train(df)
    if save:
        trainer.save()
    return trainer.metrics


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description="Train house price model")
    parser.add_argument("--config", default=None)
    parser.add_argument("--data", default=None, help="override path train.csv")
    parser.add_argument("--model", default=None, choices=available_models())
    parser.add_argument("--all", action="store_true", help="latih semua model")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args(argv)

    config = copy.deepcopy(load_config(args.config))
    log_cfg = config["logging"]
    setup_logging(log_cfg["level"], log_cfg["json"], str(resolve_path(log_cfg["log_file"])))
    use_mlflow = config["mlflow"]["enabled"] and not args.no_mlflow

    df = load_csv(args.data or resolve_path(config["paths"]["train_data"]))
    names = available_models() if args.all else [args.model or config["model"]["name"]]
    results = {}
    for name in names:
        cfg = copy.deepcopy(config)
        cfg["model"]["name"] = name
        # saat --all, hanya model default (config) yang disimpan untuk API
        results[name] = run(cfg, df, use_mlflow, save=(not args.all or name == config["model"]["name"]))
    return results


if __name__ == "__main__":
    main()
