"""Entry point container: latih model kalau belum ada, lalu jalankan API.

    python -m src.serve
"""
from __future__ import annotations

import sys

import uvicorn

from src.models.trainer import load_model
from src.train import main as train_main
from src.utils.config import load_config
from src.utils.logger import get_logger, setup_logging

logger = get_logger("serve")


def ensure_model() -> None:
    config = load_config()
    log_cfg = config["logging"]
    setup_logging(log_cfg["level"], log_cfg["json"])
    try:
        load_model(config)
        logger.info("model_found", extra={"stage": "startup"})
    except FileNotFoundError:
        logger.info("model_missing_training_now", extra={"stage": "startup"})
        try:
            train_main(["--no-mlflow"])
        except Exception as exc:  # data tidak ada / tidak valid
            logger.error("startup_training_failed", extra={"stage": "startup", "error": str(exc)})
            sys.exit(1)


if __name__ == "__main__":
    ensure_model()
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000)
