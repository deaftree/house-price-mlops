"""FastAPI: serving model + structured logging + metrik Prometheus.

Jalankan:  uvicorn src.api.main:app --reload
Dokumentasi interaktif: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import json
import time
import uuid
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException
from prometheus_client import (CONTENT_TYPE_LATEST, Counter, Gauge, Histogram,
                               generate_latest)

from src.api.schemas import (BatchRequest, BatchResponse, ErrorResponse,
                             HealthResponse, HouseFeatures, PredictionResponse)
from src.models.trainer import load_model
from src.utils.config import load_config, resolve_path
from src.utils.logger import get_logger, setup_logging

logger = get_logger("api")

# ---- metrik monitoring (dibaca Prometheus lewat GET /metrics) ----
REQUESTS = Counter("http_requests_total", "Jumlah request HTTP", ["method", "path", "status"])
LATENCY = Histogram("http_request_duration_seconds", "Latensi request (detik)", ["path"])
PREDICTIONS = Counter("predictions_total", "Jumlah prediksi yang dihasilkan")
PREDICTION_ERRORS = Counter("prediction_errors_total", "Jumlah prediksi gagal")
PREDICTED_PRICE = Histogram("predicted_price_usd", "Sebaran harga prediksi",
                            buckets=(50e3, 100e3, 150e3, 200e3, 300e3, 400e3, 600e3, 1e6))
MODEL_LOADED = Gauge("model_loaded", "1 jika model termuat")


def create_app(config: dict | None = None, model=None) -> FastAPI:
    config = config or load_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        log_cfg = config["logging"]
        setup_logging(log_cfg["level"], log_cfg["json"], str(resolve_path(log_cfg["log_file"])))
        app.state.model = model
        if app.state.model is None:
            try:
                app.state.model = load_model(config)
                logger.info("model_loaded", extra={"stage": "startup"})
            except FileNotFoundError as e:
                logger.error("model_not_found", extra={"stage": "startup", "error": str(e)})
        MODEL_LOADED.set(1 if app.state.model is not None else 0)
        yield

    app = FastAPI(title="House Price Prediction API", version="1.0.0", lifespan=lifespan)
    app.state.model = model
    model_name = config["model"]["name"]

    # ---------- middleware: request id + logging + metrik ----------
    @app.middleware("http")
    async def observe(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        request.state.request_id = request_id
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["x-request-id"] = request_id
            return response
        finally:
            duration = time.perf_counter() - start
            route = request.scope.get("route")
            path = getattr(route, "path", "unmatched")
            REQUESTS.labels(request.method, path, str(status)).inc()
            LATENCY.labels(path).observe(duration)
            if path != "/metrics":
                logger.info("http_request", extra={
                    "stage": "request", "request_id": request_id, "method": request.method,
                    "path": request.url.path, "status": status,
                    "latency_ms": round(duration * 1000, 2)})

    # ---------- error handling ----------
    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError):
        errors = [{"field": ".".join(str(p) for p in e["loc"][1:]) or "body",
                   "message": e["msg"]} for e in exc.errors()]
        logger.warning("validation_error", extra={
            "stage": "request", "request_id": request.state.request_id, "errors": errors})
        return JSONResponse(status_code=422, content=ErrorResponse(
            error="validation_error", detail=errors,
            request_id=request.state.request_id).model_dump())

    @app.exception_handler(StarletteHTTPException)
    async def http_handler(request: Request, exc: StarletteHTTPException):
        return JSONResponse(status_code=exc.status_code, content=ErrorResponse(
            error=str(exc.detail), request_id=getattr(request.state, "request_id", None)
        ).model_dump())

    @app.exception_handler(Exception)
    async def unhandled_handler(request: Request, exc: Exception):
        logger.exception("unhandled_error", extra={
            "stage": "request", "request_id": getattr(request.state, "request_id", None)})
        return JSONResponse(status_code=500, content=ErrorResponse(
            error="internal_server_error",
            request_id=getattr(request.state, "request_id", None)).model_dump())

    # ---------- helper ----------
    def _predict(request: Request, items: list[HouseFeatures]) -> list[float]:
        mdl = request.app.state.model
        if mdl is None:
            raise HTTPException(status_code=503, detail="Model belum dimuat. Jalankan training dulu.")
        df = pd.DataFrame([i.model_dump() for i in items])
        t0 = time.perf_counter()
        try:
            preds = [round(float(p), 2) for p in mdl.predict(df)]
        except Exception:
            PREDICTION_ERRORS.inc()
            logger.exception("prediction_failed", extra={
                "stage": "predict", "request_id": request.state.request_id})
            raise HTTPException(status_code=500, detail="Prediksi gagal diproses.")
        PREDICTIONS.inc(len(preds))
        for p in preds:
            PREDICTED_PRICE.observe(p)
        logger.info("prediction_made", extra={
            "stage": "predict", "request_id": request.state.request_id, "model": model_name,
            "n_items": len(preds), "n_features_sent": len(items[0].model_dump(exclude_none=True)),
            "predicted_prices": preds if len(preds) <= 5 else preds[:5],
            "inference_ms": round((time.perf_counter() - t0) * 1000, 2)})
        return preds

    # ---------- endpoints ----------
    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health(request: Request):
        return HealthResponse(status="ok", model_loaded=request.app.state.model is not None)

    @app.get("/model-info", tags=["system"])
    def model_info():
        metrics_path = resolve_path(config["paths"]["metrics_file"])
        metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else None
        return {"model_name": model_name, "target": config["data"]["target"],
                "log_target": config["model"].get("log_target", True), "metrics": metrics}

    @app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
    def predict(payload: HouseFeatures, request: Request):
        price = _predict(request, [payload])[0]
        return PredictionResponse(predicted_price=price, model_name=model_name,
                                  request_id=request.state.request_id)

    @app.post("/predict/batch", response_model=BatchResponse, tags=["prediction"])
    def predict_batch(payload: BatchRequest, request: Request):
        preds = _predict(request, payload.houses)
        return BatchResponse(predictions=preds, count=len(preds), model_name=model_name,
                             request_id=request.state.request_id)

    @app.get("/metrics", tags=["system"], include_in_schema=False)
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
