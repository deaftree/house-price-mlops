"""Skema request/response (validasi otomatis oleh Pydantic)."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class HouseFeatures(BaseModel):
    """Fitur rumah. Field wajib: 4 fitur paling penting.
    Kolom lain dari dataset Kaggle (mis. '1stFlrSF', 'KitchenQual') boleh dikirim
    sebagai field tambahan; kolom yang tidak dikirim diisi otomatis oleh pipeline."""

    model_config = ConfigDict(
        extra="allow",
        json_schema_extra={"example": {
            "MSSubClass": 60, "MSZoning": "RL", "LotArea": 8450,
            "Neighborhood": "CollgCr", "OverallQual": 7, "OverallCond": 5,
            "YearBuilt": 2003, "YearRemodAdd": 2003, "GrLivArea": 1710,
            "TotalBsmtSF": 856, "GarageCars": 2, "GarageArea": 548,
            "FullBath": 2, "BedroomAbvGr": 3, "TotRmsAbvGrd": 8, "Fireplaces": 0}},
    )

    # wajib
    LotArea: int = Field(..., gt=0, le=1_000_000, description="Luas tanah (sq ft)")
    OverallQual: int = Field(..., ge=1, le=10, description="Kualitas material/finishing 1-10")
    GrLivArea: int = Field(..., gt=0, le=20_000, description="Luas area tinggal (sq ft)")
    YearBuilt: int = Field(..., ge=1800, le=2030, description="Tahun dibangun")
    # opsional
    MSSubClass: Optional[int] = Field(None, ge=20, le=190)
    MSZoning: Optional[str] = None
    Neighborhood: Optional[str] = None
    OverallCond: Optional[int] = Field(None, ge=1, le=10)
    YearRemodAdd: Optional[int] = Field(None, ge=1800, le=2030)
    TotalBsmtSF: Optional[float] = Field(None, ge=0)
    GarageCars: Optional[int] = Field(None, ge=0, le=10)
    GarageArea: Optional[float] = Field(None, ge=0)
    FullBath: Optional[int] = Field(None, ge=0, le=10)
    BedroomAbvGr: Optional[int] = Field(None, ge=0, le=20)
    TotRmsAbvGrd: Optional[int] = Field(None, ge=0, le=30)
    Fireplaces: Optional[int] = Field(None, ge=0, le=10)


class PredictionResponse(BaseModel):
    predicted_price: float = Field(..., description="Prediksi SalePrice (USD)")
    model_name: str
    request_id: str


class BatchRequest(BaseModel):
    houses: list[HouseFeatures] = Field(..., min_length=1, max_length=100)


class BatchResponse(BaseModel):
    predictions: list[float]
    count: int
    model_name: str
    request_id: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class ErrorResponse(BaseModel):
    error: str
    detail: object | None = None
    request_id: Optional[str] = None
