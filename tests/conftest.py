import numpy as np
import pandas as pd
import pytest

from src.utils.config import load_config


@pytest.fixture(scope="session")
def config():
    return load_config()


@pytest.fixture()
def synthetic_df():
    """Data sintetis berbentuk mirip House Prices (untuk unit test)."""
    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame({
        "Id": np.arange(1, n + 1),
        "MSSubClass": rng.choice([20, 60, 120], n),
        "LotArea": rng.integers(3000, 20000, n),
        "OverallQual": rng.integers(1, 11, n),
        "GrLivArea": rng.integers(500, 3500, n),
        "YearBuilt": rng.integers(1900, 2010, n),
        "Neighborhood": rng.choice(["NAmes", "CollgCr", "OldTown", "Edwards"], n),
        "PoolQC": [None] * n,  # 100% kosong -> harus dibuang
        "LotFrontage": np.where(rng.random(n) < 0.15, np.nan, rng.integers(30, 120, n)),
    })
    price = 20000 + 15000 * df.OverallQual + 60 * df.GrLivArea + rng.normal(0, 8000, n)
    df["SalePrice"] = price.clip(lower=30000).round()
    return df
