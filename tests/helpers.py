import numpy as np
import pandas as pd


def make_returns(n_days: int = 500, n_assets: int = 4, seed: int = 0) -> pd.DataFrame:
    """Retornos diarios sintéticos, correlacionados y con medias distintas."""
    rng = np.random.default_rng(seed)
    market = rng.normal(0.0004, 0.01, n_days)
    cols = {}
    for i in range(n_assets):
        beta = 0.5 + 0.4 * i
        cols[f"A{i}"] = 0.0001 * i + beta * market + rng.normal(0, 0.005 + 0.002 * i, n_days)
    index = pd.bdate_range("2022-01-03", periods=n_days)
    return pd.DataFrame(cols, index=index)


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv().encode()
