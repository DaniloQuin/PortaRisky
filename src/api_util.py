"""Validaciones previas a la optimización, usadas por el endpoint de la API.

Cada función lanza ``HTTPException`` con un mensaje descriptivo si la entrada
no es válida: 400 para archivos mal formados, 422 para parámetros inviables.
"""

from __future__ import annotations

import io

import pandas as pd
from fastapi import HTTPException

from src.optimizer import Bounds, min_volatility

MIN_OBSERVATIONS = 60


def read_returns(raw: bytes, min_observations: int = MIN_OBSERVATIONS) -> pd.DataFrame:
    """Lee y valida un CSV con fechas en la primera columna y un ticker por columna.

    Devuelve solo las fechas con dato en todos los activos, ordenadas.
    """
    try:
        df = pd.read_csv(io.BytesIO(raw), index_col=0, parse_dates=True)
    except Exception as exc:  # pandas lanza varios tipos según el error
        raise HTTPException(400, f"No se pudo leer el CSV: {exc}") from exc

    if not isinstance(df.index, pd.DatetimeIndex):
        raise HTTPException(400, "La primera columna debe contener fechas (YYYY-MM-DD).")

    non_numeric = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise HTTPException(400, f"Columnas con valores no numéricos: {non_numeric}")

    df = df.sort_index().dropna(axis=1, how="all").dropna(how="any")
    if df.shape[1] < 2:
        raise HTTPException(400, "Se necesitan al menos 2 activos con datos.")
    if len(df) < min_observations:
        raise HTTPException(
            400,
            f"Solo hay {len(df)} fechas con datos en todos los activos; "
            f"se necesitan al menos {min_observations}.",
        )
    return df


def check_max_weight(max_weight: float, n_assets: int) -> None:
    """Con pesos <= max_weight y suma 1, se necesita max_weight * n >= 1."""
    if max_weight * n_assets < 1 - 1e-9:
        raise HTTPException(
            422,
            f"max_weight={max_weight} es inviable con {n_assets} activos: "
            f"el mínimo para invertir el 100 % es {1 / n_assets:.4f}.",
        )


def check_risk_level(
    risk_level: float,
    mu: pd.Series,
    cov: pd.DataFrame,
    bounds: Bounds,
) -> float:
    """Verifica que risk_level sea alcanzable y devuelve la volatilidad mínima."""
    min_vol = min_volatility(cov, mu, bounds).volatility
    if risk_level < min_vol - 1e-6:
        raise HTTPException(
            422,
            f"risk_level={risk_level} es menor que la volatilidad mínima alcanzable "
            f"con max_weight={bounds[1]}: {min_vol:.4f}.",
        )
    return min_vol
