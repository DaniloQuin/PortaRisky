"""Métricas de riesgo sobre series de retornos.

Convenciones
------------
- Las series son retornos *simples* periódicos (por defecto diarios), una
  columna por activo, como en ``data_example/returns.csv``.
- Los NaN se descartan por columna (o por par de columnas en ``beta``).
- VaR y CVaR se reportan como **pérdidas positivas**: un VaR de 0.02 significa
  "con un nivel de confianza dado, la pérdida no supera el 2 %".
"""

from __future__ import annotations

from statistics import NormalDist
from typing import Mapping, Sequence, Union

import numpy as np
import pandas as pd

TRADING_DAYS = 252

Returns = Union[pd.Series, pd.DataFrame]
Weights = Union[Mapping[str, float], Sequence[float], pd.Series]

_METHODS = ("historical", "parametric")


# ---------------------------------------------------------------------------
# Carga y preparación
# ---------------------------------------------------------------------------
def load_returns(path: str) -> pd.DataFrame:
    """Lee un CSV de retornos con la fecha en la primera columna."""
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df.sort_index().dropna(how="all")


def portfolio_returns(returns: pd.DataFrame, weights: Weights) -> pd.Series:
    """Retorno del portafolio con pesos fijos (rebalanceo cada período).

    ``weights`` puede ser un dict/Series indexado por nombre de columna o una
    secuencia en el mismo orden que las columnas. Las columnas sin peso se
    ignoran. Los pesos no se normalizan: si no suman 1, el resto se asume en
    efectivo con retorno 0.
    """
    if isinstance(weights, (Mapping, pd.Series)):
        w = pd.Series(weights, dtype=float)
        missing = set(w.index) - set(returns.columns)
        if missing:
            raise KeyError(f"Activos sin serie de retornos: {sorted(missing)}")
    else:
        w = pd.Series(list(weights), index=returns.columns, dtype=float)

    sub = returns[w.index].dropna(how="any")
    port = sub.to_numpy() @ w.to_numpy()
    return pd.Series(port, index=sub.index, name="Portfolio")


# ---------------------------------------------------------------------------
# Volatilidad
# ---------------------------------------------------------------------------
def volatility(
    returns: Returns,
    annualize: bool = True,
    periods_per_year: int = TRADING_DAYS,
) -> Union[float, pd.Series]:
    """Desviación estándar muestral (ddof=1), anualizada por sqrt(periodos)."""
    vol = returns.std(ddof=1)
    return vol * np.sqrt(periods_per_year) if annualize else vol


# ---------------------------------------------------------------------------
# Beta
# ---------------------------------------------------------------------------
def beta(
    returns: Returns,
    benchmark: Union[pd.Series, str],
) -> Union[float, pd.Series]:
    """Beta = Cov(r_i, r_m) / Var(r_m).

    ``benchmark`` puede ser una Series o el nombre de una columna de
    ``returns`` (p. ej. ``"SPY US Equity"``). Cada activo se alinea con el
    benchmark en las fechas donde ambos tienen dato.
    """
    if isinstance(benchmark, str):
        if not isinstance(returns, pd.DataFrame):
            raise TypeError("benchmark por nombre requiere un DataFrame")
        benchmark = returns[benchmark]

    def _beta(r: pd.Series) -> float:
        pair = pd.concat([r, benchmark], axis=1, join="inner").dropna()
        if len(pair) < 2:
            return np.nan
        cov = np.cov(pair.iloc[:, 0], pair.iloc[:, 1], ddof=1)
        return cov[0, 1] / cov[1, 1]

    if isinstance(returns, pd.Series):
        return _beta(returns)
    return returns.apply(_beta)


# ---------------------------------------------------------------------------
# VaR y CVaR
# ---------------------------------------------------------------------------
def _check(confidence: float, method: str) -> None:
    if not 0 < confidence < 1:
        raise ValueError("confidence debe estar entre 0 y 1 (p. ej. 0.95)")
    if method not in _METHODS:
        raise ValueError(f"method debe ser uno de {_METHODS}")


def _apply(returns: Returns, fn) -> Union[float, pd.Series]:
    if isinstance(returns, pd.Series):
        return fn(returns.dropna().to_numpy())
    return returns.apply(lambda c: fn(c.dropna().to_numpy()))


def var(
    returns: Returns,
    confidence: float = 0.95,
    method: str = "historical",
    horizon: int = 1,
) -> Union[float, pd.Series]:
    """Value at Risk como pérdida positiva.

    - ``historical``: cuantil empírico (1 - confidence) de los retornos.
    - ``parametric``: supone normalidad, ``-(mu + z_{1-c} * sigma)``.

    ``horizon`` escala el resultado a ``horizon`` períodos con la regla de la
    raíz del tiempo (supone retornos i.i.d.).
    """
    _check(confidence, method)
    alpha = 1 - confidence

    def _var(x: np.ndarray) -> float:
        if x.size == 0:
            return np.nan
        if method == "historical":
            q = np.quantile(x, alpha)
        else:
            q = x.mean() + NormalDist().inv_cdf(alpha) * x.std(ddof=1)
        return -q

    return _apply(returns, _var) * np.sqrt(horizon)


def cvar(
    returns: Returns,
    confidence: float = 0.95,
    method: str = "historical",
    horizon: int = 1,
) -> Union[float, pd.Series]:
    """Conditional VaR / Expected Shortfall como pérdida positiva.

    Pérdida media en los escenarios peores o iguales al VaR.

    - ``historical``: promedio de los retornos <= cuantil (1 - confidence).
    - ``parametric``: normal, ``-mu + sigma * phi(z_c) / (1 - c)``.
    """
    _check(confidence, method)
    alpha = 1 - confidence
    nd = NormalDist()

    def _cvar(x: np.ndarray) -> float:
        if x.size == 0:
            return np.nan
        if method == "historical":
            q = np.quantile(x, alpha)
            return -x[x <= q].mean()
        z = nd.inv_cdf(confidence)
        return -x.mean() + x.std(ddof=1) * nd.pdf(z) / alpha

    return _apply(returns, _cvar) * np.sqrt(horizon)


# ---------------------------------------------------------------------------
# Resumen
# ---------------------------------------------------------------------------
def risk_summary(
    returns: pd.DataFrame,
    benchmark: Union[pd.Series, str, None] = None,
    confidence: float = 0.95,
    method: str = "historical",
    periods_per_year: int = TRADING_DAYS,
) -> pd.DataFrame:
    """Tabla con volatilidad anualizada, beta, VaR y CVaR (1 período) por activo."""
    pct = f"{confidence:.0%}"
    out = {"Volatility (ann.)": volatility(returns, True, periods_per_year)}
    if benchmark is not None:
        out["Beta"] = beta(returns, benchmark)
    out[f"VaR {pct}"] = var(returns, confidence, method)
    out[f"CVaR {pct}"] = cvar(returns, confidence, method)
    return pd.DataFrame(out)


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data_example/returns.csv"
    rets = load_returns(path)
    pd.set_option("display.width", 120)
    print(risk_summary(rets, benchmark="SPY US Equity").round(4))
