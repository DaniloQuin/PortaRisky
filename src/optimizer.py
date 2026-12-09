"""Optimización de portafolios: Markowitz (media-varianza), Black-Litterman y
CVaR (Rockafellar-Uryasev).

Convenciones
------------
- ``returns`` son retornos simples periódicos (por defecto diarios), una
  columna por activo, como en ``data_example/returns.csv``.
- Retornos esperados y covarianzas se manejan **anualizados**.
- ``bounds`` controla los límites de cada peso:
    * ``(0, 1)`` (por defecto): solo largos, sin apalancamiento.
    * ``(lo, hi)``: mismos límites para todos los activos.
    * lista de tuplas: un ``(lo, hi)`` por activo, en el orden de ``mu``/``cov``.
    * ``None``: sin límites (permite cortos ilimitados).
  En todos los casos los pesos suman 1.
- Las funciones de CVaR trabajan sobre escenarios: cada fila de ``returns`` es
  un escenario y el CVaR queda en la frecuencia de los datos (diario), como
  pérdida positiva.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize

TRADING_DAYS = 252

Bounds = Union[Tuple[float, float], Sequence[Tuple[float, float]], None]


# ---------------------------------------------------------------------------
# Estimación de insumos
# ---------------------------------------------------------------------------
def expected_returns(
    returns: pd.DataFrame,
    method: str = "arithmetic",
    periods_per_year: int = TRADING_DAYS,
) -> pd.Series:
    """Retorno esperado anualizado por activo.

    - ``arithmetic``: media * periodos.
    - ``geometric``: (prod(1 + r))^(periodos / n) - 1 (CAGR).
    """
    r = returns.dropna(how="all")
    if method == "arithmetic":
        return r.mean() * periods_per_year
    if method == "geometric":
        n = r.count()
        return (1 + r).prod() ** (periods_per_year / n) - 1
    raise ValueError("method debe ser 'arithmetic' o 'geometric'")


def covariance(
    returns: pd.DataFrame,
    periods_per_year: int = TRADING_DAYS,
) -> pd.DataFrame:
    """Matriz de covarianza muestral anualizada (fechas con dato en todos los activos)."""
    return returns.dropna(how="any").cov() * periods_per_year


# ---------------------------------------------------------------------------
# Resultado
# ---------------------------------------------------------------------------
@dataclass
class Portfolio:
    weights: pd.Series
    expected_return: float
    volatility: float
    sharpe: float

    def __repr__(self) -> str:
        w = self.weights[self.weights.abs() > 1e-6].round(4).to_dict()
        return (
            f"Portfolio(ret={self.expected_return:.4f}, vol={self.volatility:.4f}, "
            f"sharpe={self.sharpe:.3f}, weights={w})"
        )


def portfolio_performance(
    weights: Union[pd.Series, np.ndarray],
    mu: pd.Series,
    cov: pd.DataFrame,
    risk_free: float = 0.0,
) -> Tuple[float, float, float]:
    """(retorno esperado, volatilidad, Sharpe) anualizados de unos pesos."""
    w = np.asarray(weights, dtype=float)
    ret = float(w @ mu.to_numpy())
    vol = float(np.sqrt(w @ cov.to_numpy() @ w))
    sharpe = (ret - risk_free) / vol if vol > 0 else np.nan
    return ret, vol, sharpe


def _make_portfolio(w, mu, cov, risk_free) -> Portfolio:
    w = np.where(np.abs(w) < 1e-10, 0.0, w)
    weights = pd.Series(w, index=cov.index, name="weight")
    return Portfolio(weights, *portfolio_performance(w, mu, cov, risk_free))


# ---------------------------------------------------------------------------
# Motor de optimización
# ---------------------------------------------------------------------------
def _align(mu: Optional[pd.Series], cov: pd.DataFrame):
    if mu is None:
        return None, cov
    mu = mu.reindex(cov.index)
    if mu.isna().any():
        raise ValueError("mu y cov deben contener los mismos activos")
    return mu, cov


def _bounds(bounds: Bounds, n: int):
    if bounds is None:
        return [(None, None)] * n
    if len(bounds) == 2 and np.isscalar(bounds[0]):
        return [tuple(bounds)] * n
    if len(bounds) != n:
        raise ValueError("bounds debe tener un (lo, hi) por activo")
    return list(bounds)


def _solve(objective, n, bounds, extra_constraints=(), x0=None) -> np.ndarray:
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}, *extra_constraints]
    x0 = np.full(n, 1.0 / n) if x0 is None else x0
    res = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=_bounds(bounds, n),
        constraints=cons,
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    if not res.success:
        raise RuntimeError(f"La optimización no convergió: {res.message}")
    return res.x


# ---------------------------------------------------------------------------
# Markowitz
# ---------------------------------------------------------------------------
def min_volatility(
    cov: pd.DataFrame,
    mu: Optional[pd.Series] = None,
    bounds: Bounds = (0, 1),
    risk_free: float = 0.0,
) -> Portfolio:
    """Portafolio de mínima varianza global."""
    mu, cov = _align(mu, cov)
    S = cov.to_numpy()
    w = _solve(lambda w: w @ S @ w, len(S), bounds)
    mu = mu if mu is not None else pd.Series(0.0, index=cov.index)
    return _make_portfolio(w, mu, cov, risk_free)


def max_sharpe(
    mu: pd.Series,
    cov: pd.DataFrame,
    risk_free: float = 0.0,
    bounds: Bounds = (0, 1),
) -> Portfolio:
    """Portafolio tangente: máximo ratio de Sharpe."""
    mu, cov = _align(mu, cov)
    m, S = mu.to_numpy(), cov.to_numpy()
    if np.all(m <= risk_free):
        raise ValueError("Ningún activo supera la tasa libre de riesgo")

    def neg_sharpe(w):
        return -(w @ m - risk_free) / np.sqrt(w @ S @ w)

    w = _solve(neg_sharpe, len(m), bounds)
    return _make_portfolio(w, mu, cov, risk_free)


def max_quadratic_utility(
    mu: pd.Series,
    cov: pd.DataFrame,
    risk_aversion: float = 2.5,
    bounds: Bounds = (0, 1),
    risk_free: float = 0.0,
) -> Portfolio:
    """Maximiza  w'mu - (delta / 2) w'Σw."""
    mu, cov = _align(mu, cov)
    m, S = mu.to_numpy(), cov.to_numpy()
    w = _solve(lambda w: -(w @ m) + 0.5 * risk_aversion * (w @ S @ w), len(m), bounds)
    return _make_portfolio(w, mu, cov, risk_free)


def efficient_return(
    mu: pd.Series,
    cov: pd.DataFrame,
    target_return: float,
    bounds: Bounds = (0, 1),
    risk_free: float = 0.0,
) -> Portfolio:
    """Mínima volatilidad sujeta a un retorno esperado objetivo."""
    mu, cov = _align(mu, cov)
    m, S = mu.to_numpy(), cov.to_numpy()
    cons = [{"type": "eq", "fun": lambda w: w @ m - target_return}]
    w = _solve(lambda w: w @ S @ w, len(m), bounds, cons)
    return _make_portfolio(w, mu, cov, risk_free)


def efficient_risk(
    mu: pd.Series,
    cov: pd.DataFrame,
    target_volatility: float,
    bounds: Bounds = (0, 1),
    risk_free: float = 0.0,
) -> Portfolio:
    """Máximo retorno sujeto a una volatilidad máxima."""
    mu, cov = _align(mu, cov)
    m, S = mu.to_numpy(), cov.to_numpy()
    cons = [{"type": "ineq", "fun": lambda w: target_volatility**2 - w @ S @ w}]
    x0 = min_volatility(cov, bounds=bounds).weights.to_numpy()
    w = _solve(lambda w: -(w @ m), len(m), bounds, cons, x0=x0)
    return _make_portfolio(w, mu, cov, risk_free)


def efficient_frontier(
    mu: pd.Series,
    cov: pd.DataFrame,
    n_points: int = 50,
    bounds: Bounds = (0, 1),
    risk_free: float = 0.0,
) -> pd.DataFrame:
    """Puntos de la frontera eficiente, desde mínima varianza hasta máximo retorno.

    Devuelve un DataFrame con columnas ``return``, ``volatility``, ``sharpe``
    y un peso por activo.
    """
    mu, cov = _align(mu, cov)
    lo = min_volatility(cov, mu, bounds, risk_free).expected_return
    m = mu.to_numpy()
    hi = float(_solve(lambda w: -(w @ m), len(m), bounds) @ m)

    rows = []
    for target in np.linspace(lo, hi, n_points):
        try:
            p = efficient_return(mu, cov, target, bounds, risk_free)
        except RuntimeError:
            continue
        rows.append(
            {"return": p.expected_return, "volatility": p.volatility,
             "sharpe": p.sharpe, **p.weights.to_dict()}
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# CVaR (Rockafellar-Uryasev)
# ---------------------------------------------------------------------------
@dataclass(repr=False)
class CVaRPortfolio(Portfolio):
    """Portafolio optimizado por CVaR. ``var`` y ``cvar`` son pérdidas positivas
    en la frecuencia de los escenarios (diaria con los datos del proyecto)."""

    var: float = np.nan
    cvar: float = np.nan
    confidence: float = 0.95

    def __repr__(self) -> str:
        return (
            "CVaR" + super().__repr__()[:-1]
            + f", var={self.var:.4f}, cvar={self.cvar:.4f}, confidence={self.confidence})"
        )


def scenario_cvar(returns: Union[pd.Series, np.ndarray], confidence: float = 0.95) -> float:
    """CVaR de Rockafellar-Uryasev de una serie de retornos (pérdida positiva).

    CVaR = min_a  a + E[max(L - a, 0)] / (1 - β),  con L = -r las pérdidas.
    El mínimo se alcanza en a = VaR (cuantil β de las pérdidas). Es la medida
    que optimizan ``min_cvar`` y ``efficient_cvar``; puede diferir levemente
    de ``risk.cvar``, que promedia los retornos bajo un cuantil interpolado.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence debe estar entre 0 y 1 (p. ej. 0.95)")
    losses = -np.asarray(returns, dtype=float)
    losses = losses[~np.isnan(losses)]
    a = np.quantile(losses, confidence, method="inverted_cdf")
    return float(a + np.maximum(losses - a, 0).mean() / (1 - confidence))


def _cvar_lp(
    returns: pd.DataFrame,
    mu: pd.Series,
    confidence: float,
    bounds: Bounds,
    objective: str,
    max_cvar: Optional[float] = None,
    target_return: Optional[float] = None,
):
    """Programa lineal de Rockafellar-Uryasev.

    Variables: x = [w (N), a (1), u (T)], con a ≈ VaR y u_t el exceso de
    pérdida sobre a en el escenario t.
        u_t >= -r_t·w - a,  u_t >= 0
        CVaR(w) = a + Σ u_t / ((1 - β) T)
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence debe estar entre 0 y 1 (p. ej. 0.95)")
    R = returns.to_numpy()
    T, N = R.shape
    k = 1.0 / ((1 - confidence) * T)
    cvar_row = np.r_[np.zeros(N), 1.0, np.full(T, k)]

    A_ub = [np.c_[-R, -np.ones(T), -np.eye(T)]]
    b_ub = [np.zeros(T)]
    if max_cvar is not None:
        A_ub.append(cvar_row[None])
        b_ub.append([max_cvar])
    if target_return is not None:
        A_ub.append(np.r_[-mu.to_numpy(), 0.0, np.zeros(T)][None])
        b_ub.append([-target_return])

    if objective == "return":
        c = np.r_[-mu.to_numpy(), 0.0, np.zeros(T)]
    else:
        c = cvar_row

    res = linprog(
        c,
        A_ub=np.vstack(A_ub),
        b_ub=np.concatenate(b_ub),
        A_eq=np.r_[np.ones(N), 0.0, np.zeros(T)][None],
        b_eq=[1.0],
        bounds=_bounds(bounds, N) + [(None, None)] + [(0, None)] * T,
        method="highs",
    )
    if res.status == 2:
        raise RuntimeError("Problema inviable: no hay portafolio que cumpla las restricciones.")
    if not res.success:
        raise RuntimeError(f"La optimización no convergió: {res.message}")
    return res.x[:N]


def _make_cvar_portfolio(w, returns, mu, confidence, risk_free) -> CVaRPortfolio:
    base = _make_portfolio(w, mu, covariance(returns), risk_free)
    losses = -(returns.to_numpy() @ base.weights.to_numpy())
    return CVaRPortfolio(
        base.weights, base.expected_return, base.volatility, base.sharpe,
        var=float(np.quantile(losses, confidence, method="inverted_cdf")),
        cvar=scenario_cvar(-losses, confidence),
        confidence=confidence,
    )


def _cvar_inputs(returns: pd.DataFrame, mu: Optional[pd.Series]):
    returns = returns.dropna(how="any")
    if mu is None:
        mu = expected_returns(returns)
    mu = mu.reindex(returns.columns)
    if mu.isna().any():
        raise ValueError("mu y returns deben contener los mismos activos")
    return returns, mu


def min_cvar(
    returns: pd.DataFrame,
    confidence: float = 0.95,
    bounds: Bounds = (0, 1),
    target_return: Optional[float] = None,
    mu: Optional[pd.Series] = None,
    risk_free: float = 0.0,
) -> CVaRPortfolio:
    """Portafolio de mínimo CVaR.

    Con ``target_return`` (anualizado, en la escala de ``mu``) exige además un
    retorno esperado mínimo. ``mu`` por defecto es ``expected_returns(returns)``.
    """
    returns, mu = _cvar_inputs(returns, mu)
    w = _cvar_lp(returns, mu, confidence, bounds, "cvar", target_return=target_return)
    return _make_cvar_portfolio(w, returns, mu, confidence, risk_free)


def efficient_cvar(
    returns: pd.DataFrame,
    max_cvar: float,
    confidence: float = 0.95,
    bounds: Bounds = (0, 1),
    mu: Optional[pd.Series] = None,
    risk_free: float = 0.0,
) -> CVaRPortfolio:
    """Máximo retorno esperado sujeto a CVaR <= ``max_cvar``.

    ``max_cvar`` es una pérdida positiva en la frecuencia de ``returns``
    (p. ej. 0.016 = 1.6 % diario). Si es menor que el CVaR de ``min_cvar``,
    el problema es inviable y lanza ``RuntimeError``.
    """
    returns, mu = _cvar_inputs(returns, mu)
    w = _cvar_lp(returns, mu, confidence, bounds, "return", max_cvar=max_cvar)
    return _make_cvar_portfolio(w, returns, mu, confidence, risk_free)


# ---------------------------------------------------------------------------
# Black-Litterman
# ---------------------------------------------------------------------------
def market_implied_risk_aversion(
    market_returns: pd.Series,
    risk_free: float = 0.0,
    periods_per_year: int = TRADING_DAYS,
) -> float:
    """delta = (E[r_m] - r_f) / Var(r_m), anualizados."""
    r = market_returns.dropna()
    excess = r.mean() * periods_per_year - risk_free
    return float(excess / (r.var(ddof=1) * periods_per_year))


def implied_returns(
    cov: pd.DataFrame,
    market_weights: Union[Mapping[str, float], pd.Series],
    risk_aversion: float = 2.5,
    risk_free: float = 0.0,
) -> pd.Series:
    """Retornos de equilibrio  pi = r_f + delta * Σ * w_mkt.

    ``market_weights`` son los pesos de capitalización de mercado; se
    normalizan para sumar 1.
    """
    w = pd.Series(market_weights, dtype=float).reindex(cov.index)
    if w.isna().any():
        raise ValueError(f"Faltan pesos de mercado para: {list(w[w.isna()].index)}")
    w = w / w.sum()
    pi = risk_aversion * cov.to_numpy() @ w.to_numpy() + risk_free
    return pd.Series(pi, index=cov.index, name="implied_return")


def build_views(
    assets: Iterable[str],
    absolute: Optional[Mapping[str, float]] = None,
    relative: Optional[Sequence[Tuple[str, str, float]]] = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Construye la matriz de picking P y el vector de views Q.

    - ``absolute``: ``{"SOXX US Equity": 0.12}`` -> "SOXX rinde 12 % anual".
    - ``relative``: ``[("QQQM US Equity", "SPY US Equity", 0.02)]`` ->
      "QQQM supera a SPY en 2 % anual".
    """
    assets = list(assets)
    rows, q, names = [], [], []

    def _row():
        return pd.Series(0.0, index=assets)

    for asset, value in (absolute or {}).items():
        if asset not in assets:
            raise KeyError(asset)
        r = _row()
        r[asset] = 1.0
        rows.append(r); q.append(value); names.append(f"{asset}")
    for long, short, value in relative or []:
        for a in (long, short):
            if a not in assets:
                raise KeyError(a)
        r = _row()
        r[long], r[short] = 1.0, -1.0
        rows.append(r); q.append(value); names.append(f"{long} - {short}")

    if not rows:
        raise ValueError("Se necesita al menos un view")
    P = pd.DataFrame(rows, index=names)
    Q = pd.Series(q, index=names, name="view")
    return P, Q


def black_litterman(
    cov: pd.DataFrame,
    prior: pd.Series,
    P: pd.DataFrame,
    Q: pd.Series,
    tau: float = 0.05,
    omega: Optional[Union[np.ndarray, pd.DataFrame]] = None,
    view_confidences: Optional[Sequence[float]] = None,
) -> Tuple[pd.Series, pd.DataFrame]:
    """Retornos y covarianza a posteriori de Black-Litterman.

    mu_BL = pi + τΣP' (PτΣP' + Ω)^-1 (Q - Pπ)
    Σ_BL  = Σ + τΣ - τΣP' (PτΣP' + Ω)^-1 PτΣ

    Incertidumbre de los views (Ω), en orden de prioridad:
    1. ``omega`` explícita (matriz k x k).
    2. ``view_confidences`` en [0, 1] por view:
       Ω_kk = (1 - c) / c * (PτΣP')_kk. c = 1 impone el view exactamente;
       c -> 0 lo ignora.
    3. Por defecto (He-Litterman): Ω = diag(PτΣP').
    """
    assets = cov.index
    prior = prior.reindex(assets)
    P = P.reindex(columns=assets, fill_value=0.0)
    S = cov.to_numpy()
    p, q, pi = P.to_numpy(), Q.to_numpy(), prior.to_numpy()

    tS = tau * S
    PtSPt = p @ tS @ p.T

    if omega is not None:
        Om = np.asarray(omega, dtype=float)
    elif view_confidences is not None:
        c = np.clip(np.asarray(view_confidences, dtype=float), 1e-6, 1.0)
        if c.shape != q.shape:
            raise ValueError("view_confidences debe tener un valor por view")
        Om = np.diag((1 - c) / c * np.diag(PtSPt))
    else:
        Om = np.diag(np.diag(PtSPt))

    A = PtSPt + Om
    K = tS @ p.T @ np.linalg.solve(A, np.eye(len(q)))  # τΣP'(PτΣP'+Ω)^-1
    mu_bl = pi + K @ (q - p @ pi)
    cov_bl = S + tS - K @ p @ tS

    mu_bl = pd.Series(mu_bl, index=assets, name="bl_return")
    cov_bl = pd.DataFrame((cov_bl + cov_bl.T) / 2, index=assets, columns=assets)
    return mu_bl, cov_bl


def black_litterman_portfolio(
    returns: pd.DataFrame,
    market_weights: Union[Mapping[str, float], pd.Series],
    absolute_views: Optional[Mapping[str, float]] = None,
    relative_views: Optional[Sequence[Tuple[str, str, float]]] = None,
    view_confidences: Optional[Sequence[float]] = None,
    risk_aversion: Optional[float] = None,
    market_returns: Optional[pd.Series] = None,
    tau: float = 0.05,
    risk_free: float = 0.0,
    bounds: Bounds = (0, 1),
    periods_per_year: int = TRADING_DAYS,
) -> Tuple[Portfolio, pd.DataFrame]:
    """Flujo completo: Σ histórica -> π de equilibrio -> views -> pesos óptimos.

    ``risk_aversion``: si es ``None`` se estima de ``market_returns``
    (p. ej. la serie de SPY); si ambos faltan se usa 2.5.

    El orden de ``view_confidences`` es: primero los views absolutos (en el
    orden del dict) y luego los relativos.

    Devuelve el portafolio que maximiza la utilidad cuadrática con mu_BL y
    Σ_BL, y una tabla comparando π (prior) con mu_BL (posterior).
    """
    cov = covariance(returns, periods_per_year)
    if risk_aversion is None:
        risk_aversion = (
            market_implied_risk_aversion(market_returns, risk_free, periods_per_year)
            if market_returns is not None else 2.5
        )
    pi = implied_returns(cov, market_weights, risk_aversion, risk_free)
    P, Q = build_views(cov.index, absolute_views, relative_views)
    mu_bl, cov_bl = black_litterman(cov, pi, P, Q, tau, view_confidences=view_confidences)
    port = max_quadratic_utility(mu_bl, cov_bl, risk_aversion, bounds, risk_free)
    table = pd.DataFrame({"prior": pi, "posterior": mu_bl, "weight": port.weights})
    return port, table


if __name__ == "__main__":
    import sys

    from src.risk import load_returns

    path = sys.argv[1] if len(sys.argv) > 1 else "data_example/returns.csv"
    rets = load_returns(path)
    pd.set_option("display.width", 140)

    mu, cov = expected_returns(rets), covariance(rets)
    print("== Markowitz ==")
    print("Min vol:   ", min_volatility(cov, mu))
    print("Max Sharpe:", max_sharpe(mu, cov, risk_free=0.04))
    print(efficient_frontier(mu, cov, n_points=8)[["return", "volatility", "sharpe"]].round(4))

    print("\n== Black-Litterman (pesos de mercado = iguales, solo demo) ==")
    mkt = {a: 1.0 for a in rets.columns}
    port, table = black_litterman_portfolio(
        rets, mkt,
        absolute_views={"IAUM US Equity": 0.08},
        relative_views=[("SOXX US Equity", "SPY US Equity", 0.03)],
        view_confidences=[0.6, 0.4],
        market_returns=rets["SPY US Equity"],
        risk_free=0.04,
    )
    print(table.round(4))
    print(port)
