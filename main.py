from __future__ import annotations

from typing import Annotated

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from src.api_util import check_max_weight, check_risk_level, read_returns
from src.optimizer import TRADING_DAYS, covariance, efficient_risk, expected_returns
from src.risk import cvar, portfolio_returns, var

WEIGHT_DECIMALS = 6

app = FastAPI(
    title="PortaRisky",
    description="Optimización de portafolios sobre series de retornos diarios.",
    version="0.1.0",
)


@app.post("/optimize-portfolio")
async def optimize_portfolio(
    file: Annotated[UploadFile, File(description="CSV de retornos diarios (fecha x ticker).")],
    risk_level: Annotated[
        float,
        Form(gt=0, description="Volatilidad anualizada máxima, en decimal (0.15 = 15 %)."),
    ],
    max_weight: Annotated[
        float,
        Form(gt=0, le=1, description="Peso máximo por activo, en decimal (0.30 = 30 %)."),
    ],
):
    # Validaciones
    returns = read_returns(await file.read())
    tickers = list(returns.columns)
    n = len(tickers)
    check_max_weight(max_weight, n)

    mu = expected_returns(returns, "arithmetic", TRADING_DAYS)
    cov = covariance(returns, TRADING_DAYS)
    bounds = (0.0, max_weight)
    min_vol = check_risk_level(risk_level, mu, cov, bounds)

    # Optimización
    try:
        port = efficient_risk(mu, cov, risk_level, bounds)
    except RuntimeError as exc:
        raise HTTPException(422, str(exc)) from exc

    weights = port.weights.clip(lower=0.0)
    weights = weights / weights.sum()
    daily = portfolio_returns(returns, weights)
    asset_vol = np.sqrt(np.diag(cov.to_numpy()))

    return {
        "optimal_portfolio": {t: round(float(weights[t]), WEIGHT_DECIMALS) for t in tickers},
        "optimization_parameters": {
            "model": "Markowitz (media-varianza)",
            "objective": "maximizar retorno esperado",
            "risk_metric": "volatilidad anualizada",
            "risk_level": risk_level,
            "max_weight": max_weight,
            "constraints": [
                "suma de pesos = 1",
                "solo posiciones largas (peso >= 0)",
                f"peso por activo <= {max_weight}",
                f"volatilidad anualizada <= {risk_level}",
            ],
            "expected_return_estimator": "media aritmetica historica anualizada",
            "covariance_estimator": "covarianza muestral anualizada",
            "periods_per_year": TRADING_DAYS,
            "universe": tickers,
            "n_assets": n,
            "n_observations": len(returns),
            "sample_start": returns.index[0].date().isoformat(),
            "sample_end": returns.index[-1].date().isoformat(),
            "asset_expected_returns": {t: round(float(mu[t]), 6) for t in tickers},
            "asset_volatilities": {t: round(float(v), 6) for t, v in zip(tickers, asset_vol)},
            "min_achievable_volatility": round(min_vol, 6),
            "risk_constraint_binding": bool(port.volatility >= risk_level - 1e-4),
            "result": {
                "expected_return": round(port.expected_return, 6),
                "volatility": round(port.volatility, 6),
                "sharpe_rf0": round(port.sharpe, 4) if np.isfinite(port.sharpe) else None,
                "var_95_daily_historical": round(float(var(daily, 0.95)), 6),
                "cvar_95_daily_historical": round(float(cvar(daily, 0.95)), 6),
            },
        },
    }
