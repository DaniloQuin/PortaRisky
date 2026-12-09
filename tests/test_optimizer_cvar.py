import numpy as np
import pandas as pd
import pytest

from src.optimizer import CVaRPortfolio, efficient_cvar, min_cvar, scenario_cvar
from src.risk import cvar as hist_cvar

TOL = 1e-6


def assert_valid_weights(w: pd.Series, lo=0.0, hi=1.0):
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    assert (w >= lo - TOL).all()
    assert (w <= hi + TOL).all()


def port_cvar(returns, weights, confidence=0.95):
    return scenario_cvar(returns.to_numpy() @ weights.to_numpy(), confidence)


# --- scenario_cvar -----------------------------------------------------------
def test_scenario_cvar_exact_tail_average():
    # 100 escenarios, β = 0.95 -> promedio exacto de las 5 peores pérdidas
    r = np.linspace(-0.05, 0.05, 100)
    expected = -np.sort(r)[:5].mean()
    assert scenario_cvar(r, 0.95) == pytest.approx(expected)


def test_scenario_cvar_close_to_historical_cvar(returns):
    x = returns["A2"]
    assert scenario_cvar(x) == pytest.approx(hist_cvar(x), rel=0.05)


def test_scenario_cvar_ignores_nan():
    r = np.r_[np.nan, np.linspace(-0.05, 0.05, 100)]
    assert scenario_cvar(r) == pytest.approx(scenario_cvar(r[1:]))


@pytest.mark.parametrize("confidence", [0, 1])
def test_scenario_cvar_invalid_confidence(confidence):
    with pytest.raises(ValueError):
        scenario_cvar(np.zeros(10), confidence)


# --- min_cvar ----------------------------------------------------------------
def test_min_cvar_beats_simple_portfolios(returns):
    p = min_cvar(returns)
    assert isinstance(p, CVaRPortfolio)
    assert_valid_weights(p.weights)
    n = returns.shape[1]
    candidates = [np.full(n, 1 / n)] + list(np.eye(n))
    for w in candidates:
        assert p.cvar <= port_cvar(returns, pd.Series(w)) + TOL


def test_min_cvar_reports_consistent_metrics(returns):
    p = min_cvar(returns, bounds=(0, 0.5))
    assert_valid_weights(p.weights, 0, 0.5)
    assert p.cvar == pytest.approx(port_cvar(returns, p.weights))
    assert p.cvar >= p.var
    assert p.confidence == 0.95


def test_min_cvar_with_target_return(returns):
    base = min_cvar(returns)
    target = base.expected_return + 0.02
    p = min_cvar(returns, target_return=target)
    assert p.expected_return >= target - 1e-6
    assert p.cvar >= base.cvar - TOL


def test_min_cvar_unreachable_target_raises(returns):
    with pytest.raises(RuntimeError, match="inviable"):
        min_cvar(returns, target_return=10.0)


def test_min_cvar_drops_incomplete_rows(returns):
    with_nan = returns.copy()
    with_nan.iloc[0, 0] = np.nan
    p = min_cvar(with_nan)
    assert p.cvar == pytest.approx(port_cvar(returns.iloc[1:], p.weights))


# --- efficient_cvar ----------------------------------------------------------
def test_efficient_cvar_respects_limit_and_bounds(returns):
    floor = min_cvar(returns, bounds=(0, 0.6)).cvar
    limit = floor * 1.3
    p = efficient_cvar(returns, limit, bounds=(0, 0.6))
    assert p.cvar <= limit + TOL
    assert_valid_weights(p.weights, 0, 0.6)


def test_efficient_cvar_more_risk_more_return(returns):
    floor = min_cvar(returns).cvar
    low = efficient_cvar(returns, floor * 1.2)
    high = efficient_cvar(returns, floor * 2.0)
    assert high.expected_return >= low.expected_return - TOL


def test_efficient_cvar_below_minimum_raises(returns):
    floor = min_cvar(returns).cvar
    with pytest.raises(RuntimeError, match="inviable"):
        efficient_cvar(returns, floor * 0.5)


def test_efficient_cvar_loose_limit_gives_max_return_asset(returns):
    p = efficient_cvar(returns, max_cvar=1.0)
    mu = returns.mean() * 252
    assert p.weights[mu.idxmax()] == pytest.approx(1.0, abs=1e-6)


def test_efficient_cvar_custom_mu(returns):
    mu = pd.Series(0.0, index=returns.columns)
    mu["A0"] = 1.0
    p = efficient_cvar(returns, max_cvar=1.0, mu=mu)
    assert p.weights["A0"] == pytest.approx(1.0, abs=1e-6)


def test_efficient_cvar_mismatched_mu_raises(returns):
    with pytest.raises(ValueError):
        efficient_cvar(returns, 0.05, mu=pd.Series({"A0": 0.1}))


def test_efficient_cvar_example_data(example_returns):
    floor = min_cvar(example_returns, bounds=(0, 0.3)).cvar
    p = efficient_cvar(example_returns, floor * 2, bounds=(0, 0.3))
    assert p.cvar <= floor * 2 + TOL
    assert_valid_weights(p.weights, 0, 0.3)
