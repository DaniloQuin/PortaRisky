import numpy as np
import pandas as pd
import pytest

from src.optimizer import (
    black_litterman,
    build_views,
    covariance,
    efficient_frontier,
    efficient_return,
    efficient_risk,
    expected_returns,
    implied_returns,
    market_implied_risk_aversion,
    max_quadratic_utility,
    max_sharpe,
    min_volatility,
)

TOL = 1e-4


@pytest.fixture
def mu_cov(returns):
    return expected_returns(returns), covariance(returns)


def assert_valid_weights(w: pd.Series, lo=0.0, hi=1.0):
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    assert (w >= lo - TOL).all()
    assert (w <= hi + TOL).all()


# --- Insumos -----------------------------------------------------------------
def test_expected_returns_arithmetic(returns):
    pd.testing.assert_series_equal(expected_returns(returns), returns.mean() * 252)


def test_expected_returns_geometric(returns):
    n = len(returns)
    expected = (1 + returns).prod() ** (252 / n) - 1
    pd.testing.assert_series_equal(expected_returns(returns, "geometric"), expected)


def test_expected_returns_invalid_method(returns):
    with pytest.raises(ValueError):
        expected_returns(returns, "median")


def test_covariance_is_annualized(returns):
    pd.testing.assert_frame_equal(covariance(returns), returns.cov() * 252)


# --- Markowitz ---------------------------------------------------------------
def test_min_volatility_unconstrained_matches_closed_form(mu_cov):
    mu, cov = mu_cov
    inv = np.linalg.inv(cov.to_numpy())
    w = inv @ np.ones(len(cov))
    w /= w.sum()
    p = min_volatility(cov, mu, bounds=None)
    np.testing.assert_allclose(p.weights.to_numpy(), w, atol=1e-4)


def test_min_volatility_respects_bounds(mu_cov):
    mu, cov = mu_cov
    p = min_volatility(cov, mu, bounds=(0, 0.3))
    assert_valid_weights(p.weights, 0, 0.3)


def test_max_sharpe_beats_frontier_points(mu_cov):
    mu, cov = mu_cov
    best = max_sharpe(mu, cov)
    assert_valid_weights(best.weights)
    frontier = efficient_frontier(mu, cov, n_points=20)
    assert best.sharpe >= frontier["sharpe"].max() - 1e-3


def test_max_sharpe_requires_asset_above_risk_free(mu_cov):
    mu, cov = mu_cov
    with pytest.raises(ValueError):
        max_sharpe(mu, cov, risk_free=10.0)


def test_efficient_return_hits_target(mu_cov):
    mu, cov = mu_cov
    target = float(mu.mean())
    p = efficient_return(mu, cov, target)
    assert p.expected_return == pytest.approx(target, abs=1e-5)
    assert_valid_weights(p.weights)


def test_efficient_risk_respects_volatility_and_bounds(mu_cov):
    mu, cov = mu_cov
    lo = min_volatility(cov, mu, (0, 0.5)).volatility
    target = lo * 1.5
    p = efficient_risk(mu, cov, target, bounds=(0, 0.5))
    assert p.volatility <= target + TOL
    assert_valid_weights(p.weights, 0, 0.5)


def test_efficient_risk_increases_return_with_risk(mu_cov):
    mu, cov = mu_cov
    lo = min_volatility(cov, mu).volatility
    low = efficient_risk(mu, cov, lo * 1.2)
    high = efficient_risk(mu, cov, lo * 2.0)
    assert high.expected_return >= low.expected_return


def test_efficient_frontier_is_sorted_and_valid(mu_cov):
    mu, cov = mu_cov
    frontier = efficient_frontier(mu, cov, n_points=10)
    assert len(frontier) > 0
    assert frontier["return"].is_monotonic_increasing
    assert frontier[list(cov.index)].sum(axis=1).to_numpy() == pytest.approx(1.0, abs=1e-6)


def test_mismatched_assets_raise(mu_cov):
    mu, cov = mu_cov
    with pytest.raises(ValueError):
        max_sharpe(mu.drop("A0"), cov)


def test_invalid_bounds_length_raises(mu_cov):
    mu, cov = mu_cov
    with pytest.raises(ValueError):
        min_volatility(cov, mu, bounds=[(0, 1)] * 3)


# --- Black-Litterman ---------------------------------------------------------
@pytest.fixture
def bl_inputs(returns):
    cov = covariance(returns)
    mkt = {a: 1.0 for a in returns.columns}
    pi = implied_returns(cov, mkt, risk_aversion=2.5)
    return cov, mkt, pi


def test_implied_returns_formula(bl_inputs):
    cov, _, pi = bl_inputs
    w = np.full(len(cov), 1 / len(cov))
    np.testing.assert_allclose(pi.to_numpy(), 2.5 * cov.to_numpy() @ w)


def test_implied_returns_missing_weights_raise(bl_inputs):
    cov, _, _ = bl_inputs
    with pytest.raises(ValueError):
        implied_returns(cov, {"A0": 1.0})


def test_no_constraints_recovers_market_weights(bl_inputs):
    cov, _, pi = bl_inputs
    p = max_quadratic_utility(pi, cov, risk_aversion=2.5, bounds=None)
    np.testing.assert_allclose(p.weights.to_numpy(), 1 / len(cov), atol=1e-4)


def test_build_views_shapes():
    P, Q = build_views(["A0", "A1", "A2"], absolute={"A0": 0.1}, relative=[("A1", "A2", 0.02)])
    assert P.shape == (2, 3)
    assert P.iloc[0].tolist() == [1.0, 0.0, 0.0]
    assert P.iloc[1].tolist() == [0.0, 1.0, -1.0]
    assert Q.tolist() == [0.1, 0.02]


def test_build_views_requires_a_view():
    with pytest.raises(ValueError):
        build_views(["A0"])


def test_build_views_unknown_asset():
    with pytest.raises(KeyError):
        build_views(["A0"], absolute={"ZZZ": 0.1})


def test_full_confidence_view_is_matched(bl_inputs):
    cov, _, pi = bl_inputs
    P, Q = build_views(cov.index, absolute={"A1": 0.25})
    mu_bl, _ = black_litterman(cov, pi, P, Q, view_confidences=[1.0])
    assert mu_bl["A1"] == pytest.approx(0.25, abs=1e-6)


def test_zero_confidence_view_keeps_prior(bl_inputs):
    cov, _, pi = bl_inputs
    P, Q = build_views(cov.index, absolute={"A1": 0.25})
    mu_bl, _ = black_litterman(cov, pi, P, Q, view_confidences=[1e-9])
    np.testing.assert_allclose(mu_bl.to_numpy(), pi.to_numpy(), atol=1e-6)


def test_default_omega_moves_toward_view(bl_inputs):
    cov, _, pi = bl_inputs
    P, Q = build_views(cov.index, absolute={"A1": pi["A1"] + 0.10})
    mu_bl, cov_bl = black_litterman(cov, pi, P, Q)
    assert pi["A1"] < mu_bl["A1"] < pi["A1"] + 0.10
    np.testing.assert_allclose(cov_bl.to_numpy(), cov_bl.to_numpy().T)


def test_market_implied_risk_aversion(returns):
    m = returns["A0"]
    expected = (m.mean() * 252) / (m.var() * 252)
    assert market_implied_risk_aversion(m) == pytest.approx(expected)
