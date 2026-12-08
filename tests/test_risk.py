import numpy as np
import pandas as pd
import pytest

from src.risk import beta, cvar, portfolio_returns, risk_summary, var, volatility


def test_volatility_annualizes_with_sqrt_252(returns):
    daily = volatility(returns, annualize=False)
    pd.testing.assert_series_equal(volatility(returns), daily * np.sqrt(252))


def test_volatility_series_returns_float(returns):
    assert isinstance(volatility(returns["A0"]), float)


def test_beta_of_benchmark_is_one(returns):
    assert beta(returns["A0"], returns["A0"]) == pytest.approx(1.0)


def test_beta_scales_linearly(returns):
    assert beta(2 * returns["A1"], returns["A0"]) == pytest.approx(2 * beta(returns["A1"], returns["A0"]))


def test_beta_benchmark_by_column_name(returns):
    by_name = beta(returns, "A0")
    by_series = beta(returns, returns["A0"])
    pd.testing.assert_series_equal(by_name, by_series)


def test_beta_by_name_requires_dataframe(returns):
    with pytest.raises(TypeError):
        beta(returns["A1"], "A0")


def test_historical_var_is_negative_quantile(returns):
    x = returns["A2"]
    assert var(x, 0.95) == pytest.approx(-np.quantile(x, 0.05))


def test_parametric_var_matches_normal_formula():
    rng = np.random.default_rng(1)
    x = pd.Series(rng.normal(0.001, 0.02, 200_000))
    expected = -(0.001 - 1.6448536 * 0.02)
    assert var(x, 0.95, method="parametric") == pytest.approx(expected, rel=0.01)


def test_parametric_cvar_matches_normal_formula():
    rng = np.random.default_rng(2)
    x = pd.Series(rng.normal(0.0, 0.01, 200_000))
    expected = 0.01 * 0.1031356 / 0.05  # sigma * pdf(z_0.95) / 0.05
    assert cvar(x, 0.95, method="parametric") == pytest.approx(expected, rel=0.01)


@pytest.mark.parametrize("method", ["historical", "parametric"])
def test_cvar_is_at_least_var(returns, method):
    assert (cvar(returns, 0.95, method) >= var(returns, 0.95, method)).all()


def test_var_horizon_scales_with_sqrt_time(returns):
    assert var(returns["A1"], horizon=10) == pytest.approx(var(returns["A1"]) * np.sqrt(10))


@pytest.mark.parametrize("confidence", [0, 1, 1.5, -0.1])
def test_invalid_confidence_raises(returns, confidence):
    with pytest.raises(ValueError):
        var(returns, confidence)


def test_invalid_method_raises(returns):
    with pytest.raises(ValueError):
        cvar(returns, method="montecarlo")


def test_nan_rows_are_ignored(returns):
    with_nan = returns.copy()
    with_nan.iloc[0] = np.nan
    assert var(with_nan["A0"]) == pytest.approx(var(returns["A0"].iloc[1:]))


def test_portfolio_returns_with_dict_and_sequence(returns):
    by_dict = portfolio_returns(returns, {"A0": 0.5, "A1": 0.5})
    expected = 0.5 * returns["A0"] + 0.5 * returns["A1"]
    np.testing.assert_allclose(by_dict, expected)

    by_seq = portfolio_returns(returns, [0.25] * 4)
    np.testing.assert_allclose(by_seq, returns.mean(axis=1))


def test_portfolio_returns_unknown_ticker_raises(returns):
    with pytest.raises(KeyError):
        portfolio_returns(returns, {"ZZZ": 1.0})


def test_risk_summary_columns(returns):
    summary = risk_summary(returns, benchmark="A0")
    assert list(summary.columns) == ["Volatility (ann.)", "Beta", "VaR 95%", "CVaR 95%"]
    assert list(summary.index) == list(returns.columns)


def test_example_data_spy_beta_is_one(example_returns):
    assert beta(example_returns, "SPY US Equity")["SPY US Equity"] == pytest.approx(1.0)
