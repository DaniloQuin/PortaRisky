import numpy as np
import pytest
from fastapi import HTTPException

from src.api_util import check_max_weight, check_risk_level, read_returns
from src.optimizer import covariance, expected_returns, min_volatility
from tests.helpers import make_returns, to_csv_bytes


def assert_http_error(exc_info, status: int, fragment: str = ""):
    assert exc_info.value.status_code == status
    assert fragment in str(exc_info.value.detail)


# --- read_returns ------------------------------------------------------------
def test_read_returns_example_file(example_csv_bytes):
    df = read_returns(example_csv_bytes)
    assert df.shape == (501, 12)
    assert not df.isna().any().any()
    assert df.index.is_monotonic_increasing


def test_read_returns_drops_empty_columns_and_incomplete_rows():
    df = make_returns(100, 3)
    df["EMPTY"] = np.nan
    df.iloc[0, 0] = np.nan
    out = read_returns(to_csv_bytes(df))
    assert "EMPTY" not in out.columns
    assert len(out) == 99


def test_read_returns_sorts_dates():
    df = make_returns(100, 3).iloc[::-1]
    assert read_returns(to_csv_bytes(df)).index.is_monotonic_increasing


def test_read_returns_unparseable_file():
    with pytest.raises(HTTPException) as e:
        read_returns(b"a\nb,c,d\n")
    assert_http_error(e, 400, "No se pudo leer el CSV")


@pytest.mark.filterwarnings("ignore:Could not infer format")
def test_read_returns_without_dates():
    with pytest.raises(HTTPException) as e:
        read_returns(b"id,A,B\nx,0.1,0.2\ny,0.1,0.2\n")
    assert_http_error(e, 400, "fechas")


def test_read_returns_non_numeric_column():
    df = make_returns(100, 3)
    df["A1"] = "abc"
    with pytest.raises(HTTPException) as e:
        read_returns(to_csv_bytes(df))
    assert_http_error(e, 400, "A1")


def test_read_returns_single_asset():
    with pytest.raises(HTTPException) as e:
        read_returns(to_csv_bytes(make_returns(100, 1)))
    assert_http_error(e, 400, "al menos 2 activos")


def test_read_returns_too_few_observations():
    with pytest.raises(HTTPException) as e:
        read_returns(to_csv_bytes(make_returns(30, 3)))
    assert_http_error(e, 400, "Solo hay 30 fechas")


# --- check_max_weight --------------------------------------------------------
@pytest.mark.parametrize("max_weight,n", [(0.25, 4), (0.5, 4), (1.0, 2)])
def test_check_max_weight_feasible(max_weight, n):
    check_max_weight(max_weight, n)


def test_check_max_weight_infeasible():
    with pytest.raises(HTTPException) as e:
        check_max_weight(0.2, 4)
    assert_http_error(e, 422, "0.2500")


# --- check_risk_level --------------------------------------------------------
@pytest.fixture
def mu_cov(returns):
    return expected_returns(returns), covariance(returns)


def test_check_risk_level_returns_min_vol(mu_cov):
    mu, cov = mu_cov
    bounds = (0.0, 0.5)
    min_vol = min_volatility(cov, mu, bounds).volatility
    assert check_risk_level(min_vol * 2, mu, cov, bounds) == pytest.approx(min_vol)


def test_check_risk_level_below_min_vol(mu_cov):
    mu, cov = mu_cov
    with pytest.raises(HTTPException) as e:
        check_risk_level(1e-4, mu, cov, (0.0, 0.5))
    assert_http_error(e, 422, "volatilidad mínima")
