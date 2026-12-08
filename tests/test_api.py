import pytest
from fastapi.testclient import TestClient

from main import app
from tests.helpers import make_returns, to_csv_bytes

ENDPOINT = "/optimize-portfolio"


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def post(client, csv: bytes, risk_level=None, max_weight=None):
    data = {}
    if risk_level is not None:
        data["risk_level"] = str(risk_level)
    if max_weight is not None:
        data["max_weight"] = str(max_weight)
    return client.post(ENDPOINT, files={"file": ("returns.csv", csv, "text/csv")}, data=data)


def test_optimize_portfolio_ok(client, example_csv_bytes, example_returns):
    r = post(client, example_csv_bytes, risk_level=0.12, max_weight=0.3)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"optimal_portfolio", "optimization_parameters"}

    weights = body["optimal_portfolio"]
    assert list(weights) == list(example_returns.columns)
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-5)
    assert all(0 <= w <= 0.3 + 1e-6 for w in weights.values())

    params = body["optimization_parameters"]
    assert params["risk_level"] == 0.12
    assert params["max_weight"] == 0.3
    assert params["n_assets"] == 12
    assert params["n_observations"] == 501
    assert params["sample_start"] == "2023-05-16"
    assert params["risk_constraint_binding"] is True

    tickers = list(example_returns.columns)
    asset_mu = params["asset_expected_returns"]
    asset_vol = params["asset_volatilities"]
    assert list(asset_mu) == tickers
    assert list(asset_vol) == tickers
    for t in tickers:
        assert asset_mu[t] == pytest.approx(example_returns[t].mean() * 252, abs=1e-6)
        assert asset_vol[t] == pytest.approx(example_returns[t].std() * 252**0.5, abs=1e-6)
    # El retorno del portafolio es el promedio ponderado de los retornos por activo
    port_mu = sum(weights[t] * asset_mu[t] for t in tickers)
    assert params["result"]["expected_return"] == pytest.approx(port_mu, abs=1e-5)
    assert params["result"]["volatility"] <= 0.12 + 1e-4
    assert params["result"]["cvar_95_daily_historical"] >= params["result"]["var_95_daily_historical"]


def test_more_risk_gives_more_return(client, example_csv_bytes):
    low = post(client, example_csv_bytes, 0.08, 0.3).json()
    high = post(client, example_csv_bytes, 0.15, 0.3).json()
    assert (
        high["optimization_parameters"]["result"]["expected_return"]
        >= low["optimization_parameters"]["result"]["expected_return"]
    )


def test_risk_constraint_not_binding_when_risk_level_is_high(client, example_csv_bytes):
    body = post(client, example_csv_bytes, risk_level=5.0, max_weight=1.0).json()
    params = body["optimization_parameters"]
    assert params["risk_constraint_binding"] is False
    assert max(body["optimal_portfolio"].values()) == pytest.approx(1.0, abs=1e-4)


def test_synthetic_data(client):
    r = post(client, to_csv_bytes(make_returns(300, 5)), risk_level=0.3, max_weight=0.5)
    assert r.status_code == 200
    assert len(r.json()["optimal_portfolio"]) == 5


def test_risk_level_below_minimum(client, example_csv_bytes):
    r = post(client, example_csv_bytes, risk_level=0.005, max_weight=0.3)
    assert r.status_code == 422
    assert "volatilidad mínima" in r.json()["detail"]


def test_max_weight_infeasible(client, example_csv_bytes):
    r = post(client, example_csv_bytes, risk_level=0.12, max_weight=0.05)
    assert r.status_code == 422
    assert "inviable" in r.json()["detail"]


@pytest.mark.parametrize(
    "risk_level,max_weight",
    [(0, 0.3), (-0.1, 0.3), (0.12, 0), (0.12, 1.5), ("abc", 0.3)],
)
def test_out_of_range_parameters(client, example_csv_bytes, risk_level, max_weight):
    assert post(client, example_csv_bytes, risk_level, max_weight).status_code == 422


@pytest.mark.parametrize("missing", ["risk_level", "max_weight"])
def test_missing_parameter(client, example_csv_bytes, missing):
    kwargs = {"risk_level": 0.12, "max_weight": 0.3, missing: None}
    assert post(client, example_csv_bytes, **kwargs).status_code == 422


def test_missing_file(client):
    r = client.post(ENDPOINT, data={"risk_level": "0.12", "max_weight": "0.3"})
    assert r.status_code == 422


def test_invalid_csv(client):
    r = post(client, b"no es un csv\n1,2,3\n", 0.12, 0.3)
    assert r.status_code == 400
