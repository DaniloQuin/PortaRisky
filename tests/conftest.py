from pathlib import Path

import pandas as pd
import pytest

from src.risk import load_returns
from tests.helpers import make_returns

EXAMPLE_CSV = Path(__file__).resolve().parent.parent / "data_example" / "returns.csv"


@pytest.fixture
def returns() -> pd.DataFrame:
    return make_returns()


@pytest.fixture(scope="session")
def example_returns() -> pd.DataFrame:
    return load_returns(str(EXAMPLE_CSV))


@pytest.fixture(scope="session")
def example_csv_bytes() -> bytes:
    return EXAMPLE_CSV.read_bytes()
