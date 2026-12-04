import os
import sys

import numpy as np
import pandas as pd
import pytest
from arch import arch_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def simulate_returns(n=2200, gamma=-0.10, seed=7):
    """Return sintetis dari EGARCH(1,1) Student-t dengan efek leverage (gamma < 0)."""
    am = arch_model(None, mean="Zero", vol="EGARCH", p=1, o=1, q=1, dist="t")
    params = [0.0, 0.15, gamma, 0.97, 7.0]          # omega, alpha, gamma, beta, nu
    sim = am.simulate(params, nobs=n, burn=500, initial_value=None)
    rng = np.random.default_rng(seed)
    return sim["data"].to_numpy() + rng.normal(0, 1e-9, n)


@pytest.fixture(scope="session")
def synthetic_prices():
    np.random.seed(11)
    r = simulate_returns()
    dates = pd.bdate_range("2017-01-03", periods=len(r) + 1)
    close = 5300 * np.exp(np.concatenate([[0], np.cumsum(r / 100)]))
    return pd.DataFrame({"Close": close}, index=pd.DatetimeIndex(dates, name="Date"))


@pytest.fixture(scope="session")
def synthetic_csv(tmp_path_factory, synthetic_prices):
    path = tmp_path_factory.mktemp("data") / "data_ihsg_2017_2025.csv"
    synthetic_prices.to_csv(path)
    return str(path)
