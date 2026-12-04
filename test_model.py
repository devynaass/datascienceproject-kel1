"""Unit test fungsi data dan model (pytest)."""
import numpy as np
import pandas as pd
import pytest

import model as M


# ---------------------------------------------------------------- data
def test_compute_returns_matches_formula():
    close = pd.Series([100.0, 110.0, 99.0], index=pd.bdate_range("2025-01-01", periods=3))
    r = M.compute_returns(close)
    assert len(r) == 2
    assert r.iloc[0] == pytest.approx(100 * np.log(110 / 100))
    assert r.iloc[1] == pytest.approx(100 * np.log(99 / 110))


def test_clean_prices_removes_duplicates_missing_and_nonpositive():
    idx = pd.DatetimeIndex(["2017-01-04", "2017-01-03", "2017-01-04", "2017-01-05", "2017-01-06", None])
    df = pd.DataFrame({"Close": [10.0, 9.0, 11.0, np.nan, -1.0, 5.0]}, index=idx)
    out = M.clean_prices(df)
    assert list(out.index.strftime("%Y-%m-%d")) == ["2017-01-03", "2017-01-04"]
    assert out.loc["2017-01-04", "Close"] == 11.0          # duplikat: simpan baris terakhir
    assert out.index.is_monotonic_increasing


def test_read_csv_notebook_format(tmp_path):
    p = tmp_path / "a.csv"
    pd.DataFrame({"Date": ["2025-12-29", "2025-12-30"], "Open": [1, 2], "Close": [8644.26, 8646.94]}).to_csv(p, index=False)
    df = M.read_price_csv(str(p))
    assert df["Close"].tolist() == [8644.26, 8646.94]


def test_read_csv_investing_english(tmp_path):
    p = tmp_path / "b.csv"
    p.write_text('"Date","Price","Open"\n"12/30/2025","8,646.94","8,627.40"\n"12/29/2025","8,644.26","8,545.72"\n')
    df = M.clean_prices(M.read_price_csv(str(p)))
    assert df.index[0] == pd.Timestamp("2025-12-29")
    assert df["Close"].iloc[-1] == pytest.approx(8646.94)


def test_read_csv_investing_indonesian(tmp_path):
    p = tmp_path / "c.csv"
    p.write_text('"Tanggal","Terakhir","Pembukaan"\n"30/12/2025","8.646,94","8.627,40"\n')
    df = M.read_price_csv(str(p))
    assert df.index[0] == pd.Timestamp("2025-12-30")
    assert df["Close"].iloc[0] == pytest.approx(8646.94)


def test_load_prices_falls_back_to_csv(synthetic_csv):
    df, source = M.load_prices(use_online=False, csv_path=synthetic_csv)
    assert "CSV" in source and len(df) > 2000


def test_load_prices_raises_without_any_source(tmp_path):
    with pytest.raises(RuntimeError):
        M.load_prices(use_online=False, csv_path=str(tmp_path / "tidak_ada.csv"))


# ---------------------------------------------------------------- model
@pytest.fixture(scope="module")
def returns(synthetic_prices):
    return M.compute_returns(synthetic_prices["Close"])


@pytest.mark.parametrize("key", list(M.MODEL_SPECS))
def test_all_six_models_converge_and_are_stationary(returns, key):
    fit = M.fit_volatility_model(returns, model_key=key, window=M.DEFAULT_WINDOW)
    assert fit.converged
    assert fit.nobs == M.DEFAULT_WINDOW
    assert 0 < fit.persistence < 1
    assert np.isfinite(fit.half_life)
    assert (fit.cond_vol > 0).all()


def test_egarch_t_recovers_leverage_sign(returns):
    fit = M.fit_volatility_model(returns, model_key="M4")
    assert fit.params["gamma[1]"] < 0                # data disimulasikan dengan gamma = -0,10
    assert fit.params["nu"] > 2


def test_forecast_positive_and_horizon(returns):
    fit = M.fit_volatility_model(returns, model_key="M4")
    fc1 = M.forecast_volatility(fit, horizon=1)
    fc5 = M.forecast_volatility(fit, horizon=5)
    assert len(fc1) == 1 and len(fc5) == 5
    assert (fc5["varians"] > 0).all()
    assert fc5["sigma"].iloc[0] == pytest.approx(fc1["sigma"].iloc[0], rel=1e-6)


def test_value_at_risk_properties(returns):
    fit = M.fit_volatility_model(returns, model_key="M4")
    v95 = M.value_at_risk(fit, 1.0, 0.95, 1e8)
    v99 = M.value_at_risk(fit, 1.0, 0.99, 1e8)
    v95_double = M.value_at_risk(fit, 1.0, 0.95, 2e8)
    assert v99["var_rupiah"] > v95["var_rupiah"] > 0
    assert v95_double["var_rupiah"] == pytest.approx(2 * v95["var_rupiah"])


def test_standardized_quantile_normal_and_t():
    assert M.standardized_quantile("normal", 0.05) == pytest.approx(-1.6449, abs=1e-4)
    assert M.standardized_quantile("t", 0.05, nu=6.89) < 0
    with pytest.raises(ValueError):
        M.standardized_quantile("t", 0.05, nu=2.0)


def test_news_impact_curve_is_asymmetric_for_leverage(returns):
    fit = M.fit_volatility_model(returns, model_key="M4")
    nic = M.news_impact_curve(fit, grid=np.array([-2.0, 2.0]))
    assert nic["varians"].iloc[0] > nic["varians"].iloc[1]


def test_garch_news_impact_curve_is_symmetric(returns):
    fit = M.fit_volatility_model(returns, model_key="M1")
    nic = M.news_impact_curve(fit, grid=np.array([-2.0, 2.0]))
    assert nic["varians"].iloc[0] == pytest.approx(nic["varians"].iloc[1])


def test_too_little_data_raises(returns):
    with pytest.raises(ValueError):
        M.fit_volatility_model(returns.iloc[:100], window=100)


def test_unknown_model_raises(returns):
    with pytest.raises(KeyError):
        M.fit_volatility_model(returns, model_key="M9")


def test_model_info_has_required_keys(returns):
    info = M.model_info(M.fit_volatility_model(returns, model_key="M4"))
    for k in ["model", "parameter", "p_value", "persistensi", "waktu_paruh_hari", "aic", "bic", "konvergen"]:
        assert k in info


def test_read_results_csv_handles_unquoted_comma(tmp_path):
    p = tmp_path / "hasil.csv"
    p.write_text("Model,Spesifikasi,QLIKE\nM4,EGARCH(1,1) Student-t,1.1342\nM1,GARCH(1,1) Normal,1.1701\n")
    df = M.read_results_csv(str(p))
    assert list(df["Model"]) == ["M4", "M1"]
    assert df.loc[0, "Spesifikasi"] == "EGARCH(1,1) Student-t"
    assert df["QLIKE"].dtype.kind == "f"
