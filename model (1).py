"""Fungsi inti aplikasi peramalan volatilitas IHSG.

Seluruh logika data dan model ada di berkas ini agar dapat diuji terpisah dari
antarmuka Streamlit (lihat folder tests/). Spesifikasi model mengikuti notebook
Analisis_Volatilitas_IHSG.ipynb: persamaan rata-rata berupa konstanta
(ARMA(0,0) terpilih dengan BIC) dan enam kombinasi persamaan varians x distribusi.
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats

log = logging.getLogger("ihsg_app")

TICKER = "^JKSE"
START = "2017-01-01"
DEFAULT_WINDOW = 1934          # panjang data in-sample 2017-2024 pada penelitian
HERE = os.path.dirname(os.path.abspath(__file__))


def find_file(name: str, *subdirs: str) -> str:
    """Cari berkas di subfolder yang disarankan atau langsung di folder utama repo."""
    for sub in subdirs + ("",):
        path = os.path.join(HERE, sub, name)
        if os.path.exists(path):
            return path
    return os.path.join(HERE, subdirs[0] if subdirs else "", name)


DEFAULT_CSV = find_file("data_ihsg_2017_2025.csv", "data")

MODEL_SPECS = {
    "M1": dict(label="GARCH(1,1) Normal", vol_name="GARCH", spec=dict(vol="GARCH", p=1, o=0, q=1), dist="normal"),
    "M2": dict(label="GARCH(1,1) Student-t", vol_name="GARCH", spec=dict(vol="GARCH", p=1, o=0, q=1), dist="t"),
    "M3": dict(label="EGARCH(1,1) Normal", vol_name="EGARCH", spec=dict(vol="EGARCH", p=1, o=1, q=1), dist="normal"),
    "M4": dict(label="EGARCH(1,1) Student-t", vol_name="EGARCH", spec=dict(vol="EGARCH", p=1, o=1, q=1), dist="t"),
    "M5": dict(label="GJR-GARCH(1,1) Normal", vol_name="GJR", spec=dict(vol="GARCH", p=1, o=1, q=1), dist="normal"),
    "M6": dict(label="GJR-GARCH(1,1) Student-t", vol_name="GJR", spec=dict(vol="GARCH", p=1, o=1, q=1), dist="t"),
}
FINAL_MODEL = "M4"


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def _to_number(series: pd.Series, indo: bool = False) -> pd.Series:
    s = series.astype(str).str.strip().str.replace('"', "", regex=False)
    if indo:   # format Indonesia: 7.079,91
        s = s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    else:      # format Inggris: 7,079.91
        s = s.str.replace(",", "", regex=False)
    return pd.to_numeric(s, errors="coerce")


def read_price_csv(path: str) -> pd.DataFrame:
    """Membaca CSV hasil notebook (Date, Close, ...) atau ekspor Investing.com (EN/ID)."""
    raw = pd.read_csv(path)
    cols = {c.strip().strip('"').lower(): c for c in raw.columns}
    indo = "tanggal" in cols
    date_col = cols.get("date") or cols.get("tanggal")
    price_col = cols.get("close") or cols.get("price") or cols.get("terakhir")
    if date_col is None or price_col is None:
        raise ValueError(f"Kolom tanggal/harga tidak dikenali: {list(raw.columns)}")
    is_investing = ("price" in cols) or ("terakhir" in cols)
    fmt = ("%d/%m/%Y" if indo else "%m/%d/%Y") if is_investing else None
    dates = pd.to_datetime(raw[date_col], format=fmt, errors="coerce")
    if dates.isna().mean() > 0.5:
        dates = pd.to_datetime(raw[date_col], dayfirst=indo, errors="coerce")
    def num(c):
        return c.astype(float) if pd.api.types.is_numeric_dtype(c) else _to_number(c, indo=indo)

    out = pd.DataFrame({"Close": num(raw[price_col]).values}, index=pd.DatetimeIndex(dates, name="Date"))
    alias = {"Open": ("open", "pembukaan"), "High": ("high", "tertinggi"), "Low": ("low", "terendah")}
    for name, keys in alias.items():
        src = next((cols[k] for k in keys if k in cols), None)
        if src is not None:
            out[name] = num(raw[src]).values
    return out


def read_results_csv(path: str) -> pd.DataFrame:
    """Membaca tabel hasil penelitian. Tahan terhadap kolom Spesifikasi yang memuat koma tanpa tanda kutip,
    misalnya GJR-GARCH(1,1) Student-t."""
    import csv
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.reader(f) if r]
    header, body = rows[0], rows[1:]
    fixed = []
    for r in body:
        extra = len(r) - len(header)
        if extra > 0:  # gabungkan kembali bagian Spesifikasi yang terpecah
            r = [r[0], ",".join(r[1:2 + extra])] + r[2 + extra:]
        fixed.append(r)
    df = pd.DataFrame(fixed, columns=header)
    for c in df.columns:
        conv = pd.to_numeric(df[c], errors="coerce")
        if conv.notna().all():
            df[c] = conv
    return df


def download_yahoo(start: str = START, end: str | None = None) -> pd.DataFrame:
    import yfinance as yf
    raw = yf.download(TICKER, start=start, end=end, auto_adjust=False, progress=False)
    if raw is None or len(raw) == 0:
        raise RuntimeError("Yahoo Finance tidak mengembalikan data")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    df = raw[[c for c in ["Open", "High", "Low", "Close"] if c in raw.columns]].copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "Date"
    return df


def clean_prices(df: pd.DataFrame, start: str = START) -> pd.DataFrame:
    """Langkah pembersihan yang sama dengan notebook (subbab 4.3.1 laporan)."""
    out = df[~df.index.isna()]
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out = out.loc[out.index >= pd.Timestamp(start)]
    out = out[out["Close"].notna() & (out["Close"] > 0)]
    return out


def load_prices(use_online: bool = True, csv_path: str = DEFAULT_CSV, start: str = START) -> tuple[pd.DataFrame, str]:
    """Mengambil data terbaru dari Yahoo Finance; jika gagal, memakai CSV cadangan.

    Mengembalikan (data, keterangan_sumber).
    """
    errors = []
    if use_online:
        try:
            t0 = time.time()
            df = clean_prices(download_yahoo(start=start), start)
            log.info("Data Yahoo Finance: %d baris, %.1f detik", len(df), time.time() - t0)
            return df, "Yahoo Finance (^JKSE, daring)"
        except Exception as err:   # jaringan, rate limit, perubahan API
            errors.append(f"Yahoo Finance: {err}")
            log.warning("Unduh Yahoo Finance gagal: %s", err)
    if csv_path and os.path.exists(csv_path):
        df = clean_prices(read_price_csv(csv_path), start)
        log.info("Data CSV cadangan: %d baris (%s)", len(df), csv_path)
        return df, f"CSV cadangan ({os.path.basename(csv_path)})"
    errors.append(f"CSV cadangan tidak ditemukan: {csv_path}")
    raise RuntimeError("; ".join(errors))


def compute_returns(close: pd.Series) -> pd.Series:
    """Return logaritmik dalam persen, persamaan (2.2)."""
    return (100 * np.log(close.astype(float)).diff()).dropna().rename("r")


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
def persistence(vol_name: str, params: pd.Series) -> float:
    a = float(params.get("alpha[1]", 0.0))
    b = float(params.get("beta[1]", 0.0))
    g = float(params.get("gamma[1]", 0.0))
    if vol_name == "EGARCH":
        return b
    if vol_name == "GJR":
        return a + b + 0.5 * g
    return a + b


def half_life(pers: float) -> float:
    return float(np.log(0.5) / np.log(pers)) if 0 < pers < 1 else float("inf")


@dataclass
class FitResult:
    model_key: str
    label: str
    vol_name: str
    dist: str
    mu: float
    params: pd.Series
    pvalues: pd.Series
    loglik: float
    aic: float
    bic: float
    converged: bool
    persistence: float
    half_life: float
    nobs: int
    window_start: pd.Timestamp
    window_end: pd.Timestamp
    seconds: float
    cond_vol: pd.Series = field(repr=False)
    res: object = field(repr=False, default=None)


def fit_volatility_model(returns: pd.Series, model_key: str = FINAL_MODEL, window: int = DEFAULT_WINDOW) -> FitResult:
    """Estimasi satu model pada `window` return terakhir.

    Persamaan rata-rata adalah konstanta (rata-rata jendela), sama dengan
    ARMA(0,0); residualnya dimodelkan dengan mean="Zero" seperti di notebook.
    """
    if model_key not in MODEL_SPECS:
        raise KeyError(f"Model tidak dikenal: {model_key}")
    spec = MODEL_SPECS[model_key]
    y = returns.dropna().iloc[-window:] if window else returns.dropna()
    if len(y) < 250:
        raise ValueError(f"Data terlalu sedikit untuk estimasi ({len(y)} < 250 observasi)")
    mu = float(y.mean())
    eps = y - mu
    t0 = time.time()
    am = arch_model(eps, mean="Zero", dist=spec["dist"], rescale=False, **spec["spec"])
    res = am.fit(disp="off", options={"maxiter": 3000})
    secs = time.time() - t0
    pers = persistence(spec["vol_name"], res.params)
    log.info("Estimasi %s (%s): n=%d, %.2f detik, konvergen=%s", model_key, spec["label"], len(y), secs,
             res.convergence_flag == 0)
    return FitResult(
        model_key=model_key, label=spec["label"], vol_name=spec["vol_name"], dist=spec["dist"], mu=mu,
        params=res.params, pvalues=res.pvalues, loglik=float(res.loglikelihood), aic=float(res.aic),
        bic=float(res.bic), converged=res.convergence_flag == 0, persistence=pers, half_life=half_life(pers),
        nobs=len(y), window_start=y.index[0], window_end=y.index[-1], seconds=secs,
        cond_vol=res.conditional_volatility.rename("sigma"), res=res,
    )


def forecast_volatility(fit: FitResult, horizon: int = 1) -> pd.DataFrame:
    """Ramalan varians dan simpangan baku bersyarat 1..horizon hari bursa ke depan."""
    if horizon < 1:
        raise ValueError("horizon minimal 1")
    method = "analytic" if (fit.vol_name != "EGARCH" or horizon == 1) else "simulation"
    kw = dict(horizon=horizon, reindex=False, method=method)
    if method == "simulation":
        kw.update(simulations=2000)
    var = fit.res.forecast(**kw).variance.iloc[-1].to_numpy()
    return pd.DataFrame({"h": np.arange(1, horizon + 1), "varians": var, "sigma": np.sqrt(var)})


def standardized_quantile(dist: str, alpha: float, nu: float | None = None) -> float:
    """Kuantil kiri galat terstandar (varians 1)."""
    if dist == "t":
        if nu is None or nu <= 2:
            raise ValueError("nu harus > 2 untuk distribusi Student-t")
        return float(stats.t.ppf(alpha, nu) * np.sqrt((nu - 2) / nu))
    return float(stats.norm.ppf(alpha))


def value_at_risk(fit: FitResult, sigma_pct: float, confidence: float = 0.95, portfolio_value: float = 1e8) -> dict:
    """VaR satu hari parametrik dari ramalan sigma (dalam persen)."""
    nu = float(fit.params["nu"]) if "nu" in fit.params.index else None
    q = standardized_quantile(fit.dist, 1 - confidence, nu)
    loss_pct = -(fit.mu + q * sigma_pct)        # persen, positif = rugi
    return {"confidence": confidence, "quantile": q, "var_pct": loss_pct,
            "var_rupiah": loss_pct / 100.0 * portfolio_value}


def news_impact_curve(fit: FitResult, grid: np.ndarray | None = None, s2: float | None = None) -> pd.DataFrame:
    """Kurva dampak berita (Engle dan Ng): sigma_t^2 sebagai fungsi guncangan eps_{t-1}.

    Varians periode sebelumnya ditetapkan pada varians sampel residual jendela.
    """
    if grid is None:
        grid = np.linspace(-6, 6, 241)
    p = fit.params
    if s2 is None:
        s2 = float(np.var(fit.res.resid))
    if fit.vol_name == "EGARCH":
        z = grid / np.sqrt(s2)
        h = np.exp(p["omega"] + p["alpha[1]"] * (np.abs(z) - np.sqrt(2 / np.pi))
                   + p.get("gamma[1]", 0.0) * z + p["beta[1]"] * np.log(s2))
    else:
        g = float(p.get("gamma[1]", 0.0))
        h = p["omega"] + (p["alpha[1]"] + g * (grid < 0)) * grid ** 2 + p["beta[1]"] * s2
    return pd.DataFrame({"guncangan": grid, "varians": h})


def model_info(fit: FitResult) -> dict:
    """Ringkasan model untuk ditampilkan atau diekspor (setara GET /model/info)."""
    return {
        "model": fit.model_key, "spesifikasi": fit.label, "jumlah_observasi": fit.nobs,
        "jendela_awal": str(fit.window_start.date()), "jendela_akhir": str(fit.window_end.date()),
        "konstanta_rata_rata": round(fit.mu, 6),
        "parameter": {k: round(float(v), 6) for k, v in fit.params.items()},
        "p_value": {k: round(float(v), 6) for k, v in fit.pvalues.items()},
        "persistensi": round(fit.persistence, 6), "waktu_paruh_hari": round(fit.half_life, 2),
        "log_likelihood": round(fit.loglik, 4), "aic": round(fit.aic, 4), "bic": round(fit.bic, 4),
        "konvergen": bool(fit.converged), "detik_estimasi": round(fit.seconds, 3),
    }
