"""Dashboard peramalan volatilitas IHSG (Projek Sains Data Kelompok 1, Sains Data ITERA).

Jalankan lokal : streamlit run app.py
Deploy        : Streamlit Community Cloud (lihat README.md)
"""
import io
import logging
import os
from datetime import datetime, timedelta, timezone

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import model as M

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("ihsg_app")

OFFLINE = os.environ.get("IHSG_OFFLINE", "0") == "1"
CSV_PATH = os.environ.get("IHSG_CSV_PATH", M.DEFAULT_CSV)
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
WIB = timezone(timedelta(hours=7))

st.set_page_config(page_title="Volatilitas IHSG", layout="wide")


# ----------------------------------------------------------------------------
# Cache: data disegarkan paling lama tiap 1 jam, model dihitung ulang bila data,
# model, atau panjang jendela berubah.
# ----------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner="Mengambil data IHSG...")
def get_data(use_online: bool, csv_path: str):
    df, source = M.load_prices(use_online=use_online, csv_path=csv_path)
    loaded_at = datetime.now(WIB).strftime("%d-%m-%Y %H:%M WIB")
    return df, source, loaded_at


@st.cache_resource(show_spinner="Mengestimasi model...", max_entries=12)
def get_fit(model_key: str, window: int, last_date: str, _returns: pd.Series):
    return M.fit_volatility_model(_returns, model_key=model_key, window=window)


def rupiah(x: float) -> str:
    return "Rp" + f"{x:,.0f}".replace(",", ".")


def pct(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}".replace(".", ",") + "%"


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
st.sidebar.header("Pengaturan")
model_key = st.sidebar.selectbox(
    "Model", list(M.MODEL_SPECS), index=list(M.MODEL_SPECS).index(M.FINAL_MODEL),
    format_func=lambda k: f"{k} {M.MODEL_SPECS[k]['label']}", key="model",
    help="M4 EGARCH(1,1) Student-t adalah model final penelitian (QLIKE terkecil pada 2025).")
window = st.sidebar.number_input("Panjang jendela estimasi (hari bursa)", min_value=500, max_value=4000,
                                 value=M.DEFAULT_WINDOW, step=50, key="window",
                                 help="Bawaan 1.934 hari, sama dengan panjang data in-sample penelitian.")
horizon = st.sidebar.slider("Horizon ramalan (hari bursa)", 1, 10, 1, key="horizon")
portfolio = st.sidebar.number_input("Nilai portofolio (Rp)", min_value=1_000_000, value=100_000_000,
                                    step=10_000_000, key="portfolio")
confidence = st.sidebar.radio("Tingkat keyakinan VaR", [0.95, 0.99], index=0, horizontal=True,
                              format_func=lambda c: f"{int(c * 100)}%", key="confidence")
use_online = st.sidebar.toggle("Ambil data terbaru dari Yahoo Finance", value=not OFFLINE, key="online",
                               disabled=OFFLINE)
if st.sidebar.button("Muat ulang data", key="reload"):
    get_data.clear()
    get_fit.clear()

# ----------------------------------------------------------------------------
# Data dan model
# ----------------------------------------------------------------------------
st.title("Peramalan Volatilitas IHSG")
st.caption("Model GARCH, EGARCH, dan GJR-GARCH dengan distribusi Normal dan Student-t. "
           "Projek Sains Data Kelompok 1, Program Studi Sains Data ITERA.")

try:
    prices, source, loaded_at = get_data(use_online and not OFFLINE, CSV_PATH)
except Exception as err:
    log.error("Data gagal dimuat: %s", err)
    st.error("Data IHSG gagal dimuat. Pastikan koneksi ke Yahoo Finance tersedia atau berkas "
             "data/data_ihsg_2017_2025.csv ada di repositori.\n\nDetail: " + str(err))
    st.stop()

returns = M.compute_returns(prices["Close"])
last_date = returns.index[-1]
try:
    fit = get_fit(model_key, int(window), str(last_date.date()), returns)
except Exception as err:
    log.error("Estimasi gagal: %s", err)
    st.error(f"Estimasi model gagal: {err}")
    st.stop()

fc = M.forecast_volatility(fit, horizon=int(horizon))
sigma1 = float(fc["sigma"].iloc[0])
var = M.value_at_risk(fit, sigma1, confidence=float(confidence), portfolio_value=float(portfolio))

st.info(f"Sumber data: {source} | data terakhir: {last_date:%d-%m-%Y} | dimuat: {loaded_at} | "
        f"jendela estimasi: {fit.window_start:%d-%m-%Y} s.d. {fit.window_end:%d-%m-%Y} ({fit.nobs} hari)")
if not fit.converged:
    st.warning("Optimisasi tidak konvergen. Hasil perlu ditafsirkan hati-hati; coba ubah panjang jendela.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Ramalan volatilitas hari bursa berikutnya", pct(sigma1))
c2.metric(f"VaR {int(confidence * 100)}% satu hari", rupiah(var["var_rupiah"]), pct(var["var_pct"]),
          delta_color="off")
c3.metric("Persistensi", f"{fit.persistence:.4f}".replace(".", ","))
c4.metric("Waktu paruh guncangan", f"{fit.half_life:.1f} hari".replace(".", ","))

tab_fc, tab_data, tab_par, tab_nic, tab_res = st.tabs(
    ["Ramalan", "Data dan Return", "Parameter Model", "Kurva Dampak Berita", "Hasil Penelitian"])

# ----------------------------------------------------------------------------
with tab_fc:
    vol = pd.DataFrame({"Tanggal": fit.cond_vol.index, "Volatilitas bersyarat (%)": fit.cond_vol.values,
                        "|Return| (%)": (returns.reindex(fit.cond_vol.index) - fit.mu).abs().values})
    dmin, dmax = vol["Tanggal"].min().date(), vol["Tanggal"].max().date()
    rng = st.date_input("Rentang tanggal grafik", value=(max(dmin, dmax - timedelta(days=365)), dmax),
                        min_value=dmin, max_value=dmax, key="range_fc")
    if isinstance(rng, (list, tuple)) and len(rng) == 2:
        vol = vol[(vol["Tanggal"].dt.date >= rng[0]) & (vol["Tanggal"].dt.date <= rng[1])]
    long = vol.melt("Tanggal", var_name="Seri", value_name="Persen")
    chart = alt.Chart(long).mark_line(strokeWidth=1.4).encode(
        x=alt.X("Tanggal:T", title=None), y=alt.Y("Persen:Q", title="%"),
        color=alt.Color("Seri:N", scale=alt.Scale(range=["#1f1f1f", "#a3a3a3"]), legend=alt.Legend(orient="top")),
        tooltip=["Tanggal:T", "Seri:N", alt.Tooltip("Persen:Q", format=".3f")])
    st.altair_chart(chart, use_container_width=True)

    st.subheader("Ramalan ke depan")
    fc_show = fc.assign(**{"Hari ke-": fc["h"], "Varians (%²)": fc["varians"].round(4),
                           "Volatilitas (%)": fc["sigma"].round(4)})[["Hari ke-", "Varians (%²)", "Volatilitas (%)"]]
    st.dataframe(fc_show, hide_index=True, use_container_width=True)

    export = pd.DataFrame({"tanggal": fit.cond_vol.index.date,
                           "return_pct": returns.reindex(fit.cond_vol.index).values,
                           "volatilitas_bersyarat_pct": fit.cond_vol.values})
    buf = io.StringIO()
    export.to_csv(buf, index=False)
    st.download_button("Unduh volatilitas historis (CSV)", buf.getvalue(),
                       file_name=f"volatilitas_{fit.model_key}_{last_date:%Y%m%d}.csv", mime="text/csv",
                       key="dl_hist")
    st.download_button("Unduh ramalan (CSV)", fc.to_csv(index=False),
                       file_name=f"ramalan_{fit.model_key}_{last_date:%Y%m%d}.csv", mime="text/csv", key="dl_fc")

# ----------------------------------------------------------------------------
with tab_data:
    df = pd.DataFrame({"Tanggal": prices.index, "Harga penutupan": prices["Close"].values})
    df = df.merge(returns.rename("Return (%)").reset_index().rename(columns={"Date": "Tanggal"}),
                  on="Tanggal", how="left")
    st.altair_chart(alt.Chart(df).mark_line(color="#1f1f1f", strokeWidth=1.2).encode(
        x=alt.X("Tanggal:T", title=None), y=alt.Y("Harga penutupan:Q", title="Poin indeks",
                                                  scale=alt.Scale(zero=False))),
        use_container_width=True)
    st.altair_chart(alt.Chart(df.dropna()).mark_line(color="#1f1f1f", strokeWidth=0.7).encode(
        x=alt.X("Tanggal:T", title=None), y=alt.Y("Return (%):Q")), use_container_width=True)
    st.subheader("Cari tanggal")
    day = st.date_input("Tanggal", value=df["Tanggal"].iloc[-1].date(), min_value=df["Tanggal"].iloc[0].date(),
                        max_value=df["Tanggal"].iloc[-1].date(), key="search_day")
    hit = df[df["Tanggal"].dt.date == day]
    if hit.empty:
        st.write("Tidak ada perdagangan pada tanggal tersebut (akhir pekan atau libur bursa).")
    else:
        st.dataframe(hit, hide_index=True, use_container_width=True)

# ----------------------------------------------------------------------------
with tab_par:
    par = pd.DataFrame({"Parameter": fit.params.index, "Estimasi": fit.params.values.round(4),
                        "p-value": fit.pvalues.values.round(4)})
    st.dataframe(par, hide_index=True, use_container_width=True)
    info = M.model_info(fit)
    st.write(f"Log-likelihood {fit.loglik:,.2f}; AIC {fit.aic:,.2f}; BIC {fit.bic:,.2f}; "
             f"konvergen: {'ya' if fit.converged else 'tidak'}; waktu estimasi {fit.seconds:.2f} detik.")
    st.download_button("Unduh ringkasan model (JSON)", pd.Series(info).to_json(force_ascii=False, indent=2),
                       file_name=f"model_{fit.model_key}.json", mime="application/json", key="dl_json")

# ----------------------------------------------------------------------------
with tab_nic:
    nic = M.news_impact_curve(fit)
    bench_key = "M2" if fit.dist == "t" else "M1"
    curves = [nic.assign(Model=f"{fit.model_key} {fit.label}")]
    if bench_key != fit.model_key:
        bench = get_fit(bench_key, int(window), str(last_date.date()), returns)
        curves.append(M.news_impact_curve(bench).assign(Model=f"{bench_key} {bench.label}"))
    nic_all = pd.concat(curves)
    st.altair_chart(alt.Chart(nic_all).mark_line(strokeWidth=2).encode(
        x=alt.X("guncangan:Q", title="Guncangan hari sebelumnya (%)"),
        y=alt.Y("varians:Q", title="Varians bersyarat (%²)"),
        strokeDash=alt.StrokeDash("Model:N", legend=alt.Legend(orient="top")),
        color=alt.value("#1f1f1f")), use_container_width=True)
    st.caption("Sisi kiri yang lebih curam berarti guncangan negatif menaikkan volatilitas lebih besar "
               "daripada guncangan positif dengan besaran sama (efek leverage).")

# ----------------------------------------------------------------------------
with tab_res:
    st.write("Hasil penelitian pada data 2017–2025 (estimasi in-sample 2017–2024, evaluasi out-of-sample 2025).")
    st.subheader("Akurasi peramalan out-of-sample 2025")
    st.dataframe(pd.read_csv(os.path.join(RESULTS_DIR, "akurasi_2025.csv")), hide_index=True,
                 use_container_width=True)
    st.subheader("Pemilihan model in-sample 2017–2024")
    st.dataframe(pd.read_csv(os.path.join(RESULTS_DIR, "aic_bic_insample.csv")), hide_index=True,
                 use_container_width=True)
    st.caption("Uji Diebold-Mariano tidak menemukan perbedaan akurasi yang signifikan pada taraf 5%.")

st.caption("Peringatan: dasbor ini adalah alat bantu analisis risiko untuk keperluan akademik, bukan saran investasi.")
