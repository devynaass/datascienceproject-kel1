"""Dashboard peramalan volatilitas IHSG (Projek Sains Data Kelompok 1, Sains Data ITERA).

Jalankan lokal : streamlit run app.py
Deploy        : Streamlit Community Cloud (lihat README.md)
"""
import html
import inspect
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
WIB = timezone(timedelta(hours=7))

# Palet dark finance: hijau = IHSG naik, merah = IHSG turun/aksen aktif
UP, DOWN = "#2EBD6B", "#F0524D"
UP_LT, DOWN_LT = "#4ADE80", "#FF6B6B"          # untuk teks kecil di atas latar gelap
ACCENT = "#D43F52"                              # aksen utama widget (selaras dengan config.toml)
INK, MUTED = "#EEF1F5", "#A8B6C8"              # teks utama dan teks sekunder
PAPER, PAPER2, PANEL, RULE = "#1B2635", "#16202E", "#26364A", "#3A4A60"
GRID, BAR, DEEP = "#34445A", "#647895", "#142033"
FONT_BODY, FONT_HEAD, FONT_MONO = "IBM Plex Sans", "DM Serif Display", "IBM Plex Mono"
CHART_FONT = f"'{FONT_BODY}', 'Helvetica Neue', Arial, sans-serif"

EVENTS = [("2020-03-02", "Kasus pertama COVID-19", "COVID-19"), ("2022-12-30", "PPKM dicabut", "PPKM dicabut"),
          ("2025-03-18", "Trading halt 18 Maret 2025", "Trading halt"), ("2025-04-08", "Trading halt 8 April 2025", "")]
SUBPERIODS = [("2017-01-01", "2020-02-28", "Pra-COVID-19", "#2B3B54"),
              ("2020-03-01", "2022-12-30", "COVID-19", "#4A2C36"),
              ("2022-12-31", "2100-12-31", "Pasca-COVID-19", "#21473A")]

st.set_page_config(page_title="Volatilitas IHSG | Kelompok 1", layout="wide")

# ----------------------------------------------------------------------------
# Gaya halaman
# ----------------------------------------------------------------------------
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
.stApp {{
    background: {PAPER};
    --gdg-bg-cell: {PANEL};
    --gdg-bg-cell-medium: {PANEL};
    --gdg-bg-header: {PAPER2};
    --gdg-bg-header-hovered: {GRID};
    --gdg-bg-header-has-focus: {GRID};
    --gdg-text-dark: {INK};
    --gdg-text-medium: {MUTED};
    --gdg-text-light: {MUTED};
    --gdg-text-header: {INK};
    --gdg-border-color: {RULE};
    --gdg-accent-color: {ACCENT};
    --gdg-accent-light: {GRID};
}}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] {{ background: {PAPER2}; border-right: 1px solid {RULE}; }}
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp button, .stApp td, .stApp th,
.stApp [data-testid="stMarkdownContainer"] {{ font-family: '{FONT_BODY}', system-ui, sans-serif; }}
/* Kontras teks dan widget: label harus terbaca di atas latar navy */
.stApp {{ color: {INK}; }}
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li {{
    color: {INK} !important;
}}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] small,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] small,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] em {{
    color: {MUTED} !important;
}}

/* Dropdown, input angka, tanggal, dan kotak teks: hilangkan bidang putih */
.stApp [data-testid="stSidebar"] [data-baseweb="select"] > div,
.stApp [data-testid="stSidebar"] [data-baseweb="select"] [role="combobox"],
.stApp [data-testid="stSidebar"] [data-baseweb="input"] > div,
.stApp [data-testid="stSidebar"] [data-testid="stNumberInput"] [data-baseweb="input"] > div,
.stApp [data-testid="stSidebar"] [data-testid="stDateInput"] input,
.stApp [data-testid="stSidebar"] [data-testid="stTextInput"] input,
.stApp [data-testid="stSidebar"] textarea,
.stApp [data-baseweb="select"] > div,
.stApp [data-baseweb="input"] > div,
.stApp [data-testid="stDateInput"] input,
.stApp [data-testid="stTextInput"] input,
.stApp textarea {{
    background: {PANEL} !important;
    background-color: {PANEL} !important;
    color: {INK} !important;
    border-color: {RULE} !important;
    box-shadow: none !important;
}}
.stApp [data-baseweb="select"] input,
.stApp [data-baseweb="input"] input,
.stApp [data-testid="stNumberInput"] input,
.stApp input,
.stApp textarea {{
    background: transparent !important;
    background-color: transparent !important;
    color: {INK} !important;
    -webkit-text-fill-color: {INK} !important;
    caret-color: {INK} !important;
}}
.stApp [data-baseweb="select"] [data-testid="stSelectboxVirtualDropdown"],
.stApp [data-baseweb="select"] svg {{
    color: {INK} !important;
    fill: {MUTED} !important;
}}
.stApp [data-testid="stNumberInput"] button {{
    background: {PANEL} !important;
    background-color: {PANEL} !important;
    color: {INK} !important;
    border-color: {RULE} !important;
}}
.stApp [data-testid="stNumberInput"] button:hover {{
    background: {GRID} !important;
    border-color: {ACCENT} !important;
}}

/* Tabel Streamlit / Glide Data Grid: samakan dengan panel dark finance */
.stApp [data-testid="stDataFrame"],
.stApp [data-testid="stDataFrame"] > div,
.stApp [data-testid="stDataFrame"] iframe {{
    background-color: {PANEL} !important;
    color: {INK} !important;
    border-color: {RULE} !important;
    color-scheme: dark;
    --gdg-bg-cell: {PANEL};
    --gdg-bg-cell-medium: {PANEL};
    --gdg-bg-header: {PAPER2};
    --gdg-bg-header-hovered: {GRID};
    --gdg-bg-header-has-focus: {GRID};
    --gdg-text-dark: {INK};
    --gdg-text-medium: {MUTED};
    --gdg-text-light: {MUTED};
    --gdg-text-header: {INK};
    --gdg-border-color: {RULE};
    --gdg-accent-color: {ACCENT};
    --gdg-accent-light: {GRID};
}}
.stApp [data-testid="stTable"] {{
    background: {PANEL} !important;
    color: {INK} !important;
}}

/* Radio, toggle, slider, dan tombol */
.stApp [data-testid="stRadio"] label,
.stApp [data-testid="stCheckbox"] label,
.stApp [data-testid="stToggle"] label {{
    color: {INK} !important;
}}
.stApp [data-testid="stSlider"] [data-testid="stMarkdownContainer"] p {{
    color: {INK} !important;
}}
.stApp [data-testid="stButton"] button,
.stApp [data-testid="stDownloadButton"] button,
[data-testid="stSidebar"] [data-testid="stButton"] button {{
    background-color: {PANEL} !important;
    color: {INK} !important;
    border: 1px solid {RULE} !important;
}}
.stApp [data-testid="stButton"] button:hover,
.stApp [data-testid="stDownloadButton"] button:hover,
[data-testid="stSidebar"] [data-testid="stButton"] button:hover {{
    border-color: {ACCENT} !important;
    color: #FFFFFF !important;
}}

/* Dropdown Model: bidang utama dan menu pilihan saat dibuka */
/* Bidang selectbox yang tertutup */
[data-testid="stSelectbox"] [role="combobox"],
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] [data-testid="stSelectbox"] [role="combobox"],
[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] > div {{
    background: {PANEL} !important;
    background-color: {PANEL} !important;
    color: {INK} !important;
    border-color: {RULE} !important;
    box-shadow: none !important;
}}
[data-testid="stSelectbox"] input,
[data-testid="stSelectbox"] [role="combobox"] *,
[data-testid="stSidebar"] [data-testid="stSelectbox"] [role="combobox"] * {{
    color: {INK} !important;
    -webkit-text-fill-color: {INK} !important;
}}
[data-testid="stSelectbox"] svg,
[data-testid="stSidebar"] [data-testid="stSelectbox"] svg {{
    fill: {MUTED} !important;
    color: {MUTED} !important;
}}

/* Menu dropdown: selector untuk Streamlit baru dan versi BaseWeb sebelumnya.
   Menu dirender di luar .stApp, sehingga selector ini sengaja tidak dibatasi .stApp. */
[data-testid="stSelectboxVirtualDropdown"],
[data-testid="stSelectboxVirtualDropdown"] > div,
[data-baseweb="popover"] [role="listbox"],
[data-baseweb="popover"] [role="option"],
div[role="listbox"] {{
    background: {PANEL} !important;
    background-color: {PANEL} !important;
    color: {INK} !important;
    border-color: {RULE} !important;
    color-scheme: dark;
}}
[data-testid="stSelectboxVirtualDropdown"] [role="option"],
[data-baseweb="popover"] [role="option"],
div[role="listbox"] [role="option"] {{
    background-color: {PANEL} !important;
    color: {INK} !important;
}}
[data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover,
[data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"],
[data-baseweb="popover"] [role="option"]:hover,
div[role="listbox"] [role="option"]:hover {{
    background-color: {GRID} !important;
    color: #FFFFFF !important;
}}
[data-testid="stSelectboxVirtualDropdown"] [role="option"] *,
[data-baseweb="popover"] [role="option"] * {{
    color: inherit !important;
}}
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {{ font-family: '{FONT_HEAD}', Georgia, serif !important; font-weight: 400 !important; color: {INK}; }}
[data-testid="stMetricValue"], [data-testid="stMetricDelta"], .mono {{ font-family: '{FONT_MONO}', monospace !important; }}
[data-testid="stMetric"] {{
    background: {PANEL};
    border: 1px solid {RULE};
    border-top: 3px solid #4A5E7A;
    border-radius: 6px;
    padding: 12px 14px 10px;
    height: 180px;
    min-height: 180px;
    box-sizing: border-box;
}}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {{ white-space: normal !important; overflow: visible !important; text-overflow: clip !important; }}
[data-testid="stMetricLabel"] {{ min-height: 2.5em; align-items: flex-start !important; }}
[data-testid="stMetricLabel"] p {{ font-size: .78rem !important; text-transform: uppercase; letter-spacing: .06em; color: {MUTED} !important; font-weight: 600; }}
[data-testid="stMetricValue"] {{ font-size: 1.65rem !important; color: {INK} !important; }}

/* Navigasi tab:
   - normal/tidak dipilih: abu terang agar terbaca
   - hover/fokus tetapi belum dipilih: merah
   - tab yang sedang dipilih: hijau
*/
.stTabs [data-baseweb="tab"],
.stTabs [data-baseweb="tab"] *,
.stTabs [role="tab"],
.stTabs [role="tab"] * {{
    color: {MUTED} !important;
    font-weight: 600;
    letter-spacing: .02em;
    opacity: 1 !important;
}}

/* Kursor berada di atas tab yang belum dipilih */
.stTabs [data-baseweb="tab"]:not([aria-selected="true"]):hover,
.stTabs [data-baseweb="tab"]:not([aria-selected="true"]):hover *,
.stTabs [role="tab"]:not([aria-selected="true"]):hover,
.stTabs [role="tab"]:not([aria-selected="true"]):hover *,
.stTabs [data-baseweb="tab"]:not([aria-selected="true"]):focus-visible,
.stTabs [data-baseweb="tab"]:not([aria-selected="true"]):focus-visible * {{
    color: {ACCENT} !important;
}}

/* Tab yang sudah dipilih */
.stTabs [data-baseweb="tab"][aria-selected="true"],
.stTabs [data-baseweb="tab"][aria-selected="true"] *,
.stTabs [role="tab"][aria-selected="true"],
.stTabs [role="tab"][aria-selected="true"] * {{
    color: {UP_LT} !important;
}}

/* Garis indikator mengikuti warna hijau tab aktif */
.stTabs [data-baseweb="tab-highlight"] {{
    background-color: {UP} !important;
}}
.stTabs [data-baseweb="tab-border"] {{
    background-color: {RULE} !important;
}}

/* masthead */
.mast {{ display: flex; justify-content: space-between; align-items: stretch; gap: 24px; background: linear-gradient(135deg, #183D30 0%, #1D2D45 55%, #3D2433 100%);
        border: 1px solid {RULE}; color: #EDEAE0; border-radius: 6px; padding: 22px 26px; margin: 4px 0 0; position: relative; overflow: hidden; }}
.mast:before {{ content: ""; position: absolute; inset: 0; opacity: .07; pointer-events: none;
        background-image: repeating-linear-gradient(0deg, #fff 0 1px, transparent 1px 28px),
                          repeating-linear-gradient(90deg, #fff 0 1px, transparent 1px 28px); }}
.kicker {{ font-family: '{FONT_MONO}', monospace; font-size: 11px; letter-spacing: .18em; color: {UP_LT}; text-transform: uppercase; }}
.mast h1.title {{ font-family: '{FONT_HEAD}', Georgia, serif !important; font-size: 44px; line-height: 1.05; margin: 6px 0 8px;
        color: #F7F4EA !important; padding: 0; }}
.mast .sub {{ font-size: 15px; color: #C9C5B8; max-width: 640px; }}
.quote {{ min-width: 300px; text-align: right; position: relative; }}
.quote .sym {{ font-family: '{FONT_MONO}', monospace; font-size: 12px; letter-spacing: .12em; color: #A8A396; }}
.quote .px {{ font-family: '{FONT_MONO}', monospace; font-size: 34px; font-weight: 600; color: #F7F4EA; line-height: 1.1; }}
.quote .chg {{ font-family: '{FONT_MONO}', monospace; font-size: 15px; font-weight: 600; }}
.quote .dt {{ font-size: 12px; color: #A8A396; margin-bottom: 6px; }}
.up {{ color: {UP_LT}; }} .down {{ color: {DOWN_LT}; }}

/* pita ticker */
.tape {{ overflow: hidden; white-space: nowrap; background: {DEEP}; border: 1px solid {RULE}; border-top: none; border-radius: 0 0 6px 6px; margin: 0 0 14px;
        }}
.tape-track {{ display: inline-block; padding: 7px 0; animation: tape 48s linear infinite; }}
.tape:hover .tape-track {{ animation-play-state: paused; }}
.tape span.item {{ font-family: '{FONT_MONO}', monospace; font-size: 13px; color: #E9E6DC; margin: 0 22px; }}
.tape b {{ color: #A8A396; font-weight: 500; margin-right: 8px; }}
@keyframes tape {{ from {{ transform: translateX(0); }} to {{ transform: translateX(-50%); }} }}

/* status, judul bagian, kartu, kaki halaman */
.status {{ font-size: 13px; color: {MUTED}; border-left: 3px solid {UP}; padding: 4px 10px; margin: 0 0 12px; background: {PANEL}; }}
.status b {{ color: {INK}; }}
.sec {{ display: flex; align-items: center; gap: 10px; margin: 18px 0 6px; }}
.sec h3 {{ margin: 0 !important; padding: 0 !important; font-size: 1.45rem !important; }}
.sec .tag {{ font-size: 12px; color: {MUTED}; }}
.legend-inline span {{ display: inline-flex; align-items: center; gap: 6px; margin-right: 16px; font-size: 12.5px; color: {MUTED}; }}
.legend-inline i {{ display: inline-block; width: 16px; height: 3px; }}
.cards {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; margin: 6px 0 14px; }}
.card {{ background: {PANEL}; border: 1px solid {RULE}; border-radius: 4px; padding: 14px 16px; }}
.card .rm {{ font-family: '{FONT_MONO}', monospace; font-size: 11px; letter-spacing: .14em; color: {UP_LT}; }}
.card h4 {{ font-size: 1.15rem !important; margin: 4px 0 6px !important; padding: 0 !important; }}
.card p {{ font-size: 14px; color: #C6CEDA; margin: 0; }}
.brand {{ display: flex; gap: 10px; align-items: center; padding: 4px 0 12px; border-bottom: 1px solid {RULE}; margin-bottom: 10px; }}
.brand .name {{ font-family: '{FONT_HEAD}', Georgia, serif; font-size: 22px; color: {INK}; line-height: 1; }}
.brand .desc {{ font-family: '{FONT_MONO}', monospace; font-size: 10.5px; letter-spacing: .1em; color: {MUTED}; }}
.foot {{ margin-top: 28px; padding: 12px 0 4px; border-top: 1px solid {RULE}; font-size: 12.5px; color: {MUTED};
        display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap; }}
@media (max-width: 900px) {{ .mast {{ flex-direction: column; }} .quote {{ text-align: left; }} .cards {{ grid-template-columns: 1fr; }} }}


/* -----------------------------------------------------------------
   DARK THEME OVERRIDE: seluruh input, kalender, tabel, dan permukaan
   widget Streamlit. Selector popover tidak dibatasi .stApp karena
   kalender/menu dapat dirender di portal luar root aplikasi.
------------------------------------------------------------------ */
:root {{
    color-scheme: dark;
    --gdg-bg-cell: #26364A;
    --gdg-bg-cell-medium: #26364A;
    --gdg-bg-header: #16202E;
    --gdg-bg-header-hovered: #34445A;
    --gdg-bg-header-has-focus: #34445A;
    --gdg-text-dark: #EEF1F5;
    --gdg-text-medium: #A8B6C8;
    --gdg-text-light: #A8B6C8;
    --gdg-text-header: #EEF1F5;
    --gdg-border-color: #3A4A60;
    --gdg-accent-color: #D43F52;
    --gdg-accent-light: #34445A;
}}

/* Input angka, teks, tanggal, textarea, dan seluruh wrapper BaseWeb */
.stApp [data-baseweb="input"],
.stApp [data-baseweb="base-input"],
.stApp [data-testid="stDateInput"] [data-testid="stDateInputField"],
.stApp [data-testid="stNumberInput"] [data-baseweb="input"],
.stApp [data-testid="stNumberInput"] [data-baseweb="input"] > div,
.stApp [data-testid="stTextInput"] [data-baseweb="input"],
.stApp [data-testid="stTextInput"] [data-baseweb="input"] > div,
.stApp [data-testid="stDateInput"] [data-baseweb="input"],
.stApp [data-testid="stDateInput"] [data-baseweb="input"] > div,
.stApp [data-testid="stDateInput"] input,
.stApp [data-testid="stTimeInput"] input,
.stApp textarea,
.stApp input:not([type="checkbox"]):not([type="radio"]):not([type="range"]) {{
    background: #26364A !important;
    background-color: #26364A !important;
    color: #EEF1F5 !important;
    -webkit-text-fill-color: #EEF1F5 !important;
    border-color: #3A4A60 !important;
    caret-color: #EEF1F5 !important;
    box-shadow: none !important;
    color-scheme: dark;
}}
.stApp [data-testid="stNumberInput"] button {{
    background: #26364A !important;
    color: #EEF1F5 !important;
    border-color: #3A4A60 !important;
}}
.stApp [data-testid="stNumberInput"] button:hover,
.stApp [data-testid="stDateInput"] button:hover {{
    background: #34445A !important;
    border-color: #D43F52 !important;
}}
.stApp input::placeholder,
.stApp textarea::placeholder {{
    color: #A8B6C8 !important;
    -webkit-text-fill-color: #A8B6C8 !important;
    opacity: 1 !important;
}}
.stApp [data-testid="stDateInput"] svg,
.stApp [data-testid="stNumberInput"] svg {{
    color: #A8B6C8 !important;
    fill: #A8B6C8 !important;
}}

/* Kalender date picker dan popover BaseWeb */
[data-baseweb="popover"],
[data-baseweb="popover"] > div,
[data-baseweb="calendar"],
[data-baseweb="calendar"] > div,
[data-baseweb="datepicker"] {{
    background: #223044 !important;
    background-color: #223044 !important;
    color: #EEF1F5 !important;
    border-color: #3A4A60 !important;
    color-scheme: dark;
}}
[data-baseweb="calendar"] *,
[data-baseweb="popover"] [role="dialog"] *,
[data-baseweb="popover"] [role="grid"] *,
[data-baseweb="popover"] [role="gridcell"] {{
    color: #EEF1F5 !important;
}}
[data-baseweb="calendar"] button,
[data-baseweb="popover"] [role="gridcell"] button {{
    background: transparent !important;
    color: #EEF1F5 !important;
    border-color: transparent !important;
}}
[data-baseweb="calendar"] button:hover,
[data-baseweb="popover"] [role="gridcell"] button:hover {{
    background: #34445A !important;
    color: #FFFFFF !important;
}}
[data-baseweb="calendar"] [aria-selected="true"],
[data-baseweb="calendar"] [aria-selected="true"] button,
[data-baseweb="popover"] [aria-selected="true"] {{
    background: #2EBD6B !important;
    color: #142033 !important;
}}
[data-baseweb="calendar"] [aria-disabled="true"] {{
    color: #718096 !important;
}}

/* Menu dropdown yang dirender di luar .stApp */
[data-baseweb="popover"] [role="listbox"],
[data-baseweb="popover"] [role="option"],
[data-testid="stSelectboxVirtualDropdown"],
[data-testid="stSelectboxVirtualDropdown"] [role="option"] {{
    background: #26364A !important;
    color: #EEF1F5 !important;
    border-color: #3A4A60 !important;
}}
[data-baseweb="popover"] [role="option"]:hover,
[data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover {{
    background: #34445A !important;
    color: #FFFFFF !important;
}}

/* Tabel HTML Streamlit (st.table) dan tabel native */
.stApp [data-testid="stTable"],
.stApp [data-testid="stTable"] table,
.stApp [data-testid="stTable"] thead,
.stApp [data-testid="stTable"] tbody,
.stApp [data-testid="stTable"] tr,
.stApp [data-testid="stTable"] th,
.stApp [data-testid="stTable"] td,
.stApp table {{
    background-color: #26364A !important;
    color: #EEF1F5 !important;
    border-color: #3A4A60 !important;
}}
.stApp [data-testid="stTable"] th,
.stApp table thead th {{
    background-color: #16202E !important;
    color: #EEF1F5 !important;
}}
.stApp [data-testid="stTable"] tbody tr:nth-child(even),
.stApp table tbody tr:nth-child(even) {{
    background-color: #223044 !important;
}}
.stApp [data-testid="stTable"] tbody tr:hover,
.stApp table tbody tr:hover {{
    background-color: #34445A !important;
}}

/* HEADER TABEL: override langsung untuk tabel HTML/Pandas Styler.
   Tabel dashboard menggunakan st.table agar warna header dapat dikendalikan CSS. */
.stApp [data-testid="stTable"] table,
.stApp [data-testid="stTable"] thead,
.stApp [data-testid="stTable"] thead tr,
.stApp [data-testid="stTable"] thead th,
.stApp [data-testid="stTable"] th,
.stApp table thead th,
.stApp table th.col_heading {{
    background: #16202E !important;
    background-color: #16202E !important;
    color: #EEF1F5 !important;
    border-color: #3A4A60 !important;
}}
.stApp [data-testid="stTable"] tbody,
.stApp [data-testid="stTable"] tbody tr,
.stApp [data-testid="stTable"] tbody td,
.stApp table tbody td {{
    background: #26364A !important;
    background-color: #26364A !important;
    color: #EEF1F5 !important;
    border-color: #3A4A60 !important;
}}
.stApp [data-testid="stTable"] table {{
    border-collapse: collapse !important;
}}

/* Toolbar/aksi grafik Altair agar tidak muncul sebagai kotak putih */
.stApp .vega-embed .vega-actions,
.stApp .vega-embed .vega-actions a,
.stApp .vega-embed .vega-actions button,
.stApp .vega-embed .vega-bindings,
.stApp .vega-embed .vega-bindings select,
.stApp .vega-embed .vega-bindings input {{
    background: {PANEL} !important;
    background-color: {PANEL} !important;
    color: {INK} !important;
    border-color: {RULE} !important;
}}

/* Permukaan luar tabel, termasuk area resize dan ruang di bawah grid */
.stApp [data-testid="stDataFrame"],
.stApp [data-testid="stDataFrameResizable"],
.stApp [data-testid="stDataEditor"],
.stApp [data-testid="stTable"] {{
    background: {PANEL} !important;
    background-color: {PANEL} !important;
    color: {INK} !important;
    border: 1px solid {RULE} !important;
    color-scheme: dark !important;
}}

/* DataFrame berbasis Glide canvas: tema dibaca dari custom properties */
.stApp [data-testid="stDataFrame"],
.stApp [data-testid="stDataFrame"] > div,
.stApp [data-testid="stDataFrame"] iframe,
.stApp [data-testid="stDataEditor"],
.stApp [data-testid="stDataEditor"] > div,
.stApp [data-testid="stDataEditor"] iframe {{
    background: #26364A !important;
    background-color: #26364A !important;
    color: #EEF1F5 !important;
    border-color: #3A4A60 !important;
    color-scheme: dark !important;
    --gdg-bg-cell: #26364A !important;
    --gdg-bg-cell-medium: #26364A !important;
    --gdg-bg-header: #16202E !important;
    --gdg-bg-header-hovered: #34445A !important;
    --gdg-bg-header-has-focus: #34445A !important;
    --gdg-text-dark: #EEF1F5 !important;
    --gdg-text-medium: #A8B6C8 !important;
    --gdg-text-light: #A8B6C8 !important;
    --gdg-text-header: #EEF1F5 !important;
    --gdg-border-color: #3A4A60 !important;
    --gdg-accent-color: #D43F52 !important;
    --gdg-accent-light: #34445A !important;
}}

/* Panel bawaan widget, expander, container, form, dan area pesan */
.stApp [data-testid="stExpander"] details,
.stApp [data-testid="stExpander"] summary,
.stApp [data-testid="stForm"],
.stApp [data-testid="stAlert"],
.stApp [data-testid="stNotification"],
.stApp [data-testid="stPopover"] > div {{
    background-color: #223044 !important;
    color: #EEF1F5 !important;
    border-color: #3A4A60 !important;
}}
.stApp [data-testid="stExpander"] summary:hover {{
    background-color: #34445A !important;
}}
.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stCaptionContainer"] *,
.stApp [data-testid="stHelp"] {{
    color: #A8B6C8 !important;
}}

</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Format angka dan ornamen
# ----------------------------------------------------------------------------
def idn(x: float, nd: int = 2) -> str:
    return f"{x:,.{nd}f}".replace(",", "#").replace(".", ",").replace("#", ".")


def rupiah(x: float) -> str:
    return "Rp" + idn(x, 0)


def pct(x: float, nd: int = 2) -> str:
    return idn(x, nd) + "%"


def arrow(x: float) -> str:
    return "▲" if x > 0 else ("▼" if x < 0 else "■")


def ohlc(prices: pd.DataFrame) -> pd.DataFrame:
    """Lengkapi Open/High/Low bila sumber data hanya punya Close."""
    d = prices.copy()
    if "Open" not in d or d["Open"].isna().all():
        d["Open"] = d["Close"].shift(1).fillna(d["Close"])
    for c in ("High", "Low"):
        if c not in d or d[c].isna().all():
            d[c] = np.nan
    d["High"] = d[["High", "Open", "Close"]].max(axis=1)
    d["Low"] = d[["Low", "Open", "Close"]].min(axis=1)
    return d


def candles_svg(d: pd.DataFrame, n: int = 36, w: int = 300, h: int = 70, up: str = UP_LT, down: str = DOWN_LT) -> str:
    """Grafik lilin mini dari data asli, dipakai sebagai ornamen."""
    x = d.tail(n)
    lo, hi = float(x["Low"].min()), float(x["High"].max())
    span = hi - lo or 1.0
    step = w / len(x)
    bw = max(2.0, step * 0.55)
    y = lambda v: h - (float(v) - lo) / span * (h - 4) - 2
    parts = []
    for i, (_, r) in enumerate(x.iterrows()):
        cx = i * step + step / 2
        col = up if r["Close"] >= r["Open"] else down
        top, bot = min(y(r["Open"]), y(r["Close"])), max(y(r["Open"]), y(r["Close"]))
        parts.append(f'<line x1="{cx:.1f}" y1="{y(r["High"]):.1f}" x2="{cx:.1f}" y2="{y(r["Low"]):.1f}" stroke="{col}" stroke-width="1"/>')
        parts.append(f'<rect x="{cx - bw / 2:.1f}" y="{top:.1f}" width="{bw:.1f}" height="{max(bot - top, 1):.1f}" fill="{col}"/>')
    return f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="Grafik lilin {n} hari terakhir">{"".join(parts)}</svg>'


def section(title: str, tag: str = "") -> None:
    mini = (f'<svg width="18" height="22" viewBox="0 0 18 22" aria-hidden="true">'
            f'<line x1="4" y1="2" x2="4" y2="20" stroke="{UP}"/><rect x="1.5" y="6" width="5" height="9" fill="{UP}"/>'
            f'<line x1="13" y1="4" x2="13" y2="21" stroke="{DOWN}"/><rect x="10.5" y="9" width="5" height="8" fill="{DOWN}"/></svg>')
    st.markdown(f'<div class="sec">{mini}<h3>{html.escape(title)}</h3><span class="tag">{html.escape(tag)}</span></div>',
                unsafe_allow_html=True)


def themed(chart, height: int = 300):
    return (chart.properties(height=height)
            .configure(font=CHART_FONT, background=PANEL, padding={"left": 8, "right": 12, "top": 10, "bottom": 6})
            .configure_axis(labelColor=MUTED, titleColor=INK, gridColor=GRID, domainColor="#4A5E7A",
                            tickColor="#4A5E7A", labelFontSize=11, titleFontSize=12, titleFontWeight=500)
            .configure_legend(orient="top", labelFontSize=12, labelLimit=0, labelColor=INK, symbolStrokeWidth=3, title=None)
            .configure_view(strokeWidth=0))


def show(chart, height: int = 300):
    st.altair_chart(themed(chart, height), theme=None, width="stretch")


def dark_table(df: pd.DataFrame):
    """Terapkan tema navy ke seluruh sel dan header tabel Streamlit."""
    return (
        df.style
        .set_properties(**{
            "background-color": PANEL,
            "color": INK,
            "border-color": RULE,
        })
        .set_table_styles([
            {"selector": "table", "props": [
                ("background-color", f"{PANEL} !important"),
                ("color", f"{INK} !important"),
                ("border-color", f"{RULE} !important"),
            ]},
            {"selector": "thead", "props": [
                ("background-color", f"{PAPER2} !important"),
            ]},
            {"selector": "thead th", "props": [
                ("background-color", f"{PAPER2} !important"),
                ("color", f"{INK} !important"),
                ("border-color", f"{RULE} !important"),
                ("font-weight", "600"),
            ]},
            {"selector": "th.col_heading", "props": [
                ("background-color", f"{PAPER2} !important"),
                ("color", f"{INK} !important"),
                ("border-color", f"{RULE} !important"),
            ]},
            {"selector": "tbody td", "props": [
                ("background-color", f"{PANEL} !important"),
                ("color", f"{INK} !important"),
                ("border-color", f"{RULE} !important"),
            ]},
        ], overwrite=False)
        .hide(axis="index")
    )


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


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
st.sidebar.markdown(
    f'<div class="brand"><svg width="34" height="34" viewBox="0 0 34 34" aria-hidden="true">'
    f'<rect width="34" height="34" rx="4" fill="{DEEP}" stroke="{RULE}"/>'
    f'<line x1="10" y1="6" x2="10" y2="27" stroke="{UP_LT}"/><rect x="7" y="10" width="6" height="11" fill="{UP_LT}"/>'
    f'<line x1="23" y1="8" x2="23" y2="29" stroke="{DOWN_LT}"/><rect x="20" y="13" width="6" height="10" fill="{DOWN_LT}"/></svg>'
    f'<div><div class="name">IHSG Volatilitas</div><div class="desc">EGARCH · GJR-GARCH · VaR</div></div></div>',
    unsafe_allow_html=True)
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
st.sidebar.caption("Alat bantu analisis risiko untuk keperluan akademik, bukan saran investasi.")

# ----------------------------------------------------------------------------
# Data dan model
# ----------------------------------------------------------------------------
try:
    prices, source, loaded_at = get_data(use_online and not OFFLINE, CSV_PATH)
except Exception as err:
    log.error("Data gagal dimuat: %s", err)
    st.error("Data IHSG gagal dimuat. Pastikan koneksi ke Yahoo Finance tersedia atau berkas "
             "data_ihsg_2017_2025.csv ada di repositori.\n\nDetail: " + str(err))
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
sigma_now = float(fit.cond_vol.iloc[-1])
var = M.value_at_risk(fit, sigma1, confidence=float(confidence), portfolio_value=float(portfolio))
long_run = float(np.sqrt(np.var(fit.res.resid)))
ratio = sigma1 / long_run
regime = "TINGGI" if ratio >= 1.25 else ("RENDAH" if ratio <= 0.8 else "NORMAL")
pxd = ohlc(prices)
close_now, close_prev = float(prices["Close"].iloc[-1]), float(prices["Close"].iloc[-2])
chg, chg_pct = close_now - close_prev, (close_now / close_prev - 1) * 100
ret5 = float(returns.iloc[-5:].sum())
gamma = float(fit.params.get("gamma[1]", np.nan))

# ----------------------------------------------------------------------------
# Masthead dan pita ticker
# ----------------------------------------------------------------------------
cls = "up" if chg >= 0 else "down"
st.markdown(f"""
<div class="mast">
  <div>
    <div class="kicker">Projek Sains Data · Kelompok 1 · Sains Data ITERA</div>
    <h1 class="title">Volatilitas IHSG</h1>
    <div class="sub">Peramalan risiko harian Indeks Harga Saham Gabungan dengan model {html.escape(fit.label)},
      memperhitungkan efek asimetris guncangan negatif dan ekor gemuk.</div>
  </div>
  <div class="quote">
    <div class="sym">^JKSE · IDX COMPOSITE</div>
    <div class="px">{idn(close_now)}</div>
    <div class="chg {cls}">{arrow(chg)} {idn(abs(chg))} ({idn(abs(chg_pct))}%)</div>
    <div class="dt">Penutupan {last_date:%d-%m-%Y}</div>
    {candles_svg(pxd)}
  </div>
</div>""", unsafe_allow_html=True)


def tape_item(label: str, value: str, sign: float | None = None) -> str:
    c = "" if sign is None else (" class='up'" if sign >= 0 else " class='down'")
    return f"<span class='item'><b>{html.escape(label)}</b><span{c}>{value}</span></span>"


items = [
    tape_item("^JKSE", f"{idn(close_now)} {arrow(chg)} {idn(abs(chg_pct))}%", chg),
    tape_item("RETURN 5 HARI", f"{arrow(ret5)} {idn(abs(ret5))}%", ret5),
    tape_item("VOLATILITAS BESOK", f"{pct(sigma1)} {arrow(sigma1 - sigma_now)}", -(sigma1 - sigma_now)),
    tape_item(f"VaR {int(confidence * 100)}%", f"{rupiah(var['var_rupiah'])}"),
    tape_item("REZIM", regime, {"TINGGI": -1, "RENDAH": 1}.get(regime)),
    tape_item("PERSISTENSI", idn(fit.persistence, 4)),
    tape_item("WAKTU PARUH", f"{idn(fit.half_life, 1)} hari"),
]
if np.isfinite(gamma):
    items.append(tape_item("γ ASIMETRI", idn(gamma, 4)))
items.append(tape_item("MODEL", f"{fit.model_key} {fit.label}"))
track = "".join(items)
st.markdown(f'<div class="tape"><div class="tape-track">{track}{track}</div></div>', unsafe_allow_html=True)

st.markdown(
    f'<div class="status">Sumber data: <b>{html.escape(source)}</b> · data terakhir <b>{last_date:%d-%m-%Y}</b> · '
    f'dimuat {loaded_at} · jendela estimasi {fit.window_start:%d-%m-%Y} s.d. {fit.window_end:%d-%m-%Y} '
    f'(<b>{fit.nobs}</b> hari)</div>', unsafe_allow_html=True)
if not fit.converged:
    st.warning("Optimisasi tidak konvergen. Hasil perlu ditafsirkan hati-hati; coba ubah panjang jendela.")

METRIC_ARGS = set(inspect.signature(st.metric).parameters)


def metric(col, label, value, delta, delta_color="normal", spark=None, arrow_off=False):
    kw = {}
    if spark is not None and "chart_data" in METRIC_ARGS:
        kw.update(chart_data=[round(float(v), 4) for v in spark], chart_type="area")
    if arrow_off and "delta_arrow" in METRIC_ARGS:
        kw["delta_arrow"] = "off"
    col.metric(label, value, delta, delta_color=delta_color, **kw)


c1, c2, c3, c4 = st.columns(4)
metric(c1, "Ramalan volatilitas hari bursa berikutnya", pct(sigma1),
       f"{'+' if sigma1 >= sigma_now else '-'}{idn(abs(sigma1 - sigma_now))} poin dari hari ini", "inverse")
metric(c2, f"VaR {int(confidence * 100)}% satu hari", rupiah(var["var_rupiah"]),
       f"-{pct(var['var_pct'])} dari portofolio", "normal")
metric(c3, "Rezim volatilitas", regime,
       f"{'+' if ratio >= 1 else '-'}{idn(abs(ratio - 1) * 100, 0)}% dari rerata", "inverse")
metric(c4, "Waktu paruh guncangan", f"{idn(fit.half_life, 1)} hari", f"persistensi {idn(fit.persistence, 4)}",
       "off", arrow_off=True)

tab_fc, tab_px, tab_par, tab_nic, tab_res = st.tabs(
    ["Ramalan Risiko", "Grafik Harga", "Parameter Model", "Dampak Berita", "Hasil Penelitian"])

# ----------------------------------------------------------------------------
with tab_fc:
    section("Volatilitas bersyarat", "garis = ramalan model, batang = besar return harian")
    vol = pd.DataFrame({"Tanggal": fit.cond_vol.index, "sigma": fit.cond_vol.values,
                        "absr": (returns.reindex(fit.cond_vol.index) - fit.mu).abs().values})
    dmin, dmax = vol["Tanggal"].min().date(), vol["Tanggal"].max().date()
    rng = st.date_input("Rentang tanggal grafik", value=(max(dmin, dmax - timedelta(days=365)), dmax),
                        min_value=dmin, max_value=dmax, key="range_fc")
    if isinstance(rng, (list, tuple)) and len(rng) == 2:
        vol = vol[(vol["Tanggal"].dt.date >= rng[0]) & (vol["Tanggal"].dt.date <= rng[1])]
    x = alt.X("Tanggal:T", title=None)
    bars = alt.Chart(vol).mark_bar(color=BAR, opacity=.9).encode(
        x=x, y=alt.Y("absr:Q", title="Persen"),
        tooltip=[alt.Tooltip("Tanggal:T"), alt.Tooltip("absr:Q", title="|return| (%)", format=".3f")])
    line = alt.Chart(vol).mark_line(color=INK, strokeWidth=1.8).encode(
        x=x, y="sigma:Q", tooltip=[alt.Tooltip("Tanggal:T"), alt.Tooltip("sigma:Q", title="volatilitas (%)", format=".3f")])
    nxt = pd.DataFrame({"Tanggal": [last_date + pd.offsets.BDay(1)], "sigma": [sigma1],
                        "warna": [DOWN if sigma1 > sigma_now else UP]})
    point = alt.Chart(nxt).mark_point(size=110, filled=True, shape="diamond").encode(
        x=x, y="sigma:Q", color=alt.Color("warna:N", scale=None),
        tooltip=[alt.Tooltip("Tanggal:T", title="ramalan untuk"), alt.Tooltip("sigma:Q", title="volatilitas (%)", format=".3f")])
    ev = pd.DataFrame(EVENTS, columns=["Tanggal", "Peristiwa", "Label"])
    ev["Tanggal"] = pd.to_datetime(ev["Tanggal"])
    ev = ev[(ev["Tanggal"] >= vol["Tanggal"].min()) & (ev["Tanggal"] <= vol["Tanggal"].max())]
    layers = [bars, line, point]
    if len(ev):
        layers.append(alt.Chart(ev).mark_rule(color=DOWN, strokeDash=[4, 3], strokeWidth=1.2).encode(x=x, tooltip=["Peristiwa:N"]))
        layers.append(alt.Chart(ev).mark_text(align="right", dx=-4, dy=8, fontSize=11, color=DOWN, font=CHART_FONT,
                                              fontWeight=600).encode(x=x, y=alt.value(4), text="Label:N"))
    show(alt.layer(*layers), 320)
    st.markdown(
        f'<div class="legend-inline"><span><i style="background:{INK}"></i>volatilitas bersyarat</span>'
        f'<span><i style="background:{BAR};height:8px"></i>|return| harian</span>'
        f'<span><i style="background:{DOWN};height:1px;border-top:1px dashed {DOWN}"></i>peristiwa pasar</span>'
        f'<span>◆ ramalan hari bursa berikutnya (merah = naik, hijau = turun)</span></div>', unsafe_allow_html=True)

    section("Ramalan ke depan", f"{fit.model_key} {fit.label}")
    fc_show = fc.assign(**{"Hari ke-": fc["h"], "Varians (%²)": fc["varians"].round(4),
                           "Volatilitas (%)": fc["sigma"].round(4)})[["Hari ke-", "Varians (%²)", "Volatilitas (%)"]]
    st.table(dark_table(fc_show))

    export = pd.DataFrame({"tanggal": fit.cond_vol.index.date,
                           "return_pct": returns.reindex(fit.cond_vol.index).values,
                           "volatilitas_bersyarat_pct": fit.cond_vol.values})
    buf = io.StringIO()
    export.to_csv(buf, index=False)
    d1, d2 = st.columns(2)
    d1.download_button("Unduh volatilitas historis (CSV)", buf.getvalue(),
                       file_name=f"volatilitas_{fit.model_key}_{last_date:%Y%m%d}.csv", mime="text/csv", key="dl_hist")
    d2.download_button("Unduh ramalan (CSV)", fc.to_csv(index=False),
                       file_name=f"ramalan_{fit.model_key}_{last_date:%Y%m%d}.csv", mime="text/csv", key="dl_fc")

# ----------------------------------------------------------------------------
with tab_px:
    section("Grafik lilin", "hijau = ditutup naik, merah = ditutup turun")
    n_c = st.slider("Jumlah hari bursa", 30, 250, 90, step=10, key="n_candles")
    cd = pxd.tail(n_c).reset_index().rename(columns={"Date": "Tanggal"})
    base = alt.Chart(cd).encode(
        x=alt.X("Tanggal:T", title=None),
        color=alt.condition("datum.Open <= datum.Close", alt.value(UP), alt.value(DOWN)),
        tooltip=[alt.Tooltip("Tanggal:T"), alt.Tooltip("Open:Q", format=",.2f"), alt.Tooltip("High:Q", format=",.2f"),
                 alt.Tooltip("Low:Q", format=",.2f"), alt.Tooltip("Close:Q", format=",.2f")])
    wick = base.mark_rule(strokeWidth=1).encode(y=alt.Y("Low:Q", title="Poin indeks", scale=alt.Scale(zero=False)), y2="High:Q")
    body = base.mark_bar(size=max(2, int(520 / n_c))).encode(y="Open:Q", y2="Close:Q")
    show(wick + body, 330)

    section("Harga penutupan 2017 sampai sekarang", "arsiran = subperiode penelitian")
    pr = prices.reset_index().rename(columns={"Date": "Tanggal"})
    sub = pd.DataFrame([(pd.Timestamp(a), min(pd.Timestamp(b), pr["Tanggal"].max()), n, c) for a, b, n, c in SUBPERIODS],
                       columns=["mulai", "akhir", "Subperiode", "warna"])
    shade = alt.Chart(sub).mark_rect(opacity=.85).encode(
        x="mulai:T", x2="akhir:T",
        color=alt.Color("Subperiode:N", scale=alt.Scale(domain=sub["Subperiode"].tolist(), range=sub["warna"].tolist()),
                        sort=sub["Subperiode"].tolist()))
    pline = alt.Chart(pr).mark_line(color=INK, strokeWidth=1.2).encode(
        x=alt.X("Tanggal:T", title=None), y=alt.Y("Close:Q", title="Poin indeks", scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("Tanggal:T"), alt.Tooltip("Close:Q", title="Penutupan", format=",.2f")])
    show(shade + pline, 300)

    section("Return harian", "batang hijau = naik, batang merah = turun")
    rr = returns.rename("r").reset_index().rename(columns={"Date": "Tanggal"})
    show(alt.Chart(rr).mark_rule(strokeWidth=1).encode(
        x=alt.X("Tanggal:T", title=None), y=alt.Y("r:Q", title="Persen"), y2=alt.datum(0),
        color=alt.condition("datum.r >= 0", alt.value(UP), alt.value(DOWN)),
        tooltip=[alt.Tooltip("Tanggal:T"), alt.Tooltip("r:Q", title="return (%)", format=".3f")]), 230)

    section("Cari tanggal")
    day = st.date_input("Tanggal", value=pr["Tanggal"].iloc[-1].date(), min_value=pr["Tanggal"].iloc[0].date(),
                        max_value=pr["Tanggal"].iloc[-1].date(), key="search_day")
    hit = pr[pr["Tanggal"].dt.date == day].merge(rr, on="Tanggal", how="left")
    if hit.empty:
        st.write("Tidak ada perdagangan pada tanggal tersebut (akhir pekan atau libur bursa).")
    else:
        st.table(dark_table(hit.rename(columns={"r": "Return (%)"})))

# ----------------------------------------------------------------------------
with tab_par:
    section("Estimasi parameter", f"{fit.model_key} {fit.label}, jendela {fit.nobs} hari")
    par = pd.DataFrame({"Parameter": fit.params.index,
                        "Estimasi": [idn(v, 4) for v in fit.params.values],
                        "p-value": ["< 0,0001" if p < 1e-4 else idn(p, 4) for p in fit.pvalues.values],
                        "Signifikan 5%": ["▲ ya" if p < 0.05 else "▼ tidak" for p in fit.pvalues.values]})
    st.table(dark_table(par).map(
        lambda v: f"color:{UP_LT}; font-weight:600" if v.startswith("▲")
        else f"color:{DOWN_LT}; font-weight:600",
        subset=["Signifikan 5%"]))
    if np.isfinite(gamma):
        lev = gamma < 0 if fit.vol_name == "EGARCH" else gamma > 0
        st.caption(f"γ = {idn(gamma, 4)}. Pada {'EGARCH tanda negatif' if fit.vol_name == 'EGARCH' else 'GJR-GARCH tanda positif'} "
                   f"menandakan efek leverage: guncangan negatif menaikkan volatilitas lebih besar. "
                   f"{'Tanda sesuai dugaan.' if lev else 'Tanda tidak sesuai dugaan pada jendela ini.'}")
    info = M.model_info(fit)
    st.markdown(
        f'<div class="status">Log-likelihood <b class="mono">{idn(fit.loglik)}</b> · AIC <b class="mono">{idn(fit.aic)}</b> · '
        f'BIC <b class="mono">{idn(fit.bic)}</b> · konvergen <b>{"ya" if fit.converged else "tidak"}</b> · '
        f'waktu estimasi {idn(fit.seconds)} detik</div>', unsafe_allow_html=True)
    st.download_button("Unduh ringkasan model (JSON)", pd.Series(info).to_json(force_ascii=False, indent=2),
                       file_name=f"model_{fit.model_key}.json", mime="application/json", key="dl_json")

# ----------------------------------------------------------------------------
with tab_nic:
    section("Kurva dampak berita", "respons varians hari ini terhadap guncangan kemarin")
    nic = M.news_impact_curve(fit)
    nic["Sisi"] = np.where(nic["guncangan"] < 0, "Guncangan negatif (berita buruk)", "Guncangan positif (berita baik)")
    bench_key = "M2" if fit.dist == "t" else "M1"
    layers = [alt.Chart(nic).mark_line(strokeWidth=3).encode(
        x=alt.X("guncangan:Q", title="Guncangan hari sebelumnya (%)"),
        y=alt.Y("varians:Q", title="Varians bersyarat (%²)"),
        color=alt.Color("Sisi:N", scale=alt.Scale(domain=["Guncangan negatif (berita buruk)", "Guncangan positif (berita baik)"],
                                                  range=[DOWN, UP])),
        tooltip=[alt.Tooltip("guncangan:Q", format=".2f"), alt.Tooltip("varians:Q", format=".3f")])]
    if bench_key != fit.model_key:
        bench = get_fit(bench_key, int(window), str(last_date.date()), returns)
        bn = M.news_impact_curve(bench)
        layers.append(alt.Chart(bn).mark_line(color="#93A1B5", strokeDash=[6, 4], strokeWidth=1.8).encode(
            x="guncangan:Q", y="varians:Q"))
        st.caption(f"Garis putus-putus: {bench_key} {bench.label} sebagai pembanding simetris.")
    show(alt.layer(*layers), 340)
    st.markdown("Sisi kiri yang lebih curam berarti berita buruk menaikkan volatilitas lebih besar daripada berita "
                "baik dengan besaran sama. Inilah efek *leverage* yang diuji pada laporan.")

# ----------------------------------------------------------------------------
with tab_res:
    section("Temuan penelitian", "data 2017–2025, in-sample 2017–2024, out-of-sample 2025")
    st.markdown(f"""
<div class="cards">
 <div class="card"><div class="rm">RM1 · EFEK ASIMETRIS</div><h4>Berita buruk lebih berpengaruh</h4>
  <p>Koefisien γ signifikan pada keempat model asimetris: EGARCH −0,0744 dan −0,0884, GJR-GARCH 0,0817 dan 0,1014.
  Return IHSG juga berekor gemuk (kurtosis 13,61).</p></div>
 <div class="card"><div class="rm">RM2 · IN-SAMPLE</div><h4>GJR-GARCH Student-t paling cocok</h4>
  <p>AIC 4.579,30 dan BIC 4.607,13, disusul tipis EGARCH Student-t. Distribusi Student-t selalu lebih baik daripada Normal.</p></div>
 <div class="card"><div class="rm">RM3 · OUT-OF-SAMPLE 2025</div><h4>EGARCH Student-t meramal terbaik</h4>
  <p>QLIKE 1,1342 dan RMSE 4,8406 terkecil, tetapi tidak satu pun dari 18 uji Diebold-Mariano signifikan pada taraf 5%.</p></div>
 <div class="card"><div class="rm">RM4 · STABILITAS</div><h4>Efek leverage stabil antarsubperiode</h4>
  <p>γ negatif pada pra-COVID, COVID, dan pasca-COVID (uji Z p 0,37–0,85). Uji LR p 0,0694, stabil secara marginal.</p></div>
</div>""", unsafe_allow_html=True)

    def highlight(df: pd.DataFrame):
        df = df.rename(columns=lambda c: c.replace("_", " "))
        fmt = {c: (lambda v, nd=nd: idn(v, nd)) for c, nd in
               [("RMSE", 4), ("MAE", 4), ("QLIKE", 4), ("LogLikelihood", 2), ("AIC", 2), ("BIC", 2)] if c in df}
        return (dark_table(df)
                .apply(lambda row: [
                    "background-color:#1F4A35; color:#C9F7DA; font-weight:600"
                    if row["Model"] == M.FINAL_MODEL else ""
                    for _ in row
                ], axis=1)
                .format(fmt))

    section("Akurasi peramalan out-of-sample 2025", "baris hijau = model final")
    st.table(highlight(M.read_results_csv(M.find_file("akurasi_2025.csv", "results"))))
    section("Pemilihan model in-sample 2017–2024")
    st.table(highlight(M.read_results_csv(M.find_file("aic_bic_insample.csv", "results"))))

st.markdown(
    f'<div class="foot"><span>Sumber data: Yahoo Finance (^JKSE) · Model final: EGARCH(1,1) Student-t</span>'
    f'<span>Projek Sains Data Kelompok 1 · Program Studi Sains Data ITERA · 2026</span>'
    f'<span>Bukan saran investasi</span></div>', unsafe_allow_html=True)
