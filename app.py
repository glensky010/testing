"""
IHSG Next-Day Direction Predictor

Jalankan:
    pip install -r requirements.txt
    python -m streamlit run app.py

Letakkan best_model.joblib di folder yang sama dengan file ini.

PENTING: fungsi rsi(), build_features(), dan kelas Winsorizer di bawah ini harus
IDENTIK dengan yang dipakai di notebook training. Jangan diubah sendiri-sendiri.
Versi scikit-learn harus sama dengan saat model disimpan (1.6.1).
"""

import os
import warnings
from hashlib import sha256
from html import escape
warnings.filterwarnings("ignore", category=UserWarning)

from datetime import datetime, timedelta
from typing import Optional
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin

TRAIN_SKLEARN_VERSION = "1.6.1"


# --------------------------------------------------------------------------
# Kelas kustom yang dirujuk model (harus sama persis dengan notebook training)
# --------------------------------------------------------------------------
class Winsorizer(BaseEstimator, TransformerMixin):
    def __init__(self, lower=0.01, upper=0.99):
        self.lower, self.upper = lower, upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_, self.hi_ = np.quantile(X, self.lower, axis=0), np.quantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)


# Model di-pickle sebagai __main__.Winsorizer; daftarkan agar joblib menemukannya.
import __main__ as _main
_main.Winsorizer = Winsorizer

# Fallback kompatibilitas bila versi scikit-learn tidak sama (tidak berpengaruh di 1.6.1).
try:
    import sklearn.compose._column_transformer as _ct
    if not hasattr(_ct, "_RemainderColsList"):
        _ct._RemainderColsList = type("_RemainderColsList", (list,), {})
except Exception:
    pass


# --------------------------------------------------------------------------
# Feature engineering: SALINAN PERSIS dari notebook
# --------------------------------------------------------------------------
def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def build_features(df, lag_fx=True):
    X = pd.DataFrame(index=df.index)
    c, h, l, v = df["ihsg_Close"], df["ihsg_High"], df["ihsg_Low"], df["ihsg_Volume"]
    r1 = c.pct_change()

    # --- Teknikal IHSG ---
    for k in (1, 5, 10):
        X[f"ret_{k}d"] = c.pct_change(k)
    for k in (5, 10, 20):
        X[f"close_sma{k}"] = c / c.rolling(k).mean()
        X[f"close_ema{k}"] = c / c.ewm(span=k, adjust=False).mean()
    X["rsi14"] = rsi(c, 14)
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    sig = macd.ewm(span=9, adjust=False).mean()
    X["macd"], X["macd_signal"] = macd / c, sig / c
    ma20, sd20 = c.rolling(20).mean(), c.rolling(20).std()
    X["bb_pctb"] = (c - (ma20 - 2 * sd20)) / (4 * sd20)
    ll, hh = l.rolling(14).min(), h.rolling(14).max()
    X["stoch_k"] = 100 * (c - ll) / (hh - ll)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    X["atr14_pct"] = tr.rolling(14).mean() / c
    X["vol10"] = r1.rolling(10).std()
    X["volume_chg"] = v.ffill().pct_change().replace([np.inf, -np.inf], np.nan)

    # --- Kurs USD/IDR ---
    fc = df["fx_Close"]
    FX = pd.DataFrame(index=df.index)
    FX["fx_ret_1d"] = fc.pct_change()
    FX["fx_ret_5d"] = fc.pct_change(5)
    FX["fx_close_sma10"] = fc / fc.rolling(10).mean()
    FX["fx_vol10"] = fc.pct_change().rolling(10).std()
    if lag_fx:
        FX = FX.shift(1)
    X = X.join(FX)

    # --- Kategorikal turunan ---
    X["day_of_week"] = df.index.dayofweek.astype(str)
    X["month"] = df.index.month.astype(str)
    X["rsi_zone"] = pd.cut(X["rsi14"], [-np.inf, 30, 70, np.inf],
                           labels=["oversold", "netral", "overbought"]).astype(str)
    X["macd_cross"] = np.where(macd > sig, "bullish", "bearish")
    return X


FEATURE_COLUMNS = [
    "ret_1d", "ret_5d", "ret_10d",
    "close_sma5", "close_ema5", "close_sma10", "close_ema10",
    "close_sma20", "close_ema20", "rsi14", "macd", "macd_signal",
    "bb_pctb", "stoch_k", "atr14_pct", "vol10", "volume_chg",
    "fx_ret_1d", "fx_ret_5d", "fx_close_sma10", "fx_vol10",
    "day_of_week", "month", "rsi_zone", "macd_cross",
]
NUMERIC_FEATURES = FEATURE_COLUMNS[:21]
CATEGORICAL_FEATURES = FEATURE_COLUMNS[21:]

# Nilai awal form manual (netral): rasio harga/MA = 1.0, bukan 0.
DEFAULTS = {
    "ret_1d": 0.0, "ret_5d": 0.0, "ret_10d": 0.0,
    "close_sma5": 1.0, "close_ema5": 1.0,
    "close_sma10": 1.0, "close_ema10": 1.0,
    "close_sma20": 1.0, "close_ema20": 1.0,
    "rsi14": 50.0, "macd": 0.0, "macd_signal": 0.0,
    "bb_pctb": 0.5, "stoch_k": 50.0, "atr14_pct": 0.01,
    "vol10": 0.01, "volume_chg": 0.0,
    "fx_ret_1d": 0.0, "fx_ret_5d": 0.0,
    "fx_close_sma10": 1.0, "fx_vol10": 0.003,
}

HARI_ID = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]

st.set_page_config(
    page_title="IHSG Direction Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="auto",
)

DARK = dict(
    paper="#090909", card="#151515", card2="#1C1C1C", ink="#F4F4F4", muted="#A0A0A0", line="#282828",
    up="#4ADE80", upbg="#112018", upline="#275137", down="#FB7185", downbg="#29161A",
    downline="#562D37", accent="#22C55E", accent_hover="#4ADE80", accent_soft="#15251B",
    side="#0B0B0B",
)


def build_css() -> str:
    vars_css = ";".join(f"--{k}:{val}" for k, val in DARK.items())
    template = """<style>
:root { __VARS__; color-scheme: dark; }

html, body, [class*="css"], .stApp, button, input, textarea {
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
}
html, body { background: #000; }
.mono {
  font-family: ui-monospace, "Cascadia Mono", "Segoe UI Mono", monospace;
  font-variant-numeric: tabular-nums;
}

.stApp, [data-testid="stAppViewContainer"] { background: var(--paper); }
.stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp [data-testid="stWidgetLabel"] p, .stApp [data-testid="stMarkdownContainer"] { color: var(--ink); }
.stApp .stCaption, .stApp [data-testid="stCaptionContainer"] { color: var(--muted); }
.block-container { max-width: 1560px; padding: 2.35rem 2rem 3rem; }
.stApp {
  border: 1px solid var(--line);
  border-top-color: #27643D;
  border-left-color: #21422D;
}
@media (min-width: 901px) {
  .stApp {
    inset: 14px !important; width: auto !important; height: auto !important;
    border-radius: 25px; box-shadow: -2px -2px 24px rgba(34, 197, 94, .08);
  }
  [data-testid="stSidebar"][data-collapsed="false"] { width: 255px !important; }
  [data-testid="stSidebarHeader"] {
    position: absolute; top: .85rem; right: .85rem; z-index: 1; width: auto;
  }
  [data-testid="stSidebarHeader"] [data-testid="stLogoSpacer"] { display: none; }
}

/* Header & sidebar toggle */
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stAppDeployButton"], [data-testid="stMainMenu"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], #MainMenu, footer { display: none !important; }
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] button,
[data-testid="collapsedControl"] button, [data-testid="stSidebarCollapseButton"] button {
  background: var(--card) !important; color: var(--ink) !important; border: 1px solid var(--line) !important;
  border-radius: 9px !important; min-width: 36px; min-height: 36px; opacity: 1 !important;
  visibility: visible !important;
}
[data-testid="stExpandSidebarButton"] *, [data-testid="stSidebarCollapsedControl"] button *,
[data-testid="collapsedControl"] button *, [data-testid="stSidebarCollapseButton"] button * {
  color: #fff !important; fill: #fff !important; stroke: #fff !important; opacity: 1 !important;
}

/* Sidebar */
[data-testid="stSidebar"] { background: var(--side); border-right: 1px solid var(--line); }
[data-testid="stSidebar"] .block-container, [data-testid="stSidebarUserContent"] { padding-top: 1.2rem; }
.brand { display: flex; gap: .72rem; align-items: center; padding: .12rem 1.8rem .85rem 0; }
.brand .logo {
  width: 36px; height: 36px; border-radius: 9px; background: var(--card);
  border: 1px solid var(--line); color: var(--ink); display: grid; place-items: center;
  font-size: .85rem; font-weight: 750; flex-shrink: 0;
}
.brand b { font-size: .9rem; font-weight: 700; color: var(--ink); display: block; line-height: 1.2; }
.brand small { color: var(--muted); font-size: .78rem; }

[data-testid="stSidebar"] [data-testid="stRadio"],
[data-testid="stSidebar"] .st-key-nav_side,
[data-testid="stSidebar"] [role="radiogroup"],
[data-testid="stSidebar"] [role="radiogroup"] > div { width: 100% !important; }
[data-testid="stSidebar"] [role="radiogroup"] { gap: .26rem; align-items: stretch; }
[data-testid="stSidebar"] [role="radiogroup"] label {
  padding: .57rem .66rem; border-radius: 8px; width: 100%;
  border: 1px solid transparent; cursor: pointer; transition: background-color .15s ease, border-color .15s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child { display: none; }
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: var(--card); border-color: var(--line); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background: var(--card2); border-color: var(--line); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:focus-visible) { outline: 2px solid var(--up); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked)::after {
  content: ""; width: 6px; height: 6px; border-radius: 50%; background: var(--up); margin-left: auto;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p { color: #fff !important; }
[data-testid="stSidebar"] [role="radiogroup"] label p { font-weight: 550; font-size: .87rem; }
.sidebar-section { font-size: .8rem; font-weight: 650; margin: .25rem 0 0; }
.market-state-dot { width: .44rem; height: .44rem; border-radius: 50%; background: var(--up); display: inline-block; }

.side-status {
  background: var(--card); border: 1px solid var(--line); border-radius: 12px;
  padding: .75rem .85rem; margin-bottom: .85rem; font-size: .8rem;
}
.side-status .row { display: flex; justify-content: space-between; align-items: center; margin-bottom: .35rem; }
.side-status .row:last-child { margin-bottom: 0; }
.side-status .lbl { color: var(--muted); }
.side-status .val { font-weight: 700; color: var(--ink); }

/* Page header */
.hero {
  display: flex; gap: .9rem; align-items: center;
  border-bottom: 1px solid var(--line); padding: 0 0 1.25rem; margin-bottom: .65rem;
}
.hero-icon {
  display: grid; place-items: center; flex: 0 0 44px; height: 44px;
  border: 1px solid var(--line); border-radius: 12px; background: var(--card);
}
.hero h1 {
  font-size: 1.57rem; font-weight: 690; letter-spacing: -.035em;
  margin: 0 0 .24rem; padding: 0; color: var(--ink) !important;
}
.hero p { margin: 0; color: var(--muted) !important; line-height: 1.5; font-size: .82rem; }
[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .hero) {
  align-items: center; padding-bottom: 1.2rem; border-bottom: 1px solid var(--line); margin-bottom: .55rem;
}
[data-testid="stHorizontalBlock"] .hero { padding-bottom: 0; border-bottom: 0; margin-bottom: 0; }
[data-testid="stHorizontalBlock"]:has(.hero) .stButton { display: flex; justify-content: flex-end; }

/* Market context and overview */
.market-strip {
  border: 1px solid var(--line); border-radius: 16px; overflow: hidden; margin: .45rem 0 1.25rem;
  background: var(--card);
}
.market-strip h2 { margin: 0; padding: .75rem 1rem; color: var(--muted); font-size: .83rem; }
.market-rows { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); }
.market-quote {
  display: flex; align-items: center; gap: .7rem; justify-content: space-between;
  padding: .78rem 1rem; border-top: 1px solid var(--line); background: #101010;
}
.market-quote + .market-quote { border-left: 1px solid var(--line); }
.market-quote strong, .market-quote small { display: block; }
.market-quote strong { font-size: .88rem; }
.market-quote small { color: var(--muted); font-size: .75rem; margin-top: .15rem; }
.market-quote .mono { font-size: .82rem; text-align: right; }
.overview-heading { margin: .2rem 0 .75rem; padding: 0; font-size: 1.6rem; letter-spacing: -.035em; }
.kpi-grid {
  display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: .9rem; margin: 0 0 .8rem;
}
.kpi-card {
  isolation: isolate; position: relative; overflow: hidden; min-height: 133px;
  background: linear-gradient(170deg, #171717, #111); border: 1px solid var(--line); border-radius: 16px;
  padding: .95rem 1.1rem; transition: border-color .15s ease;
}
.kpi-card:hover { border-color: #3F3F3F; }
.kpi-spark {
  position: absolute; z-index: -1; inset: 14% 0 auto auto; width: 57%; height: 76%;
  mask-image: linear-gradient(90deg, transparent, #000 50%);
}
.kpi-grid .kpi-title {
  font-weight: 680; font-size: .94rem; color: var(--ink) !important; margin: 0;
}
.kpi-grid .kpi-description { font-size: .76rem; color: var(--muted) !important; margin: .14rem 0 .8rem; }
.kpi-grid .kpi-val {
  font-size: 1.54rem; font-weight: 730; letter-spacing: -.035em; font-variant-numeric: tabular-nums;
  color: var(--ink) !important; margin: 0 0 .27rem; line-height: 1.2;
}
.kpi-grid .kpi-sub { font-size: .8rem; color: var(--muted) !important; margin: 0; display: flex; align-items: center; gap: .4rem; flex-wrap: wrap; }
.pill {
  display: inline-flex; align-items: center; padding: .15rem .5rem; border-radius: 999px;
  font-size: .75rem; font-weight: 700; border: 1px solid transparent;
}
.pill.up { background: var(--upbg); color: var(--up) !important; border-color: var(--upline); }
.pill.down { background: var(--downbg); color: var(--down) !important; border-color: var(--downline); }
.pill.neu { background: var(--card2); color: var(--muted) !important; border-color: var(--line); }

/* Section Card */
.sec-card {
  background: var(--card); border: 1px solid var(--line); border-radius: 16px;
  padding: 1.15rem 1.25rem; margin-bottom: 1rem;
}
.sec-head {
  display: flex; justify-content: space-between; align-items: baseline;
  margin-bottom: .65rem; flex-wrap: wrap; gap: .5rem;
}
.sec-head h4 { margin: 0; font-size: 1rem; font-weight: 700; color: var(--ink) !important; }
.sec-head span { font-size: .8rem; color: var(--muted) !important; }

/* Feature Category Grid inside Expander */
.feat-grid {
  display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: .85rem; margin-top: .4rem;
}
.feat-box {
  background: var(--card2); border: 1px solid var(--line); border-radius: 12px;
  padding: .85rem 1rem;
}
.feat-box h5 {
  margin: 0 0 .55rem 0; font-size: .84rem; font-weight: 700; color: var(--up) !important;
  text-transform: uppercase; letter-spacing: .03em;
}
.feat-row {
  display: flex; justify-content: space-between; align-items: center;
  padding: .28rem 0; border-bottom: 1px dashed var(--line); font-size: .84rem;
}
.feat-row:last-child { border-bottom: none; }
.feat-name { color: var(--muted); font-weight: 500; }
.feat-val { color: var(--ink); font-weight: 700; }

/* Native Streamlit Widgets */
div[data-testid="stMetric"] {
  background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: .9rem 1.1rem;
}
div[data-testid="stMetricLabel"] p { color: var(--muted) !important; font-weight: 600; font-size: .84rem; }
div[data-testid="stMetricValue"] { font-weight: 800; letter-spacing: -.01em; }
div[data-testid="stForm"], div[data-testid="stExpander"], [data-testid="stFileUploaderDropzone"] {
  background: var(--card); border: 1px solid var(--line); border-radius: 16px;
}
div[data-testid="stExpander"] details, div[data-testid="stExpander"] summary { background: transparent; }
[data-testid="stDateInputField"] { background: var(--card2) !important; border-color: var(--line) !important; }
[data-testid="stDateInputField"] [role="spinbutton"],
[data-testid="stDateInputField"] button { color: var(--ink) !important; }
[data-testid="stDateInputField"] [role="spinbutton"]:focus { background: var(--accent_soft); }
div[data-baseweb="input"], div[data-baseweb="base-input"], div[data-baseweb="select"] > div, div[data-baseweb="input"] input {
  background: var(--paper) !important; color: var(--ink) !important; border-color: var(--line) !important;
}
div[data-baseweb="select"] span, div[data-baseweb="select"] svg { color: var(--ink) !important; fill: var(--ink) !important; }
div[data-baseweb="popover"] ul, div[data-baseweb="popover"] [role="listbox"], div[data-baseweb="calendar"] {
  background: var(--card) !important; color: var(--ink) !important;
}
div[data-baseweb="popover"] li { color: var(--ink) !important; }
button[data-testid="stNumberInputStepDown"], button[data-testid="stNumberInputStepUp"] {
  background: var(--paper); color: var(--ink);
}

/* Buttons */
.stButton > button, .stDownloadButton > button, div[data-testid="stFormSubmitButton"] > button {
  border-radius: 8px; font-weight: 650; padding: .48rem .82rem; min-height: 38px;
  border: 1px solid var(--line); background: var(--card2); color: var(--ink);
  transition: background-color .15s ease, border-color .15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover { background: #252525; border-color: #494949; }
.stButton > button:is([kind="primary"], [data-testid="stBaseButton-primary"]),
[data-testid="stFormSubmitButton"] > button:is([kind="primary"], [data-testid="stBaseButton-primaryFormSubmit"]) {
  background: var(--accent); border-color: var(--accent); color: #070F09;
}
.stButton > button:is([kind="primary"], [data-testid="stBaseButton-primary"]) p,
[data-testid="stFormSubmitButton"] > button:is([kind="primary"], [data-testid="stBaseButton-primaryFormSubmit"]) p {
  color: #070F09 !important;
}
.stButton > button:is([kind="primary"], [data-testid="stBaseButton-primary"]):hover { background: var(--accent_hover); }
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible,
[data-testid="stFormSubmitButton"] > button:focus-visible { outline: 2px solid var(--up); outline-offset: 3px; }

/* Top menu for mobile/tablet */
.st-key-nav_top { display: none; }
.st-key-nav_top [data-testid="stRadio"] { width: 100%; }
.st-key-nav_top [role="radiogroup"] {
  display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .5rem;
}
.st-key-nav_top [role="radiogroup"] label {
  width: 100%; justify-content: center; padding: .55rem .6rem; border-radius: 9px;
  border: 1.5px solid var(--line); background: var(--card); cursor: pointer;
}
.st-key-nav_top [role="radiogroup"] label > div:first-child { display: none; }
.st-key-nav_top [role="radiogroup"] label:has(input:checked) { background: var(--accent_soft); border-color: var(--upline); }
.st-key-nav_top [role="radiogroup"] label:has(input:checked) p { color: #fff !important; }
.st-key-nav_top [role="radiogroup"] label p { font-weight: 700; font-size: .88rem; text-align: center; }

/* Chart controls */
:is(.st-key-ihsg_chart_range, .st-key-ihsg_chart_mode) [role="radiogroup"] { flex-wrap: wrap; gap: .4rem; }
:is(.st-key-ihsg_chart_range, .st-key-ihsg_chart_mode) [role="radiogroup"] label {
  min-height: 2.25rem; padding: .35rem .65rem; border-radius: 8px;
  border: 1px solid var(--line); background: var(--card); cursor: pointer;
}
:is(.st-key-ihsg_chart_range, .st-key-ihsg_chart_mode) [role="radiogroup"] label:hover { border-color: var(--accent); }
:is(.st-key-ihsg_chart_range, .st-key-ihsg_chart_mode) [role="radiogroup"] label:has(input:focus-visible) {
  outline: 2px solid var(--up); outline-offset: 2px;
}
:is(.st-key-ihsg_chart_range, .st-key-ihsg_chart_mode) [role="radiogroup"] label > div:first-child { display: none; }
:is(.st-key-ihsg_chart_range, .st-key-ihsg_chart_mode) [role="radiogroup"] label:has(input:checked) {
  background: var(--accent_soft); border-color: var(--upline);
}
:is(.st-key-ihsg_chart_range, .st-key-ihsg_chart_mode) [role="radiogroup"] label:has(input:checked) p { color: #fff !important; }
.st-key-ihsg_chart_range [role="radiogroup"] > div:has(label) {
  position: relative; display: flex; flex-direction: column; align-items: center;
  justify-content: center; gap: .1rem; min-width: 4.4rem; min-height: 3.15rem;
  padding: .3rem .5rem; border: 1px solid transparent; border-radius: 8px; text-align: center;
}
.st-key-ihsg_chart_range [role="radiogroup"] > div:has(label:hover) { border-color: var(--line); }
.st-key-ihsg_chart_range [role="radiogroup"] > div:has(input:checked) {
  background: var(--accent_soft); border-color: var(--upline);
}
.st-key-ihsg_chart_range [role="radiogroup"] > div:has(input:focus-visible) {
  outline: 2px solid var(--up); outline-offset: 2px;
}
.st-key-ihsg_chart_range [role="radiogroup"] label,
.st-key-ihsg_chart_range [role="radiogroup"] label:has(input:checked),
.st-key-ihsg_chart_range [role="radiogroup"] label:has(input:focus-visible) {
  min-height: 0; padding: 0; border: 0; background: transparent; outline: none;
}
.st-key-ihsg_chart_range [role="radiogroup"] label::after { content: ""; position: absolute; inset: 0; z-index: 1; }
:is(.st-key-ihsg_chart_range, .st-key-ihsg_chart_mode, .st-key-nav_side, .st-key-nav_top)
label > div:has(> [data-testid="stMarkdownContainer"]) > div:not([data-testid="stMarkdownContainer"]) {
  display: none;
}
.st-key-ihsg_chart_range [data-testid="stRadioCaption"] { margin: 0; padding: 0; }
.st-key-ihsg_chart_range [role="radiogroup"] p { margin: 0; white-space: nowrap; }
.st-key-ihsg_chart_range [data-testid="stCaptionContainer"] p {
  font-size: .76rem; line-height: 1.25; font-variant-numeric: tabular-nums;
}

/* Vega attaches the tooltip to the body and can leave it visible after a rerun. */
body:not(:has(.vega-embed:hover)) #vg-tooltip-element { display: none !important; }

/* Chart and prediction panels */
[data-testid="stHorizontalBlock"]:has(.market-panel-title) {
  gap: .9rem; align-items: start; flex-wrap: nowrap;
}
[data-testid="stHorizontalBlock"]:has(.market-panel-title) > [data-testid="stColumn"] {
  min-width: 0;
}
[data-testid="stVerticalBlock"][height]:has(> [data-testid="stElementContainer"] .market-panel-title),
[data-testid="stVerticalBlockBorderWrapper"]:has(.market-panel-title) {
  border-color: var(--line);
}
.market-panel-title h2 { margin: 0; padding: 0; font-size: 1.05rem; font-weight: 690; }
.market-panel-title p { margin: .3rem 0 0; font-size: .81rem; color: var(--muted) !important; }
.forecast-models { margin: .12rem 0; padding: 0; }
.forecast-models h3 { margin: 0 0 .3rem; padding: 0; color: var(--muted); font-size: .76rem; font-weight: 600; }
.forecast-model-row {
  display: flex; justify-content: space-between; gap: .5rem;
  border-top: 1px solid var(--line); padding: .48rem 0; font-size: .84rem;
}
.forecast-model-row span:last-child { color: var(--up); font-variant-numeric: tabular-nums; }
.prediction-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .9rem; margin: 0 0 1rem; }
.prediction-card { min-width: 0; padding: 1rem; border: 1px solid var(--line); border-radius: 16px; background: var(--card); }
.prediction-card-top { display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: .5rem; }
.prediction-card .prediction-name { margin: 0; padding: 0; font-size: .98rem; font-weight: 680; }
.prediction-card .prediction-direction { margin: .42rem 0 0; font-size: 1.15rem; font-weight: 750; }
.prediction-direction.up { color: var(--up) !important; }
.prediction-direction.down { color: var(--down) !important; }
.prediction-validation, .prediction-metric { font-size: .8rem; color: var(--muted) !important; }

/* Prediction probabilities */
.probbar {
  display: flex; height: 7px; border-radius: 999px; overflow: hidden;
  background: var(--line); margin: .65rem 0 .42rem; gap: 2px;
}
.probbar .u { background: var(--up); border-radius: 999px 0 0 999px; }
.probbar .d { background: var(--down); border-radius: 0 999px 999px 0; }
.problegend { display: flex; justify-content: space-between; font-weight: 650; font-size: .77rem; margin-bottom: .5rem; }
.problegend .u { color: var(--up); }
.problegend .d { color: var(--down); }

.disclaimer {
  color: var(--muted) !important; font-size: .84rem; line-height: 1.55;
  background: var(--card); border: 1px solid var(--line);
  border-radius: 12px;
  padding: .85rem 1rem; margin-top: .9rem;
}
.foot { color: var(--muted) !important; font-size: .82rem; text-align: center; margin-top: 1.8rem; }

@media (max-width: 960px) {
  .feat-grid { grid-template-columns: 1fr; }
}
@media (max-width: 1160px) {
  [data-testid="stHorizontalBlock"]:has(.market-panel-title) { flex-direction: column; }
  [data-testid="stHorizontalBlock"]:has(.market-panel-title) > [data-testid="stColumn"] { width: 100% !important; flex: auto !important; }
}
@media (max-width: 900px) {
  .block-container { padding: 3.4rem 1rem 2.5rem 1rem; }
  .st-key-nav_top { display: block; margin-bottom: 1rem; }
}
@media (max-width: 640px) {
  .block-container { padding: 3.4rem .85rem 2rem .85rem; }
  .market-rows, .kpi-grid, .prediction-grid { grid-template-columns: 1fr; }
  .prediction-card { padding: .8rem; }
  .market-quote + .market-quote { border-left: 0; }
  .hero h1 { font-size: 1.48rem; }
  [data-testid="stHorizontalBlock"]:has(.hero) .stButton > button { width: 100%; }
}
</style>"""
    return template.replace("__VARS__", vars_css)


# --------------------------------------------------------------------------
# Pengambilan data dan perhitungan fitur (memakai build_features dari notebook)
# --------------------------------------------------------------------------
def _extract_close_series(df: pd.DataFrame) -> pd.Series:
    close = df["Close"].iloc[:, 0] if isinstance(df.columns, pd.MultiIndex) else df["Close"]
    s = pd.to_numeric(close, errors="coerce").dropna()
    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    return s[~s.index.duplicated(keep="last")]


def _extract_ohlcv(df: pd.DataFrame, *, intraday: bool = False) -> pd.DataFrame:
    names = ["Open", "High", "Low", "Close", "Volume"]
    if isinstance(df.columns, pd.MultiIndex):
        out = pd.DataFrame({
            col: pd.to_numeric(df[col].iloc[:, 0], errors="coerce")
            for col in names if col in df.columns.get_level_values(0)
        })
    else:
        out = df[[c for c in names if c in df.columns]].apply(pd.to_numeric, errors="coerce")
    out = out.dropna(subset=["Close"])
    timestamps = pd.DatetimeIndex(out.index)
    if intraday:
        if timestamps.tz is not None:
            timestamps = timestamps.tz_convert("Asia/Jakarta").tz_localize(None)
    else:
        timestamps = timestamps.tz_localize(None).normalize()
    out.index = timestamps
    return out[~out.index.duplicated(keep="last")].sort_index()


CHART_RANGES = ("1 day", "5 days", "1 month", "3 months", "6 months", "Year to date", "1 year", "3 years")
CHART_MONTHS = {"1 month": 1, "3 months": 3, "6 months": 6, "1 year": 12, "3 years": 36}
CHART_INTRADAY_SESSIONS = {"1 day": 1, "5 days": 5}


def _chart_start_date(as_of_date, chart_range):
    if chart_range == "Year to date":
        return as_of_date.replace(month=1, day=1)
    return (pd.Timestamp(as_of_date) - pd.DateOffset(months=CHART_MONTHS[chart_range])).date()


@st.cache_data(ttl=300, show_spinner="Menghitung perubahan harga IHSG...")
def fetch_chart_history(as_of_date):
    start_date = _chart_start_date(as_of_date, "3 years") - timedelta(days=14)
    end_date = as_of_date + timedelta(days=1)
    raw = yf.download(
        "^JKSE", start=start_date.isoformat(), end=end_date.isoformat(),
        interval="1d", progress=False, auto_adjust=False,
    )
    return pd.DataFrame() if raw is None or raw.empty else _extract_ohlcv(raw)


@st.cache_data(ttl=300, show_spinner="Mengambil data chart IHSG...")
def fetch_chart_ohlcv(as_of_date, chart_range):
    end_date = as_of_date + timedelta(days=1)
    sessions = CHART_INTRADAY_SESSIONS.get(chart_range)
    if sessions:
        start_date = end_date - timedelta(days=6 if sessions == 1 else 14)
        interval = "1m" if sessions == 1 else "15m"
    else:
        start_date = _chart_start_date(as_of_date, chart_range)
        if chart_range != "3 years":
            history = fetch_chart_history(as_of_date)
            return history if history.empty else history.loc[pd.Timestamp(start_date):]
        interval = "1wk"
    raw = yf.download(
        "^JKSE", start=start_date.isoformat(), end=end_date.isoformat(),
        interval=interval, ignore_tz=not bool(sessions), progress=False, auto_adjust=False,
    )
    if raw is None or raw.empty:
        return pd.DataFrame()

    prices = _extract_ohlcv(raw, intraday=bool(sessions))
    if sessions and not prices.empty:
        trading_days = prices.index.normalize().unique()
        prices = prices.loc[prices.index >= trading_days[-sessions:][0]]
    return prices


@st.cache_data(ttl=300, show_spinner="Mengambil data pasar terbaru...")
def fetch_latest_features(as_of_date_str: str):
    """
    Ambil IHSG (^JKSE) dan USD/IDR (IDR=X) sampai as_of_date_str, hitung 25 fitur
    dengan fungsi yang sama seperti notebook, dan kembalikan fitur hari bursa terakhir.
    Return: (features, obs_date_str, ihsg_close, fx_close, catatan, tren)
    """
    end_dt = datetime.strptime(as_of_date_str, "%Y-%m-%d") + timedelta(days=1)
    start_dt = end_dt - timedelta(days=300)   # cukup panjang agar EMA/RSI stabil
    kw = dict(start=start_dt.strftime("%Y-%m-%d"), end=end_dt.strftime("%Y-%m-%d"),
              progress=False, auto_adjust=False)

    ihsg_raw = yf.download("^JKSE", **kw)
    fx_raw = yf.download("IDR=X", **kw)
    if ihsg_raw is None or ihsg_raw.empty:
        raise ValueError("Data IHSG (^JKSE) kosong dari Yahoo Finance. Coba refresh beberapa saat lagi.")
    if fx_raw is None or fx_raw.empty:
        raise ValueError("Data USD/IDR (IDR=X) kosong dari Yahoo Finance. Coba refresh beberapa saat lagi.")

    ihsg = _extract_ohlcv(ihsg_raw)
    fx_close = _extract_close_series(fx_raw)

    notes = []
    now_jkt = datetime.now(ZoneInfo("Asia/Jakarta"))
    if ihsg.index[-1].date() == now_jkt.date() and (now_jkt.hour * 60 + now_jkt.minute) < 16 * 60 + 15:
        ihsg = ihsg.iloc[:-1]   # bar hari ini belum final, jangan dipakai
        notes.append("Bar hari ini belum final (bursa belum tutup), jadi data hari bursa sebelumnya yang dipakai.")

    if len(ihsg) < 60:
        raise ValueError("Data historis IHSG tidak cukup untuk menghitung indikator.")
    if len(fx_close) < 20:
        raise ValueError("Data historis USD/IDR tidak cukup untuk menghitung indikator.")

    df = ihsg.add_prefix("ihsg_")
    df["fx_Close"] = fx_close.reindex(df.index).ffill()
    df["ihsg_Volume"] = df["ihsg_Volume"].replace(0, np.nan)   # sama dengan notebook: Volume 0 = missing

    X_all = build_features(df, lag_fx=True)
    last = X_all.iloc[-1].copy()

    if pd.isna(last["volume_chg"]):
        last["volume_chg"] = 0.0
        notes.append("Perubahan volume tidak tersedia dari Yahoo, diisi 0.")
    nan_cols = [c for c in NUMERIC_FEATURES if pd.isna(last[c])]
    if nan_cols:
        raise ValueError("Fitur tidak dapat dihitung (NaN): " + ", ".join(nan_cols))

    features = {c: (float(last[c]) if c in NUMERIC_FEATURES else str(last[c])) for c in FEATURE_COLUMNS}
    obs_date = pd.Timestamp(df.index[-1])
    trends = {
        "ihsg": df["ihsg_Close"].tail(24).tolist(),
        "fx": df["fx_Close"].tail(24).tolist(),
        "rsi": X_all["rsi14"].tail(24).tolist(),
        "macd": X_all["macd"].tail(24).tolist(),
    }
    return (
        features,
        obs_date.strftime("%Y-%m-%d"),
        float(df["ihsg_Close"].iloc[-1]),
        float(df["fx_Close"].iloc[-1]),
        " ".join(notes),
        trends,
    )


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_model.joblib")


@st.cache_resource(show_spinner="Memuat model...")
def load_model(revision):
    artifact = joblib.load(MODEL_PATH)
    if not isinstance(artifact, dict):
        return {"models": {"Random Forest": artifact}, "metrics": {}, "evaluation": {}}
    if artifact.get("schema_version") != 1 or not artifact.get("models"):
        raise ValueError("Format paket model IHSG tidak dikenal.")
    if set(artifact["feature_columns"]) != set(FEATURE_COLUMNS):
        raise ValueError("Daftar fitur paket model berbeda dari skema aplikasi.")
    return artifact


def prepare_input(df):
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Kolom berikut belum ada: " + ", ".join(missing))

    X = df[FEATURE_COLUMNS].copy()
    for col in NUMERIC_FEATURES:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    if X[NUMERIC_FEATURES].isna().any().any():
        bad = X[NUMERIC_FEATURES].columns[X[NUMERIC_FEATURES].isna().any()].tolist()
        raise ValueError("Ada nilai kosong/non-numerik pada fitur: " + ", ".join(bad))

    for col in CATEGORICAL_FEATURES:
        X[col] = X[col].astype(str).str.strip().str.lower()

    allowed = {
        "day_of_week": {"0", "1", "2", "3", "4"},
        "month": {str(i) for i in range(1, 13)},
        "rsi_zone": {"netral", "overbought", "oversold"},
        "macd_cross": {"bearish", "bullish"},
    }
    for col, valid in allowed.items():
        invalid = sorted(set(X[col]) - valid)
        if invalid:
            raise ValueError(f"Nilai {col} tidak valid: {invalid}. Pilihan yang diterima: {sorted(valid)}")
    return X


def prediction_label(value):
    try:
        return "NAIK" if int(value) == 1 else "TURUN"
    except Exception:
        return str(value)


def _predict_model(model, X: pd.DataFrame, threshold=None):
    p_up = p_down = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)
        classes = list(model.classes_)
        p_up = probs[:, classes.index(1)] if 1 in classes else None
        p_down = probs[:, classes.index(0)] if 0 in classes else None
    if threshold is not None and p_up is not None:
        predictions = (p_up >= threshold).astype(int)
    else:
        predictions = model.predict(X)
    return [prediction_label(value) for value in predictions], p_up, p_down

def render_prediction_result(bundle, X: pd.DataFrame, obs_label: Optional[str] = None):
    st.subheader("Prediksi Arah IHSG")
    if obs_label:
        st.caption(f"Hari bursa berikutnya setelah penutupan {obs_label}.")

    cards = []
    for name, model in bundle["models"].items():
        metrics = bundle["metrics"].get(name, {})
        labels, p_up, p_down = _predict_model(model, X, metrics.get("threshold"))
        label = labels[0]
        icon = "↑" if label == "NAIK" else "↓"
        direction = "up" if label == "NAIK" else "down"

        probabilities = ""
        if p_up is not None and p_down is not None:
            up, down = p_up[0], p_down[0]
            probabilities = (
                f'<div class="probbar" aria-hidden="true"><div class="u" style="width:{up:.1%}"></div>'
                f'<div class="d" style="width:{down:.1%}"></div></div>'
                f'<div class="problegend"><span class="u mono">Naik {up:.1%}</span>'
                f'<span class="d mono">Turun {down:.1%}</span></div>'
            )
        validation = ""
        if "accuracy" in metrics:
            validation = (
                '<div class="prediction-validation">Akurasi data uji '
                f'<span class="prediction-metric mono">{metrics["accuracy"]:.1%}</span></div>'
            )
        if "threshold" in metrics:
            validation += (
                '<div class="prediction-validation">Ambang naik '
                f'<span class="prediction-metric mono">{metrics["threshold"]:.1%}</span></div>'
            )

        cards.append(
            f'<article class="prediction-card">'
            f'<div class="prediction-card-top"><h3 class="prediction-name">{escape(name)}</h3></div>'
            f'<p class="prediction-direction {direction}"><span aria-hidden="true">{icon}</span> {label}</p>'
            f'{probabilities}{validation}</article>'
        )
    st.markdown(f'<div class="prediction-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def hero(title: str, text: str):
    st.markdown(
        '<header class="hero"><div class="hero-icon" aria-hidden="true">'
        '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65">'
        '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="11" rx="1"/>'
        '<rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="18" width="7" height="3" rx="1"/>'
        '</svg></div>'
        f'<div><h1>{title}</h1><p>{text}</p></div></header>',
        unsafe_allow_html=True,
    )


def _fmt_pct_pill(val: float, invert: bool = False) -> str:
    cls = "up" if (val >= 0 and not invert) or (val < 0 and invert) else "down"
    sign = "+" if val >= 0 else ""
    return f'<span class="pill {cls} mono">{sign}{val*100:.2f}%</span>'


def _market_sparkline(values, color, name):
    points = np.asarray(values, dtype=float)
    points = points[np.isfinite(points)]
    if len(points) < 2:
        return ""
    low = float(points.min())
    spread = float(points.max()) - low
    levels = 60 - (points - low) / spread * 48 if spread else np.full(len(points), 36)
    coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(np.linspace(0, 210, len(points)), levels))
    return (
        '<svg class="kpi-spark" viewBox="0 0 210 74" preserveAspectRatio="none" aria-hidden="true">'
        f'<defs><linearGradient id="trend-{name}" x2="0" y2="1">'
        f'<stop stop-color="{color}" stop-opacity=".24"/><stop offset="100%" stop-color="{color}" stop-opacity="0"/>'
        f'</linearGradient></defs><polygon fill="url(#trend-{name})" points="0,74 {coords} 210,74"/>'
        f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="1.5" '
        'stroke-linecap="round" stroke-linejoin="round" vector-effect="non-scaling-stroke"/></svg>'
    )


def _market_overview(values, observation, ihsg_close, fx_close, trends):
    day_name = HARI_ID[int(values["day_of_week"])]
    macd = values["macd_cross"]
    palette = {"ihsg": DARK["up"], "fx": "#38BDF8", "rsi": "#F2A441", "macd": "#B88BFF"}
    entries = [
        ("ihsg", "Penutupan IHSG", "IDX Composite", f"{ihsg_close:,.2f}", _fmt_pct_pill(values["ret_1d"]), "vs sesi sebelumnya"),
        ("fx", "Kurs USD/IDR", "Rupiah per dolar AS", f"Rp {fx_close:,.2f}", _fmt_pct_pill(values["fx_ret_1d"]), "perubahan lag 1 sesi"),
        ("rsi", "RSI 14", "Momentum IHSG", f"{values['rsi14']:.1f}", "", values["rsi_zone"].capitalize()),
        ("macd", "MACD", "Momentum terhadap harga", f"{values['macd'] * 100:+.2f}%",
         f'<span class="pill {"up" if macd == "bullish" else "down"}">{macd.capitalize()}</span>', "vs garis sinyal"),
    ]
    cards = "".join(
        f'<article class="kpi-card">{_market_sparkline(trends[key], palette[key], key)}'
        f'<p class="kpi-title">{name}</p><p class="kpi-description">{description}</p>'
        f'<p class="kpi-val">{value}</p><p class="kpi-sub">{status}<span>{detail}</span></p></article>'
        for key, name, description, value, status, detail in entries
    )
    st.markdown(
        '<section class="market-strip" aria-label="Konteks pasar"><h2>Konteks pasar</h2>'
        '<div class="market-rows"><div class="market-quote"><div><strong>IDX Composite</strong>'
        '<small>Bursa Efek Indonesia</small></div><span class="pill neu">^JKSE</span></div>'
        '<div class="market-quote"><div><strong>Observasi terakhir</strong><small>Yahoo Finance</small></div>'
        f'<div class="mono">{observation}<small>{day_name}</small></div></div></div></section>'
        f'<h2 class="overview-heading">Ringkasan pasar</h2><div class="kpi-grid">{cards}</div>',
        unsafe_allow_html=True,
    )


def _render_feature_cards(vals: dict):
    groups = [
        ("Return & Moving Average", [
            ("ret_1d", f"{vals['ret_1d']*100:+.2f}%"),
            ("ret_5d", f"{vals['ret_5d']*100:+.2f}%"),
            ("ret_10d", f"{vals['ret_10d']*100:+.2f}%"),
            ("close_sma5 / ema5", f"{vals['close_sma5']:.4f} / {vals['close_ema5']:.4f}"),
            ("close_sma10 / ema10", f"{vals['close_sma10']:.4f} / {vals['close_ema10']:.4f}"),
            ("close_sma20 / ema20", f"{vals['close_sma20']:.4f} / {vals['close_ema20']:.4f}"),
        ]),
        ("Momentum & Volatilitas", [
            ("rsi14", f"{vals['rsi14']:.2f}"),
            ("macd / signal", f"{vals['macd']:+.5f} / {vals['macd_signal']:+.5f}"),
            ("bb_pctb", f"{vals['bb_pctb']:.4f}"),
            ("stoch_k", f"{vals['stoch_k']:.2f}"),
            ("atr14_pct", f"{vals['atr14_pct']*100:.2f}%"),
            ("vol10 / volume_chg", f"{vals['vol10']*100:.2f}% / {vals['volume_chg']*100:+.1f}%"),
        ]),
        ("Kurs USD/IDR (Lag 1 Hari)", [
            ("fx_ret_1d", f"{vals['fx_ret_1d']*100:+.2f}%"),
            ("fx_ret_5d", f"{vals['fx_ret_5d']*100:+.2f}%"),
            ("fx_close_sma10", f"{vals['fx_close_sma10']:.4f}"),
            ("fx_vol10", f"{vals['fx_vol10']*100:.2f}%"),
        ]),
        ("Kalender & Sinyal Kategorikal", [
            ("day_of_week", f"{vals['day_of_week']} ({HARI_ID[int(vals['day_of_week'])]})"),
            ("month", f"Bulan ke-{vals['month']}"),
            ("rsi_zone", vals["rsi_zone"].upper()),
            ("macd_cross", vals["macd_cross"].upper()),
        ]),
    ]
    cards_html = []
    for title, rows in groups:
        row_items = "".join(
            f'<div class="feat-row"><span class="feat-name">{k}</span>'
            f'<span class="feat-val mono">{v}</span></div>'
            for k, v in rows
        )
        cards_html.append(f'<div class="feat-box"><h5>{title}</h5>{row_items}</div>')
    st.markdown(f'<div class="feat-grid">{"".join(cards_html)}</div>', unsafe_allow_html=True)


def _ihsg_chart_spec(prices, chart_mode, intraday, accent):
    x_field = {"field": "Waktu", "type": "ordinal", "sort": None}
    tick_count = min(6, len(prices))
    tick_indices = np.linspace(0, len(prices) - 1, tick_count, dtype=int)
    x = {
        **x_field,
        "axis": {
            "title": "Waktu (WIB)" if intraday else "Tanggal",
            "values": prices["Waktu"].iloc[tick_indices].tolist(),
            "labelAngle": 0, "labelOverlap": "greedy", "grid": False,
        },
    }
    low = float(prices["Low" if chart_mode == "Candle" else "Close"].min())
    high = float(prices["High" if chart_mode == "Candle" else "Close"].max())
    margin = max((high - low) * 0.13, 0.5)
    price_min, price_max = low - margin, high + margin
    price_axis = {
        "title": "IHSG (poin)", "orient": "right", "tickCount": 5,
        "format": ",.1f" if high - low < 10 else ",.0f", "grid": True,
    }

    def y(field):
        return {
            "field": field, "type": "quantitative",
            "scale": {"domain": [price_min, price_max], "zero": False, "nice": False},
            "axis": price_axis,
        }

    def price_rule(value, color):
        return {
            "data": {"values": [{"Harga": float(value)}]},
            "mark": {"type": "rule", "color": color, "strokeDash": [4, 4], "opacity": 0.75},
            "encoding": {"y": y("Harga")},
        }

    close = prices["Close"]
    candle_color = {
        "field": "Arah", "type": "nominal", "legend": None,
        "scale": {"domain": ["Naik", "Turun"], "range": [DARK["accent"], DARK["down"]]},
    }
    if chart_mode == "Area":
        price_layers = [{
            "mark": {
                "type": "area", "clip": True,
                "line": {"color": accent, "strokeWidth": 2},
                "color": {
                    "gradient": "linear", "x1": 0, "x2": 0, "y1": 1, "y2": 0,
                    "stops": [{"offset": 0, "color": f"{accent}05"},
                              {"offset": 1, "color": f"{accent}42"}],
                },
            },
            "encoding": {"x": x, "y": y("Close"), "y2": {"datum": price_min}},
        }, price_rule(close.iloc[0], "#64748B")]
    else:
        price_layers = [
            {
                "mark": {"type": "rule", "strokeWidth": 1.2},
                "encoding": {"x": x, "y": y("Low"), "y2": {"field": "High"}, "color": candle_color},
            },
            {
                "mark": {"type": "bar"},
                "encoding": {"x": x, "y": y("BodyBot"), "y2": {"field": "BodyTop"}, "color": candle_color},
            },
            {
                "mark": {"type": "line", "color": "#F59E0B", "strokeWidth": 1.5},
                "encoding": {"x": x, "y": y("MA20")},
            },
        ]

    tooltip = [{"field": "Waktu", "type": "ordinal", "title": "Waktu (WIB)" if intraday else "Tanggal"}]
    tooltip.extend(
        {"field": field, "type": "quantitative", "format": number_format}
        for field, number_format in [
            ("Open", ",.2f"), ("High", ",.2f"), ("Low", ",.2f"),
            ("Close", ",.2f"), ("MA20", ",.2f"), ("Volume", ",.0f"),
        ]
    )
    hover = {"param": "hover", "empty": False}
    price_layers.extend([
        price_rule(close.iloc[-1], accent),
        {
            "params": [{
                "name": "hover",
                "select": {"type": "point", "encodings": ["x"], "nearest": True, "on": "mouseover", "clear": "mouseout"},
            }],
            "mark": {"type": "rule", "color": "#94A3B8", "strokeDash": [3, 3]},
            "encoding": {"x": x, "opacity": {"condition": {**hover, "value": 0.85}, "value": 0}, "tooltip": tooltip},
        },
        {
            "mark": {"type": "point", "filled": True, "size": 45, "color": accent, "stroke": "#E2E8F0"},
            "encoding": {
                "x": x, "y": y("Close"),
                "opacity": {"condition": {**hover, "value": 1}, "value": 1 if len(prices) == 1 else 0},
            },
        },
    ])
    spec = {
        "height": 240,
        "autosize": {"type": "fit-x", "contains": "padding"},
        "background": DARK["card"],
        "padding": {"left": 8, "right": 10, "top": 8, "bottom": 8},
        "config": {
            "view": {"stroke": DARK["line"]},
            "axis": {
                "gridColor": "#242424", "domainColor": "#606060", "tickColor": "#606060",
                "labelColor": DARK["muted"], "titleColor": DARK["muted"], "labelFontSize": 11,
                "titleFontSize": 11, "titlePadding": 8,
            },
        },
        "layer": price_layers,
    }
    if chart_mode == "Candle":
        volume = {
            "mark": {"type": "bar", "opacity": 0.24},
            "encoding": {
                "x": x,
                "y": {
                    "field": "Volume", "type": "quantitative",
                    "scale": {"domain": [0, max(float(prices["Volume"].max()) * 5, 1)]}, "axis": None,
                },
                "color": candle_color,
            },
        }
        spec["layer"] = [volume, {"layer": price_layers}]
        spec["resolve"] = {"scale": {"y": "independent"}}
    return spec


def _chart_period_changes(history, as_of_date):
    if history.empty:
        return {}

    closes = history["Close"]
    last_close = closes.iloc[-1]
    changes = {}
    for chart_range in CHART_RANGES:
        sessions = CHART_INTRADAY_SESSIONS.get(chart_range)
        if sessions:
            previous_closes = closes.iloc[:-sessions]
        else:
            start_date = pd.Timestamp(_chart_start_date(as_of_date, chart_range))
            previous_closes = closes.loc[closes.index < start_date]
        if not previous_closes.empty and previous_closes.iloc[-1] > 0:
            previous_close = previous_closes.iloc[-1]
            points = last_close - previous_close
            changes[chart_range] = (points, points / previous_close * 100)
    return changes


def _chart_change_caption(change):
    if change is None:
        return "—"
    percent = round(change[1], 2)
    if percent == 0:
        return "0.00%"
    color = "green" if percent > 0 else "red"
    return f":{color}[{percent:+.2f}%]"


def render_ihsg_chart(as_of_date):
    st.markdown('<div class="market-panel-title"><h2>Grafik IHSG</h2></div>', unsafe_allow_html=True)
    chart_mode = st.radio("Tipe grafik", ["Area", "Candle"], horizontal=True, key="ihsg_chart_mode")
    chart_body = st.container()
    try:
        changes = _chart_period_changes(fetch_chart_history(as_of_date), as_of_date)
    except (ValueError, KeyError, OSError):
        changes = {}
    chart_range = st.radio(
        "Periode grafik", CHART_RANGES, horizontal=True, label_visibility="collapsed", key="ihsg_chart_range",
        captions=[_chart_change_caption(changes.get(period)) for period in CHART_RANGES],
    )

    intraday = chart_range in CHART_INTRADAY_SESSIONS
    try:
        prices = fetch_chart_ohlcv(as_of_date, chart_range)
    except (ValueError, KeyError, OSError):
        prices = pd.DataFrame()
    if prices.empty:
        chart_body.warning("Data IHSG untuk periode ini tidak tersedia. Coba periode lain atau tanggal yang lebih baru.")
        return

    prices = prices.reindex(columns=["Open", "High", "Low", "Close", "Volume"]).copy()
    time_format = "%d/%m %H:%M" if intraday else "%d/%m/%y"
    prices["Waktu"] = prices.index.strftime("%H:%M" if chart_range == "1 day" else time_format)
    for field in ("Open", "High", "Low"):
        prices[field] = prices[field].fillna(prices["Close"])
    prices["Volume"] = prices["Volume"].fillna(0)
    prices["MA20"] = prices["Close"].rolling(20, min_periods=1).mean()
    prices["Arah"] = np.where(prices["Close"] >= prices["Open"], "Naik", "Turun")
    prices["BodyBot"] = prices[["Open", "Close"]].min(axis=1)
    prices["BodyTop"] = prices[["Open", "Close"]].max(axis=1).clip(lower=prices["BodyBot"] + 0.01)

    last = prices.iloc[-1]
    selected_change = changes.get(chart_range)
    change = selected_change[0] if selected_change else last["Close"] - prices["Close"].iloc[0]
    accent = DARK["accent"] if change >= 0 else DARK["down"]
    chart_body.caption(
        f"{last.name.strftime(time_format)} · O {last['Open']:,.2f} · H {last['High']:,.2f} · "
        f"L {last['Low']:,.2f} · C {last['Close']:,.2f}"
        + (f" · MA20 {last['MA20']:,.2f}" if chart_mode == "Candle" else "")
    )
    spec = _ihsg_chart_spec(prices, chart_mode, intraday, accent)
    chart_body.vega_lite_chart(prices.reset_index(drop=True), spec, theme=None, use_container_width=True)


def page_auto(model):
    title_column, action_column = st.columns([4, 1])
    with title_column:
        hero("Dashboard IHSG", "Pantau pasar dan bandingkan prediksi arah untuk hari bursa berikutnya.")
    with action_column:
        predict = st.button("Jalankan prediksi", type="primary")

    predictions = st.container()
    overview = st.container()
    chart_column, forecast_column = st.columns([3, 2])
    with chart_column:
        chart_panel = st.container(border=True)
    with forecast_column:
        with st.container(border=True):
            st.markdown(
                '<div class="market-panel-title"><h2>Prediksi berikutnya</h2>'
                '<p>Pilih tanggal observasi untuk menjalankan model.</p></div>',
                unsafe_allow_html=True,
            )
            today_jkt = datetime.now(ZoneInfo("Asia/Jakarta")).date()
            target_obs_date = st.date_input("Tanggal observasi (WIB)", value=today_jkt, max_value=today_jkt)
            refresh = st.button("Muat ulang data", use_container_width=True)
            st.caption("Data sesi hari ini final setelah pukul 16.15 WIB.")
            if model["metrics"]:
                model_rows = "".join(
                    f'<div class="forecast-model-row"><span>{escape(name)}</span><span>{stats["accuracy"]:.1%}</span></div>'
                    for name, stats in model["metrics"].items() if "accuracy" in stats
                )
                st.markdown(
                    f'<section class="forecast-models"><h3>Akurasi data uji</h3>{model_rows}</section>',
                    unsafe_allow_html=True,
                )

    if refresh:
        fetch_latest_features.clear()
        fetch_chart_history.clear()
        fetch_chart_ohlcv.clear()

    if target_obs_date is None:
        overview.warning("Pilih tanggal observasi terlebih dahulu.")
        return

    try:
        auto_vals, actual_obs_date, ihsg_close, fx_close, note, trends = fetch_latest_features(
            target_obs_date.isoformat()
        )
        with overview:
            _market_overview(auto_vals, actual_obs_date, ihsg_close, fx_close, trends)
            if note:
                st.info(note)
        with chart_panel:
            render_ihsg_chart(target_obs_date)

        row = pd.DataFrame([auto_vals], columns=FEATURE_COLUMNS)
        X = prepare_input(row)
        if predict:
            st.session_state["auto_prediction_date"] = actual_obs_date
        if st.session_state.get("auto_prediction_date") == actual_obs_date:
            with predictions:
                render_prediction_result(model, X, obs_label=actual_obs_date)

        with st.expander("Rincian 25 fitur"):
            summary, raw = st.tabs(["Ringkasan per kategori", "Tabel fitur"])
            with summary:
                _render_feature_cards(auto_vals)
            with raw:
                st.dataframe(X, use_container_width=True)
    except Exception as e:
        overview.error("Gagal mengambil atau memproses data otomatis: " + str(e))


def page_csv(bundle):
    hero(
        "Upload CSV",
        "Prediksi banyak baris observasi sekaligus. File CSV wajib memuat seluruh 25 kolom fitur sesuai skema training.",
    )
    template = pd.DataFrame([{
        **DEFAULTS,
        "day_of_week": "0", "month": "1",
        "rsi_zone": "netral", "macd_cross": "bullish",
    }])[FEATURE_COLUMNS]

    c_dl, c_info = st.columns([1, 2])
    with c_dl:
        st.download_button(
            "⬇️ Unduh Template CSV",
            data=template.to_csv(index=False).encode("utf-8"),
            file_name="template_fitur_ihsg.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with c_info:
        st.caption(
            "Pastikan setiap kolom dihitung dengan rumus yang identik dengan notebook training "
            "(contoh: close_sma5 = harga penutupan dibagi rata-rata 5 hari, bukan selisihnya)."
        )

    uploaded = st.file_uploader("Pilih atau tarik file CSV ke sini", type=["csv"])
    if uploaded is not None:
        try:
            raw = pd.read_csv(uploaded)
            if raw.empty:
                raise ValueError("File CSV belum berisi baris observasi.")
            X = prepare_input(raw)
            st.success(f"Validasi berhasil: {len(X):,} baris siap diprediksi dengan 25 fitur lengkap.")

            with st.expander("Pratinjau 10 baris pertama", expanded=True):
                st.dataframe(X.head(10), use_container_width=True)

            signature = (sha256(uploaded.getbuffer()).digest(), os.stat(MODEL_PATH).st_mtime_ns)
            if st.button("Jalankan Prediksi Batch CSV", type="primary", use_container_width=True):
                result = raw.copy()
                direction_columns = []
                cards = []
                for name, model in bundle["models"].items():
                    suffix = "_".join(name.lower().split())
                    column = f"prediksi_{suffix}"
                    threshold = bundle["metrics"].get(name, {}).get("threshold")
                    labels, p_up, p_down = _predict_model(model, X, threshold)
                    result[column] = labels
                    direction_columns.append(column)
                    if p_up is not None:
                        result[f"probabilitas_naik_{suffix}"] = p_up
                    if p_down is not None:
                        result[f"probabilitas_turun_{suffix}"] = p_down

                    n_up = labels.count("NAIK")
                    n_down = len(labels) - n_up
                    probability = f"{float(np.mean(p_up)):.1%}" if p_up is not None else "—"
                    cards.append(
                        f'<article class="prediction-card">'
                        f'<h3 class="prediction-name">{escape(name)}</h3>'
                        f'<div class="problegend"><span class="u mono">{n_up:,} naik</span>'
                        f'<span class="d mono">{n_down:,} turun</span></div>'
                        f'<div class="prediction-validation">Rata-rata peluang naik '
                        f'<span class="prediction-metric mono">{probability}</span></div></article>'
                    )

                front_columns = direction_columns + [c for c in result if c not in raw and c not in direction_columns]
                result = result[front_columns + [c for c in raw if c not in front_columns]]
                st.session_state["ihsg_csv_prediction"] = (signature, result, cards)

            previous = st.session_state.get("ihsg_csv_prediction")
            if previous is not None and previous[0] == signature:
                _, result, cards = previous
                st.subheader(f"Hasil Prediksi · {len(result):,} Observasi")
                st.markdown(f'<div class="prediction-grid">{"".join(cards)}</div>', unsafe_allow_html=True)
                st.dataframe(result, use_container_width=True, hide_index=True)
                st.download_button(
                    "⬇️ Unduh Hasil Prediksi (.csv)",
                    data=result.to_csv(index=False).encode("utf-8"),
                    file_name="hasil_prediksi_ihsg.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
        except Exception as e:
            st.error(str(e))


def page_manual(bundle):
    hero(
        "Input Manual",
        "Uji sensitivitas model dengan memasukkan nilai 25 fitur secara mandiri. Nilai bawaan merupakan kondisi netral, bukan data pasar aktual.",
    )
    with st.form("manual_prediction"):
        values = {}

        def number_group(title, cols, hint=None):
            st.markdown(f"#### {title}")
            if hint:
                st.caption(hint)
            cs = st.columns(3)
            for i, col in enumerate(cols):
                with cs[i % 3]:
                    values[col] = st.number_input(col, value=float(DEFAULTS[col]), format="%.6f")
            st.divider()

        number_group(
            "1. Return & Rasio Harga terhadap Moving Average",
            [
                "ret_1d", "ret_5d", "ret_10d", "close_sma5", "close_ema5",
                "close_sma10", "close_ema10", "close_sma20", "close_ema20",
            ],
            hint="close_sma/ema = harga penutupan dibagi rata-rata (1.0 = tepat di garis MA). Return dalam bentuk desimal (0.01 = +1%).",
        )
        number_group(
            "2. Momentum & Volatilitas",
            [
                "rsi14", "macd", "macd_signal", "bb_pctb", "stoch_k",
                "atr14_pct", "vol10", "volume_chg",
            ],
            hint="macd dan macd_signal sudah dinormalisasi terhadap harga penutupan (mis. 0.003).",
        )
        number_group(
            "3. Indikator Kurs USD/IDR (Lag 1 Hari)",
            ["fx_ret_1d", "fx_ret_5d", "fx_close_sma10", "fx_vol10"],
            hint="Menggunakan data penutupan USD/IDR satu hari bursa sebelumnya.",
        )

        st.markdown("#### 4. Kalender & Kategori Sinyal")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            values["day_of_week"] = st.selectbox(
                "day_of_week", ["0", "1", "2", "3", "4"],
                format_func=lambda x: f"{x} ({HARI_ID[int(x)]})",
                help="Hari observasi (0=Senin s.d. 4=Jumat), bukan hari target prediksi.",
            )
        with c2:
            values["month"] = st.selectbox("month", [str(i) for i in range(1, 13)])
        with c3:
            values["rsi_zone"] = st.selectbox("rsi_zone", ["netral", "overbought", "oversold"])
        with c4:
            values["macd_cross"] = st.selectbox("macd_cross", ["bullish", "bearish"])

        st.write("")
        submitted = st.form_submit_button("🔮 Prediksi Arah IHSG", type="primary", use_container_width=True)

    if submitted:
        try:
            row = pd.DataFrame([values], columns=FEATURE_COLUMNS)
            render_prediction_result(bundle, prepare_input(row))
        except Exception as e:
            st.error("Prediksi gagal: " + str(e))


def page_about(bundle):
    hero(
        "Tentang Model",
        "Arsitektur pipeline machine learning, definisi target prediksi, serta rincian 25 fitur yang digunakan.",
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            '<div class="sec-card">'
            '<div class="sec-head"><h4>Arsitektur & Target</h4></div>'
            '<p style="font-size:.9rem;line-height:1.6;margin:0;">'
            f'<b>Algoritma:</b> {escape(", ".join(bundle["models"]))}.<br><br>'
            '<b>Target Klasifikasi:</b><br>'
            '• <span class="pill up">1 = NAIK</span> Penutupan besok &gt; penutupan hari ini.<br>'
            '• <span class="pill down">0 = TURUN</span> Penutupan besok &le; penutupan hari ini.'
            '</p></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="sec-card">'
            '<div class="sec-head"><h4>Sumber Data & Konsistensi</h4></div>'
            '<p style="font-size:.9rem;line-height:1.6;margin:0;">'
            '<b>Sumber Otomatis:</b> Yahoo Finance (<span class="mono">^JKSE</span> untuk IHSG '
            'dan <span class="mono">IDR=X</span> untuk USD/IDR).<br><br>'
            '<b>Fitur:</b> Prediksi otomatis dan notebook memakai rumus 25 fitur yang sama. '
            'Evaluasi utama memakai histori pada kalender bersama IHSG dan kurs. '
            'Prediksi otomatis memakai jendela 300 hari kalender dan meneruskan nilai kurs terakhir saat datanya kosong.'
            '</p></div>',
            unsafe_allow_html=True,
        )

    evaluation = bundle["evaluation"]
    if evaluation:
        st.subheader("Evaluasi Historis")
        st.caption(
            f'{evaluation["test_start"]} sampai {evaluation["test_end"]} · '
            f'{evaluation["test_rows"]:,} observasi uji kronologis. '
            f'Akurasi tebakan kelas mayoritas {evaluation["dummy_accuracy"]:.2%}.'
        )
        rows = []
        for name, metrics in bundle["metrics"].items():
            improvement = (metrics["accuracy"] - metrics["baseline_accuracy"]) * 100
            rows.append({
                "Model": name,
                "Akurasi referensi": f'{metrics["baseline_accuracy"]:.2%}',
                "Akurasi": f'{metrics["accuracy"]:.2%}',
                "Perubahan": f"{improvement:+.2f} poin",
                "Akurasi seimbang": f'{metrics["balanced_accuracy"]:.2%}',
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        if "Gradient Boosting" in bundle["models"]:
            st.caption("Referensi Gradient Boosting memakai klasifikasi kelas mayoritas dari notebook awal.")

    st.markdown("#### Ringkasan 25 Fitur Input")
    feat_summary = pd.DataFrame([
        ("Tren & Moving Average", 9, "ret_1d, ret_5d, ret_10d, close_sma5/10/20, close_ema5/10/20"),
        ("Momentum & Volatilitas", 8, "rsi14 (Wilder), macd, macd_signal, bb_pctb, stoch_k, atr14_pct, vol10, volume_chg"),
        ("Makro Kurs USD/IDR", 4, "fx_ret_1d, fx_ret_5d, fx_close_sma10, fx_vol10 (di-lag 1 hari bursa)"),
        ("Kalender & Kategori", 4, "day_of_week (0–4), month (1–12), rsi_zone, macd_cross"),
    ], columns=["Kelompok Fitur", "Jumlah", "Daftar Fitur"])
    st.dataframe(feat_summary, use_container_width=True, hide_index=True)

    st.markdown(
        '<div class="disclaimer"><b>Batasan Penggunaan:</b> Pergerakan harian indeks saham '
        'memiliki tingkat noise tinggi sehingga akurasi model umumnya hanya sedikit di atas '
        'tebakan acak. Aplikasi ini ditujukan untuk pembelajaran dan eksplorasi kuantitatif, '
        'bukan rekomendasi transaksi.</div>',
        unsafe_allow_html=True,
    )


PAGES = ["Dashboard", "Upload CSV", "Input Manual", "Tentang Model"]


def _sync(src: str, dst: str):
    st.session_state[dst] = st.session_state[src]


def main():
    for k in ("nav_side", "nav_top"):
        if st.session_state.get(k) not in PAGES:
            st.session_state[k] = PAGES[0]

    now_jkt = datetime.now(ZoneInfo("Asia/Jakarta"))
    is_closed = now_jkt.weekday() >= 5 or (now_jkt.hour * 60 + now_jkt.minute) >= 16 * 60 + 15
    market_status = "Data Final" if is_closed else "Sesi Berjalan"

    with st.sidebar:
        st.markdown(
            '<div class="brand"><div class="logo" aria-hidden="true">IH</div><div><b>IHSG Predictor</b>'
            '<small>IDX Composite</small></div></div>'
            '<p class="sidebar-section">Menu</p>',
            unsafe_allow_html=True,
        )
        st.radio(
            "Menu", PAGES, key="nav_side", label_visibility="collapsed",
            on_change=_sync, args=("nav_side", "nav_top"),
        )
        st.divider()
        st.markdown(
            f'<div class="side-status">'
            f'<div class="row"><span class="lbl">IDX Composite</span><span class="market-state-dot" aria-hidden="true"></span></div>'
            f'<div class="row"><span class="lbl">Waktu WIB</span><span class="val mono">{now_jkt.strftime("%H:%M")}</span></div>'
            f'<div class="row"><span class="lbl">Status Bursa</span><span class="val">{market_status}</span></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.caption("Proyek edukasi. Bukan saran investasi.")

    st.markdown(build_css(), unsafe_allow_html=True)
    st.radio(
        "Menu", PAGES, key="nav_top", horizontal=True, label_visibility="collapsed",
        on_change=_sync, args=("nav_top", "nav_side"),
    )
    page = st.session_state["nav_side"]

    if sklearn.__version__ != TRAIN_SKLEARN_VERSION:
        st.warning(
            f"Versi scikit-learn di server ({sklearn.__version__}) berbeda dari saat model dilatih "
            f"({TRAIN_SKLEARN_VERSION}). Prediksi bisa keliru. Pasang scikit-learn=={TRAIN_SKLEARN_VERSION}."
        )

    try:
        model = load_model(os.stat(MODEL_PATH).st_mtime_ns)
    except Exception as e:
        st.error("Model gagal dimuat.")
        st.exception(e)
        st.stop()

    if page == PAGES[0]:
        page_auto(model)
    elif page == PAGES[1]:
        page_csv(model)
    elif page == PAGES[2]:
        page_manual(model)
    else:
        page_about(model)

    st.markdown(
        '<div class="foot">IHSG Direction Predictor • Hasil bergantung pada kualitas data dan kesesuaian preprocessing.</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
