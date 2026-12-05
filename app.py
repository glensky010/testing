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
    X["volume_chg"] = v.pct_change().replace([np.inf, -np.inf], np.nan)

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
    paper="#0A101D", card="#111A2E", card2="#162138", ink="#E8EEF8", muted="#94A3B8", line="#22304A",
    up="#34D399", upbg="#0D2B24", upline="#1B5747", down="#F87171", downbg="#32161A",
    downline="#682930", blue="#3B82F6", bluehover="#2563EB", bluesoft="#172744",
    side="#0D1526", hero="#131E36", hero2="#1B2B4B", heroline="#2A3F6B",
)


def build_css() -> str:
    vars_css = ";".join(f"--{k}:{val}" for k, val in DARK.items())
    template = """<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root { __VARS__; color-scheme: dark; }

html, body, [class*="css"], .stApp, button, input, textarea {
  font-family: 'Plus Jakarta Sans', system-ui, -apple-system, sans-serif;
}
.mono {
  font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace;
  font-variant-numeric: tabular-nums;
}

.stApp, [data-testid="stAppViewContainer"] { background: var(--paper); }
.stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp [data-testid="stWidgetLabel"] p, .stApp [data-testid="stMarkdownContainer"] { color: var(--ink); }
.stApp .stCaption, .stApp [data-testid="stCaptionContainer"] { color: var(--muted); }
.block-container { max-width: 1120px; padding: 2rem 1.5rem 3rem 1.5rem; }

/* Header & sidebar toggle */
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stAppDeployButton"], [data-testid="stMainMenu"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], #MainMenu, footer { display: none !important; }
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] button,
[data-testid="collapsedControl"] button, [data-testid="stSidebarCollapseButton"] button {
  background: var(--blue) !important; color: #fff !important; border: 2px solid var(--blue) !important;
  border-radius: 12px !important; min-width: 44px; min-height: 44px; opacity: 1 !important;
  visibility: visible !important; box-shadow: 0 4px 12px rgba(0, 0, 0, .25);
}
[data-testid="stExpandSidebarButton"] *, [data-testid="stSidebarCollapsedControl"] button *,
[data-testid="collapsedControl"] button *, [data-testid="stSidebarCollapseButton"] button * {
  color: #fff !important; fill: #fff !important; stroke: #fff !important; opacity: 1 !important;
}

/* Sidebar */
[data-testid="stSidebar"] { background: var(--side); border-right: 1px solid var(--line); }
[data-testid="stSidebar"] .block-container, [data-testid="stSidebarUserContent"] { padding-top: 1.2rem; }
.brand {
  display: flex; gap: .75rem; align-items: center; padding: .25rem 0 1rem 0;
  border-bottom: 1px solid var(--line); margin-bottom: 1rem;
}
.brand .logo {
  width: 42px; height: 42px; border-radius: 12px;
  background: linear-gradient(135deg, var(--blue), var(--bluehover));
  color: #fff; display: flex; align-items: center; justify-content: center;
  font-size: 1.25rem; box-shadow: 0 4px 12px rgba(59, 130, 246, .28); flex-shrink: 0;
}
.brand b { font-size: 1.05rem; font-weight: 800; color: var(--ink); display: block; line-height: 1.2; }
.brand small { color: var(--muted); font-size: .78rem; }

[data-testid="stSidebar"] [role="radiogroup"] { gap: .35rem; }
[data-testid="stSidebar"] [role="radiogroup"] label {
  padding: .68rem .85rem; border-radius: 12px; width: 100%;
  border: 1px solid transparent; cursor: pointer; transition: all .15s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child { display: none; }
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: var(--card); border-color: var(--line); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background: var(--blue); box-shadow: 0 4px 12px rgba(59, 130, 246, .28);
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p { color: #fff !important; }
[data-testid="stSidebar"] [role="radiogroup"] label p { font-weight: 600; font-size: .94rem; }

.side-status {
  background: var(--card); border: 1px solid var(--line); border-radius: 12px;
  padding: .75rem .85rem; margin-bottom: .85rem; font-size: .8rem;
}
.side-status .row { display: flex; justify-content: space-between; align-items: center; margin-bottom: .35rem; }
.side-status .row:last-child { margin-bottom: 0; }
.side-status .lbl { color: var(--muted); }
.side-status .val { font-weight: 700; color: var(--ink); }
.dot-ok { color: var(--up); font-weight: 800; }

/* Hero Banner */
.hero {
  background: linear-gradient(135deg, var(--hero) 0%, var(--hero2) 100%);
  border: 1px solid var(--heroline); border-radius: 20px;
  padding: 1.65rem 1.95rem; margin-bottom: 1.35rem;
  box-shadow: 0 8px 24px rgba(0, 0, 0, .2);
}
.hero-badge {
  display: inline-block; font-size: .72rem; font-weight: 700; letter-spacing: .06em;
  text-transform: uppercase; color: #93C5FD !important; background: rgba(59, 130, 246, .18);
  border: 1px solid rgba(147, 197, 253, .28); padding: .22rem .65rem;
  border-radius: 999px; margin-bottom: .6rem;
}
.hero h1 {
  font-size: 1.85rem; font-weight: 800; letter-spacing: -.02em;
  margin: 0 0 .35rem 0; padding: 0; color: #fff !important;
}
.hero p { margin: 0; color: #CBD5E1 !important; max-width: 60ch; line-height: 1.55; font-size: .95rem; }

/* Custom KPI Grid */
.kpi-grid {
  display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: .85rem; margin: .6rem 0 1.1rem 0;
}
.kpi-card {
  background: var(--card); border: 1px solid var(--line); border-radius: 16px;
  padding: 1rem 1.1rem; transition: border-color .15s ease;
}
.kpi-card:hover { border-color: var(--blue); }
.kpi-title {
  font-size: .78rem; font-weight: 700; text-transform: uppercase; letter-spacing: .04em;
  color: var(--muted) !important; margin: 0 0 .35rem 0;
}
.kpi-val {
  font-size: 1.42rem; font-weight: 800; letter-spacing: -.02em;
  color: var(--ink) !important; margin: 0 0 .4rem 0; line-height: 1.2;
}
.kpi-sub { font-size: .8rem; color: var(--muted) !important; margin: 0; display: flex; align-items: center; gap: .4rem; flex-wrap: wrap; }
.pill {
  display: inline-flex; align-items: center; padding: .15rem .5rem; border-radius: 999px;
  font-size: .75rem; font-weight: 700; border: 1px solid transparent;
}
.pill.up { background: var(--upbg); color: var(--up) !important; border-color: var(--upline); }
.pill.down { background: var(--downbg); color: var(--down) !important; border-color: var(--downline); }
.pill.neu { background: var(--bluesoft); color: var(--blue) !important; border-color: var(--line); }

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
  margin: 0 0 .55rem 0; font-size: .84rem; font-weight: 700; color: var(--blue) !important;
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
  border-radius: 12px; font-weight: 700; padding: .68rem 1.15rem; min-height: 46px;
  border: 1.5px solid var(--blue); background: var(--card); color: var(--blue);
  transition: all .15s ease;
}
.stButton > button p, .stDownloadButton > button p { color: var(--blue) !important; font-weight: 700; }
.stButton > button:hover, .stDownloadButton > button:hover { background: var(--blue); }
.stButton > button:hover p, .stDownloadButton > button:hover p { color: #fff !important; }
.stButton > button[kind="primary"], div[data-testid="stFormSubmitButton"] > button[kind="primary"] {
  background: linear-gradient(135deg, var(--blue), var(--bluehover));
  border-color: var(--blue); color: #fff; box-shadow: 0 4px 14px rgba(59, 130, 246, .28);
}
.stButton > button[kind="primary"] p, div[data-testid="stFormSubmitButton"] > button[kind="primary"] p {
  color: #fff !important;
}
.stButton > button[kind="primary"]:hover { filter: brightness(1.06); }
.stButton > button:focus-visible { outline: 3px solid #8DB4EA; outline-offset: 2px; }

/* Top menu for mobile/tablet */
.st-key-nav_top { display: none; }
.st-key-nav_top [role="radiogroup"] { display: flex; flex-wrap: wrap; gap: .5rem; }
.st-key-nav_top [role="radiogroup"] label {
  flex: 1 1 45%; justify-content: center; padding: .68rem .6rem; border-radius: 12px;
  border: 1.5px solid var(--line); background: var(--card); cursor: pointer;
}
.st-key-nav_top [role="radiogroup"] label > div:first-child { display: none; }
.st-key-nav_top [role="radiogroup"] label:has(input:checked) { background: var(--blue); border-color: var(--blue); }
.st-key-nav_top [role="radiogroup"] label:has(input:checked) p { color: #fff !important; }
.st-key-nav_top [role="radiogroup"] label p { font-weight: 700; font-size: .88rem; text-align: center; }

/* Compact Chart Mode Switcher */
.st-key-stockbit_chart_mode [role="radiogroup"] {
  display: flex; gap: .35rem; justify-content: flex-end; margin-top: .35rem;
}
.st-key-stockbit_chart_mode [role="radiogroup"] label {
  padding: .42rem .85rem; border-radius: 10px;
  border: 1px solid var(--line); background: var(--card); cursor: pointer;
}
.st-key-stockbit_chart_mode [role="radiogroup"] label > div:first-child { display: none; }
.st-key-stockbit_chart_mode [role="radiogroup"] label:has(input:checked) {
  background: var(--blue); border-color: var(--blue);
}
.st-key-stockbit_chart_mode [role="radiogroup"] label:has(input:checked) p { color: #fff !important; }
.st-key-stockbit_chart_mode [role="radiogroup"] label p { font-size: .82rem; font-weight: 700; }

/* Vega-Lite chart: full container width without overflowing right */
[data-testid="stVegaLiteChart"],
[data-testid="stArrowVegaLiteChart"],
[data-testid="stVegaLiteChart"] > div,
[data-testid="stArrowVegaLiteChart"] > div,
[data-testid="stElementContainer"]:has(.vega-embed),
.vega-embed,
.vega-embed.has-actions,
.vega-embed .chart-wrapper {
  width: 100% !important;
  max-width: 100% !important;
  box-sizing: border-box !important;
  padding-right: 0 !important;
  display: block !important;
  overflow: hidden !important;
}
.vega-embed canvas,
.vega-embed svg {
  max-width: 100% !important;
  display: block !important;
}
.vega-embed summary {
  top: 6px !important;
  right: 6px !important;
}

/* Verdict Card */
.verdict {
  border-radius: 20px; padding: 1.65rem 1.85rem; margin: 1.1rem 0 1.2rem 0;
  border: 1.5px solid; box-shadow: 0 8px 24px rgba(0, 0, 0, .2);
}
.verdict.up { background: var(--upbg); border-color: var(--upline); }
.verdict.down { background: var(--downbg); border-color: var(--downline); }
.verdict-top {
  display: flex; justify-content: space-between; align-items: flex-start;
  flex-wrap: wrap; gap: .75rem;
}
.verdict .small {
  font-size: .82rem; font-weight: 700; text-transform: uppercase; letter-spacing: .05em;
  color: var(--muted) !important; margin: 0 0 .25rem 0;
}
.verdict .big { font-size: 2.5rem; font-weight: 800; letter-spacing: -.03em; line-height: 1.1; margin: 0; }
.verdict.up .big { color: var(--up) !important; }
.verdict.down .big { color: var(--down) !important; }
.conf-badge {
  padding: .35rem .75rem; border-radius: 999px; font-size: .8rem; font-weight: 700;
  background: var(--card); border: 1px solid var(--line); color: var(--ink) !important;
}
.verdict .sub { margin: .6rem 0 0 0; font-size: .95rem; color: var(--ink) !important; }
.probbar {
  display: flex; height: 14px; border-radius: 999px; overflow: hidden;
  background: var(--line); margin: 1.15rem 0 .55rem 0; gap: 2px;
}
.probbar .u { background: var(--up); border-radius: 999px 0 0 999px; }
.probbar .d { background: var(--down); border-radius: 0 999px 999px 0; }
.problegend { display: flex; justify-content: space-between; font-weight: 700; font-size: .95rem; }
.problegend .u { color: var(--up); }
.problegend .d { color: var(--down); }

.disclaimer {
  color: var(--muted) !important; font-size: .84rem; line-height: 1.55;
  background: var(--card); border: 1px solid var(--line);
  border-left: 4px solid var(--blue); border-radius: 12px;
  padding: .85rem 1rem; margin-top: .9rem;
}
.foot { color: var(--muted) !important; font-size: .82rem; text-align: center; margin-top: 1.8rem; }

@media (max-width: 960px) {
  .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .feat-grid { grid-template-columns: 1fr; }
}
@media (max-width: 900px) {
  .block-container { padding: 3.4rem 1rem 2.5rem 1rem; }
  .st-key-nav_top { display: block; margin-bottom: 1rem; }
}
@media (max-width: 640px) {
  .block-container { padding: 3.4rem .85rem 2rem .85rem; }
  .kpi-grid { grid-template-columns: 1fr; }
  .hero { padding: 1.35rem 1.25rem; border-radius: 16px; }
  .hero h1 { font-size: 1.48rem; }
  .verdict { padding: 1.25rem 1.25rem; }
  .verdict .big { font-size: 2rem; }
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


def _extract_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    names = ["Open", "High", "Low", "Close", "Volume"]
    if isinstance(df.columns, pd.MultiIndex):
        out = pd.DataFrame({
            col: pd.to_numeric(df[col].iloc[:, 0], errors="coerce")
            for col in names if col in df.columns.get_level_values(0)
        })
    else:
        out = df[[c for c in names if c in df.columns]].apply(pd.to_numeric, errors="coerce")
    out = out.dropna(subset=["Close"])
    out.index = pd.to_datetime(out.index).tz_localize(None).normalize()
    return out[~out.index.duplicated(keep="last")]


@st.cache_data(ttl=300, show_spinner="Mengambil data pasar terbaru...")
def fetch_latest_features(as_of_date_str: str):
    """
    Ambil IHSG (^JKSE) dan USD/IDR (IDR=X) sampai as_of_date_str, hitung 25 fitur
    dengan fungsi yang sama seperti notebook, dan kembalikan fitur hari bursa terakhir.
    Return: (features, obs_date_str, ihsg_close, fx_close, catatan, recent_close_series)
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
    df["fx_Close"] = fx_close.reindex(df.index).ffill().bfill()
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
    recent_ohlcv = df[["ihsg_Open", "ihsg_High", "ihsg_Low", "ihsg_Close", "ihsg_Volume"]].tail(45).copy()
    recent_ohlcv.columns = ["Open", "High", "Low", "Close", "Volume"]
    return (
        features,
        obs_date.strftime("%Y-%m-%d"),
        float(df["ihsg_Close"].iloc[-1]),
        float(df["fx_Close"].iloc[-1]),
        " ".join(notes),
        recent_ohlcv,
    )


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model...")
def load_model():
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_model.joblib")
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            "File best_model.joblib tidak ditemukan. Letakkan file model "
            "di folder yang sama dengan app.py."
        )
    return joblib.load(model_path)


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


def _confidence_label(p_up: float) -> str:
    margin = abs(p_up - 0.5)
    if margin < 0.04:
        return "Keyakinan Sangat Rendah (Mendekati Netral)"
    if margin < 0.10:
        return "Keyakinan Moderat"
    return "Keyakinan Tinggi"


def render_prediction_result(model, X: pd.DataFrame, obs_label: Optional[str] = None):
    pred = model.predict(X)[0]
    label = prediction_label(pred)
    is_up = label == "NAIK"
    cls = "up" if is_up else "down"
    arrow = "▲" if is_up else "▼"

    p_up = p_down = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        classes = list(model.classes_)
        p_up = float(probs[classes.index(1)]) if 1 in classes else None
        p_down = float(probs[classes.index(0)]) if 0 in classes else None

    sub = (
        f"Berdasarkan data penutupan <b class='mono'>{obs_label}</b> untuk hari bursa berikutnya."
        if obs_label else "Berdasarkan 25 fitur yang Anda masukkan."
    )
    badge = ""
    bar = ""
    if p_up is not None and p_down is not None:
        badge = f'<span class="conf-badge">{_confidence_label(p_up)}</span>'
        bar = (
            f'<div class="probbar"><div class="u" style="width:{p_up*100:.1f}%"></div>'
            f'<div class="d" style="width:{p_down*100:.1f}%"></div></div>'
            f'<div class="problegend"><span class="u mono">▲ Naik {p_up:.1%}</span>'
            f'<span class="d mono">▼ Turun {p_down:.1%}</span></div>'
        )
    st.markdown(
        f'<div class="verdict {cls}">'
        f'<div class="verdict-top"><div><p class="small">Prediksi Arah IHSG</p>'
        f'<p class="big">{arrow} {label}</p></div>{badge}</div>'
        f'<p class="sub">{sub}</p>{bar}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="disclaimer"><b>Catatan:</b> Ini adalah keluaran model <i>machine learning</i>, '
        'bukan saran investasi atau jaminan pergerakan IHSG. Pergerakan harian indeks sangat '
        'dipengaruhi sentimen eksternal; probabilitas di sekitar 50% menandakan sinyal netral.</div>',
        unsafe_allow_html=True,
    )


def hero(badge: str, title: str, text: str):
    st.markdown(
        f'<div class="hero"><span class="hero-badge">{badge}</span>'
        f'<h1>{title}</h1><p>{text}</p></div>',
        unsafe_allow_html=True,
    )


def _fmt_pct_pill(val: float, invert: bool = False) -> str:
    cls = "up" if (val >= 0 and not invert) or (val < 0 and invert) else "down"
    sign = "+" if val >= 0 else ""
    return f'<span class="pill {cls} mono">{sign}{val*100:.2f}%</span>'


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


def page_auto(model):
    hero(
        "IDX Composite • ^JKSE",
        "Prediksi Otomatis",
        "Ambil data pasar terbaru dari Yahoo Finance, hitung 25 indikator teknikal & makro, lalu prediksi arah IHSG di hari bursa berikutnya.",
    )

    today_jkt = datetime.now(ZoneInfo("Asia/Jakarta")).strftime("%Y-%m-%d")
    col_d, col_b = st.columns([3, 1])
    with col_d:
        target_obs_date = st.date_input(
            "Tanggal referensi observasi (WIB)",
            value=datetime.strptime(today_jkt, "%Y-%m-%d").date(),
        )
    with col_b:
        st.write("")
        st.write("")
        refresh_btn = st.button("🔄 Refresh Data", use_container_width=True)
    if refresh_btn:
        fetch_latest_features.clear()

    st.caption("Waktu ideal pengambilan data: setelah penutupan bursa pukul 16.15 WIB agar candlestick harian sudah final.")

    if target_obs_date is None:
        st.warning("Silakan pilih tanggal referensi observasi terlebih dahulu.")
        return

    try:
        auto_vals, actual_obs_date, ihsg_close, fx_close, note, recent_ohlcv = fetch_latest_features(
            target_obs_date.strftime("%Y-%m-%d")
        )
        day_name = HARI_ID[int(auto_vals["day_of_week"])]
        rsi_val = auto_vals["rsi14"]
        macd_lbl = auto_vals["macd_cross"].capitalize()
        macd_cls = "up" if auto_vals["macd_cross"] == "bullish" else "down"

        st.markdown(
            f'<div class="kpi-grid">'
            f'<div class="kpi-card"><p class="kpi-title">Data Observasi</p>'
            f'<p class="kpi-val mono">{actual_obs_date}</p>'
            f'<p class="kpi-sub"><span class="pill neu">{day_name}</span></p></div>'
            f'<div class="kpi-card"><p class="kpi-title">Penutupan IHSG</p>'
            f'<p class="kpi-val mono">{ihsg_close:,.2f}</p>'
            f'<p class="kpi-sub">{_fmt_pct_pill(auto_vals["ret_1d"])} <span>vs hari sblm</span></p></div>'
            f'<div class="kpi-card"><p class="kpi-title">Kurs USD/IDR</p>'
            f'<p class="kpi-val mono">Rp {fx_close:,.2f}</p>'
            f'<p class="kpi-sub">{_fmt_pct_pill(auto_vals["fx_ret_1d"], invert=True)} <span>lag 1h</span></p></div>'
            f'<div class="kpi-card"><p class="kpi-title">Momentum Utama</p>'
            f'<p class="kpi-val mono">RSI {rsi_val:.1f}</p>'
            f'<p class="kpi-sub"><span class="pill {macd_cls}">MACD {macd_lbl}</span></p></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        if note:
            st.info(note)

        # Grafik bergaya Stockbit (proporsional, tanpa celah libur, satu sumbu Y di kanan)
        bulan_id = ["", "Jan", "Feb", "Mar", "Apr", "Mei", "Jun",
                    "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
        chart_df = recent_ohlcv.copy()
        chart_df.index = pd.to_datetime(chart_df.index)
        chart_df.index.name = "Tanggal"
        chart_df = chart_df.reset_index()

        chart_df["TanggalKey"] = chart_df["Tanggal"].apply(
            lambda d: f"{d.day:02d} {bulan_id[d.month]} {d.year}"
        )

        chart_df["Open"] = chart_df["Open"].fillna(chart_df["Close"])
        chart_df["High"] = chart_df["High"].fillna(chart_df["Close"])
        chart_df["Low"] = chart_df["Low"].fillna(chart_df["Close"])
        chart_df["Volume"] = chart_df["Volume"].fillna(0)
        chart_df["MA20"] = chart_df["Close"].rolling(20, min_periods=1).mean()
        chart_df["Arah"] = np.where(chart_df["Close"] >= chart_df["Open"], "Naik", "Turun")

        # Pastikan candle doji (Open == Close) tetap terlihat sebagai garis tipis
        chart_df["BodyTop"] = np.maximum(chart_df["Open"], chart_df["Close"])
        chart_df["BodyBot"] = np.minimum(chart_df["Open"], chart_df["Close"])
        doji_mask = (chart_df["BodyTop"] - chart_df["BodyBot"]) < 0.05
        chart_df.loc[doji_mask, "BodyTop"] = chart_df.loc[doji_mask, "BodyBot"] + 0.05

        first_close = float(chart_df["Close"].iloc[0])
        last_row = chart_df.iloc[-1]
        last_close = float(last_row["Close"])
        diff_pts = last_close - first_close
        diff_pct = (diff_pts / first_close) * 100 if first_close else 0.0
        is_bull = diff_pts >= 0

        accent = "#10B981" if is_bull else "#EF4444"
        grad_top = "rgba(16, 185, 129, 0.26)" if is_bull else "rgba(239, 68, 68, 0.26)"
        grad_bot = "rgba(16, 185, 129, 0.01)" if is_bull else "rgba(239, 68, 68, 0.01)"
        chg_cls = "up" if is_bull else "down"
        chg_sign = "+" if is_bull else ""

        # Pilih ~6 label tanggal berjarak merata untuk sumbu X ordinal
        n_bars = len(chart_df)
        step = max(1, n_bars // 6)
        tick_vals = chart_df["TanggalKey"].iloc[::step].tolist()
        if chart_df["TanggalKey"].iloc[-1] not in tick_vals:
            tick_vals.append(chart_df["TanggalKey"].iloc[-1])

        hdr_col, mode_col = st.columns([3.4, 1])
        with hdr_col:
            st.markdown(
                f'<div class="sec-card" style="margin-bottom:.35rem;padding:.75rem 1rem;">'
                f'<div class="sec-head" style="margin-bottom:.25rem;">'
                f'<h4>IHSG • IDX Composite <span class="pill {chg_cls} mono" style="margin-left:.4rem;">'
                f'{chg_sign}{diff_pts:,.2f} ({chg_sign}{diff_pct:.2f}%)</span></h4>'
                f'<span class="mono">{n_bars} Hari Bursa</span>'
                f'</div>'
                f'<div class="mono" style="font-size:.78rem;color:var(--muted);display:flex;gap:.9rem;flex-wrap:wrap;">'
                f'<span>O <b style="color:var(--ink)">{last_row["Open"]:,.2f}</b></span>'
                f'<span>H <b style="color:var(--up)">{last_row["High"]:,.2f}</b></span>'
                f'<span>L <b style="color:var(--down)">{last_row["Low"]:,.2f}</b></span>'
                f'<span>C <b style="color:var(--ink)">{last_close:,.2f}</b></span>'
                f'<span>MA20 <b style="color:#F59E0B">{last_row["MA20"]:,.2f}</b></span>'
                f'</div></div>',
                unsafe_allow_html=True,
            )
        with mode_col:
            chart_mode = st.radio(
                "Tipe Grafik",
                ["Area", "Candle"],
                horizontal=True,
                label_visibility="collapsed",
                key="stockbit_chart_mode",
            )

        x_encoding = {
            "field": "TanggalKey",
            "type": "ordinal",
            "sort": None,
            "title": None,
            "axis": {
                "values": tick_vals,
                "labelExpr": "slice(datum.value, 0, 6)",
                "labelAngle": 0,
                "grid": False,
                "tickSize": 4,
            },
        }

        hover_sel = {
            "name": "hover",
            "select": {
                "type": "point",
                "encodings": ["x"],
                "nearest": True,
                "on": "mouseover",
                "clear": "mouseout",
            },
        }

        base_config = {
            "view": {"stroke": "#22304A", "strokeWidth": 1},
            "axis": {
                "gridColor": "#1B2740",
                "domainColor": "#22304A",
                "tickColor": "#22304A",
                "labelColor": "#94A3B8",
                "labelFont": "JetBrains Mono, monospace",
                "labelFontSize": 11,
            },
        }

        if chart_mode == "Area":
            low_p, high_p = float(chart_df["Close"].min()), float(chart_df["Close"].max())
            span = high_p - low_p
            pad = max(span * 0.16, high_p * 0.005, 1.0)
            y_min, y_max = low_p - pad, high_p + pad

            spec = {
                "height": 185,
                "autosize": {"type": "fit-x", "contains": "padding"},
                "background": "#111A2E",
                "padding": {"left": 8, "right": 6, "top": 10, "bottom": 6},
                "config": base_config,
                "layer": [
                    {
                        "mark": {
                            "type": "area",
                            "line": {"color": accent, "width": 2.2},
                            "color": {
                                "x1": 1, "y1": 1, "x2": 1, "y2": 0,
                                "gradient": "linear",
                                "stops": [
                                    {"offset": 0, "color": grad_bot},
                                    {"offset": 1, "color": grad_top},
                                ],
                            },
                        },
                        "encoding": {
                            "x": x_encoding,
                            "y": {
                                "field": "Close",
                                "type": "quantitative",
                                "title": None,
                                "scale": {"domain": [y_min, y_max], "zero": False},
                                "axis": {"orient": "right", "format": ",.0f", "tickCount": 4},
                            },
                        },
                    },
                    {
                        "data": {"values": [{"base": first_close}]},
                        "mark": {"type": "rule", "color": "#64748B", "strokeDash": [4, 4], "strokeWidth": 1.1},
                        "encoding": {
                            "y": {"field": "base", "type": "quantitative", "axis": None},
                        },
                    },
                    {
                        "data": {"values": [{"last": last_close}]},
                        "mark": {"type": "rule", "color": accent, "strokeDash": [2, 3], "strokeWidth": 1.1, "opacity": 0.75},
                        "encoding": {
                            "y": {"field": "last", "type": "quantitative", "axis": None},
                        },
                    },
                    {
                        "params": [hover_sel],
                        "mark": {"type": "rule", "color": "#94A3B8", "strokeDash": [3, 3], "strokeWidth": 1},
                        "encoding": {
                            "x": {"field": "TanggalKey", "type": "ordinal", "sort": None, "axis": None},
                            "opacity": {"condition": {"param": "hover", "empty": False, "value": 0.85}, "value": 0},
                            "tooltip": [
                                {"field": "TanggalKey", "type": "ordinal", "title": "Tanggal"},
                                {"field": "Close", "type": "quantitative", "title": "Close", "format": ",.2f"},
                                {"field": "Open", "type": "quantitative", "title": "Open", "format": ",.2f"},
                                {"field": "High", "type": "quantitative", "title": "High", "format": ",.2f"},
                                {"field": "Low", "type": "quantitative", "title": "Low", "format": ",.2f"},
                            ],
                        },
                    },
                    {
                        "mark": {"type": "point", "filled": True, "size": 70, "color": accent, "stroke": "#FFFFFF", "strokeWidth": 1.5},
                        "encoding": {
                            "x": {"field": "TanggalKey", "type": "ordinal", "sort": None, "axis": None},
                            "y": {"field": "Close", "type": "quantitative", "axis": None},
                            "opacity": {"condition": {"param": "hover", "empty": False, "value": 1}, "value": 0},
                        },
                    },
                ],
            }
        else:
            low_p, high_p = float(chart_df["Low"].min()), float(chart_df["High"].max())
            span = high_p - low_p
            pad_top = max(span * 0.12, high_p * 0.004, 1.0)
            pad_bot = max(span * 0.22, high_p * 0.007, 1.5)
            y_min, y_max = low_p - pad_bot, high_p + pad_top

            max_vol = float(chart_df["Volume"].max())
            vol_top = max_vol * 5.0 if max_vol > 0 else 1.0
            color_scale = {"domain": ["Naik", "Turun"], "range": ["#10B981", "#EF4444"]}

            spec = {
                "height": 205,
                "autosize": {"type": "fit-x", "contains": "padding"},
                "background": "#111A2E",
                "padding": {"left": 8, "right": 6, "top": 10, "bottom": 6},
                "resolve": {"scale": {"y": "independent"}},
                "config": base_config,
                "layer": [
                    {
                        "mark": {"type": "bar", "opacity": 0.24, "cornerRadiusTopLeft": 1, "cornerRadiusTopRight": 1},
                        "encoding": {
                            "x": {"field": "TanggalKey", "type": "ordinal", "sort": None, "axis": None},
                            "y": {
                                "field": "Volume",
                                "type": "quantitative",
                                "scale": {"domain": [0, vol_top]},
                                "axis": None,
                            },
                            "color": {"field": "Arah", "type": "nominal", "scale": color_scale, "legend": None},
                        },
                    },
                    {
                        "mark": {"type": "rule", "strokeWidth": 1.3},
                        "encoding": {
                            "x": x_encoding,
                            "y": {
                                "field": "Low",
                                "type": "quantitative",
                                "title": None,
                                "scale": {"domain": [y_min, y_max], "zero": False},
                                "axis": {"orient": "right", "format": ",.0f", "tickCount": 4},
                            },
                            "y2": {"field": "High"},
                            "color": {"field": "Arah", "type": "nominal", "scale": color_scale, "legend": None},
                        },
                    },
                    {
                        "mark": {"type": "bar", "cornerRadius": 1},
                        "encoding": {
                            "x": {
                                "field": "TanggalKey",
                                "type": "ordinal",
                                "sort": None,
                                "axis": None,
                                "scale": {"paddingInner": 0.32, "paddingOuter": 0.2},
                            },
                            "y": {
                                "field": "BodyBot",
                                "type": "quantitative",
                                "scale": {"domain": [y_min, y_max], "zero": False},
                                "axis": None,
                            },
                            "y2": {"field": "BodyTop"},
                            "color": {"field": "Arah", "type": "nominal", "scale": color_scale, "legend": None},
                        },
                    },
                    {
                        "mark": {"type": "line", "color": "#F59E0B", "strokeWidth": 1.5, "opacity": 0.9},
                        "encoding": {
                            "x": {"field": "TanggalKey", "type": "ordinal", "sort": None, "axis": None},
                            "y": {
                                "field": "MA20",
                                "type": "quantitative",
                                "scale": {"domain": [y_min, y_max], "zero": False},
                                "axis": None,
                            },
                        },
                    },
                    {
                        "data": {"values": [{"last": last_close}]},
                        "mark": {"type": "rule", "color": accent, "strokeDash": [2, 3], "strokeWidth": 1.1, "opacity": 0.75},
                        "encoding": {
                            "y": {
                                "field": "last",
                                "type": "quantitative",
                                "scale": {"domain": [y_min, y_max], "zero": False},
                                "axis": None,
                            },
                        },
                    },
                    {
                        "params": [hover_sel],
                        "mark": {"type": "rule", "color": "#94A3B8", "strokeDash": [3, 3], "strokeWidth": 1},
                        "encoding": {
                            "x": {"field": "TanggalKey", "type": "ordinal", "sort": None, "axis": None},
                            "opacity": {"condition": {"param": "hover", "empty": False, "value": 0.85}, "value": 0},
                            "tooltip": [
                                {"field": "TanggalKey", "type": "ordinal", "title": "Tanggal"},
                                {"field": "Open", "type": "quantitative", "title": "Open", "format": ",.2f"},
                                {"field": "High", "type": "quantitative", "title": "High", "format": ",.2f"},
                                {"field": "Low", "type": "quantitative", "title": "Low", "format": ",.2f"},
                                {"field": "Close", "type": "quantitative", "title": "Close", "format": ",.2f"},
                                {"field": "MA20", "type": "quantitative", "title": "MA20", "format": ",.2f"},
                                {"field": "Volume", "type": "quantitative", "title": "Volume", "format": ",.0f"},
                            ],
                        },
                    },
                ],
            }

        st.vega_lite_chart(chart_df, spec, use_container_width=True)

        row = pd.DataFrame([auto_vals], columns=FEATURE_COLUMNS)
        X = prepare_input(row)

        with st.expander("🔍 Lihat rincian 25 fitur terhitung", expanded=False):
            t1, t2 = st.tabs(["📊 Ringkasan per Kategori", "📋 Tabel Mentah (1×25)"])
            with t1:
                _render_feature_cards(auto_vals)
            with t2:
                st.dataframe(X, use_container_width=True)

        st.write("")
        if st.button("🔮 Prediksi Arah IHSG Hari Bursa Berikutnya", type="primary", use_container_width=True):
            render_prediction_result(model, X, obs_label=actual_obs_date)
    except Exception as e:
        st.error("Gagal mengambil atau memproses data otomatis: " + str(e))


def page_csv(model):
    hero(
        "Batch Inference • CSV",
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
            X = prepare_input(raw)
            st.success(f"Validasi berhasil: {len(X):,} baris siap diprediksi dengan 25 fitur lengkap.")

            with st.expander("Pratinjau 10 baris pertama", expanded=True):
                st.dataframe(X.head(10), use_container_width=True)

            if st.button("🔮 Jalankan Prediksi Batch CSV", type="primary", use_container_width=True):
                preds = model.predict(X)
                labels = [prediction_label(p) for p in preds]
                result = raw.copy()
                result["prediksi_arah_ihsg"] = labels

                n_total = len(labels)
                n_up = sum(1 for x in labels if x == "NAIK")
                n_down = n_total - n_up
                avg_up_str = "-"

                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(X)
                    classes = list(model.classes_)
                    if 1 in classes:
                        p_up_arr = probs[:, classes.index(1)]
                        result["probabilitas_naik"] = p_up_arr
                        avg_up_str = f"{float(np.mean(p_up_arr)):.1%}"
                    if 0 in classes:
                        result["probabilitas_turun"] = probs[:, classes.index(0)]

                st.markdown(
                    f'<div class="kpi-grid">'
                    f'<div class="kpi-card"><p class="kpi-title">Total Baris</p>'
                    f'<p class="kpi-val mono">{n_total:,}</p><p class="kpi-sub">Observasi</p></div>'
                    f'<div class="kpi-card"><p class="kpi-title">Prediksi Naik</p>'
                    f'<p class="kpi-val mono" style="color:var(--up) !important">{n_up:,}</p>'
                    f'<p class="kpi-sub"><span class="pill up mono">{n_up/n_total:.1%}</span></p></div>'
                    f'<div class="kpi-card"><p class="kpi-title">Prediksi Turun</p>'
                    f'<p class="kpi-val mono" style="color:var(--down) !important">{n_down:,}</p>'
                    f'<p class="kpi-sub"><span class="pill down mono">{n_down/n_total:.1%}</span></p></div>'
                    f'<div class="kpi-card"><p class="kpi-title">Rata-rata Prob. Naik</p>'
                    f'<p class="kpi-val mono">{avg_up_str}</p><p class="kpi-sub">Seluruh baris</p></div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                st.dataframe(result, use_container_width=True)
                st.download_button(
                    "⬇️ Unduh Hasil Prediksi (.csv)",
                    data=result.to_csv(index=False).encode("utf-8"),
                    file_name="hasil_prediksi_ihsg.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
        except Exception as e:
            st.error(str(e))


def page_manual(model):
    hero(
        "Simulasi Fitur • Manual",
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
            render_prediction_result(model, prepare_input(row))
        except Exception as e:
            st.error("Prediksi gagal: " + str(e))


def page_about():
    hero(
        "Dokumentasi & Metodologi",
        "Tentang Model",
        "Arsitektur pipeline machine learning, definisi target prediksi, serta rincian 25 fitur yang digunakan.",
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            '<div class="sec-card">'
            '<div class="sec-head"><h4>Arsitektur & Target</h4></div>'
            '<p style="font-size:.9rem;line-height:1.6;margin:0;">'
            '<b>Algoritma:</b> Random Forest dalam pipeline preprocessing '
            '(<i>Winsorizer</i> persentil 1%–99% & <i>One-Hot Encoding</i>).<br><br>'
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
            '<b>Paritas Fitur:</b> Fungsi <span class="mono">rsi()</span>, '
            '<span class="mono">build_features()</span>, dan <span class="mono">Winsorizer</span> '
            'disalin identik dari notebook training agar distribusi fitur tetap konsisten.'
            '</p></div>',
            unsafe_allow_html=True,
        )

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


PAGES = ["📈  Prediksi Otomatis", "📄  Upload CSV", "✍️  Input Manual", "ℹ️  Tentang Model"]


def _sync(src: str, dst: str):
    st.session_state[dst] = st.session_state[src]


def main():
    for k in ("nav_side", "nav_top"):
        if k not in st.session_state:
            st.session_state[k] = PAGES[0]

    now_jkt = datetime.now(ZoneInfo("Asia/Jakarta"))
    is_closed = now_jkt.weekday() >= 5 or (now_jkt.hour * 60 + now_jkt.minute) >= 16 * 60 + 15
    market_status = "Data Final" if is_closed else "Sesi Berjalan"

    with st.sidebar:
        st.markdown(
            '<div class="brand"><div class="logo">📈</div><div><b>IHSG Predictor</b>'
            '<small>Next-Day Direction</small></div></div>',
            unsafe_allow_html=True,
        )
        st.radio(
            "Menu", PAGES, key="nav_side", label_visibility="collapsed",
            on_change=_sync, args=("nav_side", "nav_top"),
        )
        st.divider()
        st.markdown(
            f'<div class="side-status">'
            f'<div class="row"><span class="lbl">Status Model</span><span class="dot-ok">● Aktif</span></div>'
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
        model = load_model()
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
        page_about()

    st.markdown(
        '<div class="foot">IHSG Direction Predictor • Hasil bergantung pada kualitas data dan kesesuaian preprocessing.</div>',
        unsafe_allow_html=True,
    )
    

if __name__ == "__main__":
    main()
