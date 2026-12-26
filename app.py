from __future__ import annotations

from datetime import date, timedelta
from typing import Dict

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf

BCB_SERIES = {
    "IPCA": 433,  # Monthly % change
    "CDI": 12,    # Daily % rate
}

AVAILABLE_ASSETS: Dict[str, str] = {
    "IBOVESPA": "^BVSP",
    "S&P 500": "^GSPC",
    "DAX": "^GDAXI",
    "NASDAQ": "^IXIC",
    "CDI": "CDI",  # Special key handled via BCB API
}

st.set_page_config(page_title="Deflation-Adjusted Index Calculator", layout="wide")


BCB_HEADERS = {
    "Accept": "application/json, text/plain, */*",
    "User-Agent": "Mozilla/5.0",
}


def _fetch_bcb_sgs_chunk(series_code: int, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    url = f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{series_code}/dados"
    params = {
        "formato": "json",
        "dataInicial": start.strftime("%d/%m/%Y"),
        "dataFinal": end.strftime("%d/%m/%Y"),
    }
    resp = requests.get(url, params=params, headers=BCB_HEADERS, timeout=20)
    resp.raise_for_status()
    rows = resp.json()
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["data", "valor"])


@st.cache_data(ttl=60 * 60 * 12, show_spinner=False)
def fetch_bcb_sgs(series_code: int, start_str: str, end_str: str) -> pd.Series:
    start = pd.to_datetime(start_str, format="%d/%m/%Y")
    end = pd.to_datetime(end_str, format="%d/%m/%Y")

    chunks = []
    cur_start = start
    while cur_start <= end:
        # Stay safely under BCB's 10-year window limit
        cur_end = min(cur_start + pd.DateOffset(years=9, months=11), end)
        chunk_df = _fetch_bcb_sgs_chunk(series_code, cur_start, cur_end)
        if not chunk_df.empty:
            chunks.append(chunk_df)
        cur_start = cur_end + pd.Timedelta(days=1)

    if not chunks:
        raise ValueError(f"No BCB SGS data returned for series {series_code}.")

    df = pd.concat(chunks, ignore_index=True)
    df["date"] = pd.to_datetime(df["data"], format="%d/%m/%Y")
    df["pct"] = pd.to_numeric(df["valor"], errors="coerce")
    df = (
        df.dropna(subset=["pct"])
        .drop_duplicates(subset=["date"], keep="last")
        .sort_values("date")
        .set_index("date")
    )
    return df["pct"] / 100.0


@st.cache_data(ttl=60 * 60 * 12, show_spinner=False)
def fetch_price_series(ticker: str, start_date: date, end_date: date) -> pd.Series:
    if ticker == "CDI":
        s_str = (start_date - timedelta(days=5)).strftime("%d/%m/%Y")
        e_str = end_date.strftime("%d/%m/%Y")
        daily_rates = fetch_bcb_sgs(BCB_SERIES["CDI"], s_str, e_str)
        factor = (1.0 + daily_rates).cumprod()
        return (factor / factor.iloc[0]) * 100.0

    df = yf.download(
        ticker,
        start=(start_date - timedelta(days=7)).strftime("%Y-%m-%d"),
        end=(end_date + timedelta(days=1)).strftime("%Y-%m-%d"),
        progress=False,
        auto_adjust=True,
    )
    if df.empty:
        raise ValueError(f"No data returned for {ticker}")

    close = df["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
    return close.dropna().sort_index()


@st.cache_data(ttl=60 * 60 * 12, show_spinner=False)
def fetch_deflator_monthly(deflator_name: str, start_date: date, end_date: date) -> pd.Series:
    s_str = (start_date - timedelta(days=45)).strftime("%d/%m/%Y")
    e_str = end_date.strftime("%d/%m/%Y")
    rates = fetch_bcb_sgs(BCB_SERIES[deflator_name], s_str, e_str)
    monthly = rates.copy()
    monthly.index = monthly.index.to_period("M").to_timestamp("M")
    monthly = monthly[~monthly.index.duplicated(keep="last")].sort_index()
    return (1.0 + monthly).cumprod()


def lookup_on_or_before(series: pd.Series, target: pd.Timestamp) -> float:
    eligible = series.loc[:target]
    return float(eligible.iloc[-1]) if not eligible.empty else float(series.iloc[0])


def compute_curves(
    price_series: pd.Series,
    def_monthly: pd.Series,
    purchase_dt: pd.Timestamp,
    end_dt: pd.Timestamp,
    initial_capital: float,
) -> tuple[dict, pd.Series, pd.Series]:
    start_px = lookup_on_or_before(price_series, purchase_dt)
    end_px = lookup_on_or_before(price_series, end_dt)

    def_start = lookup_on_or_before(def_monthly, purchase_dt.to_period("M").to_timestamp("M"))
    def_end = lookup_on_or_before(def_monthly, end_dt.to_period("M").to_timestamp("M"))

    nominal_ret = (end_px / start_px) - 1.0
    deflator_factor = def_end / def_start
    real_ret = ((1.0 + nominal_ret) / deflator_factor) - 1.0

    window = price_series.loc[purchase_dt:end_dt]
    if window.empty:
        window = pd.Series([start_px, end_px], index=[purchase_dt, end_dt])

    nom_curve = (window / start_px) * initial_capital
    daily_def = (
        def_monthly.reindex(window.index.union(def_monthly.index))
        .sort_index()
        .ffill()
        .reindex(window.index)
    )
    real_curve = nom_curve / (daily_def / def_start)

    metrics = {
        "Nominal End": round(initial_capital * (1.0 + nominal_ret), 2),
        "Nominal Gain (%)": round(nominal_ret * 100, 2),
        "Deflator Factor": round(deflator_factor, 4),
        "Real End": round(initial_capital * (1.0 + real_ret), 2),
        "Real Gain (%)": round(real_ret * 100, 2),
    }
    return metrics, nom_curve, real_curve


# --- UI Layout ---
st.title("Deflation-Adjusted Index Calculator")

with st.sidebar:
    st.header("Settings")
    selected_assets = st.multiselect(
        "Assets / Indexes to compare",
        options=list(AVAILABLE_ASSETS.keys()),
        default=["IBOVESPA", "CDI"],
    )
    deflator = st.selectbox("Deflator", options=["IPCA"])
    initial_capital = st.number_input("Initial investment", min_value=100.0, value=10_000.0, step=500.0)

    # Full date range that gets cached once
    cache_start = st.date_input("Data history start", value=date(2015, 1, 1))
    cache_end = st.date_input("End date", value=date.today())

if not selected_assets:
    st.warning("Select at least one asset in the sidebar.")
    st.stop()

if cache_start >= cache_end:
    st.error("History start date must be earlier than end date.")
    st.stop()

# Fetch once and cache
with st.spinner("Loading historical series..."):
    deflator_monthly = fetch_deflator_monthly(deflator, cache_start, cache_end)
    asset_data = {
        name: fetch_price_series(AVAILABLE_ASSETS[name], cache_start, cache_end)
        for name in selected_assets
    }

# Real-time purchase date slider (zero API calls when dragging!)
purchase_date = st.slider(
    "Purchase Date (drag to update in real time)",
    min_value=cache_start,
    max_value=cache_end - timedelta(days=1),
    value=max(cache_start, date(2021, 1, 4)),
    format="YYYY-MM-DD",
)

p_ts = pd.Timestamp(purchase_date)
e_ts = pd.Timestamp(cache_end)

summary_rows = []
fig_nom = go.Figure()
fig_real = go.Figure()

for name, series in asset_data.items():
    metrics, nom_curve, real_curve = compute_curves(
        series, deflator_monthly, p_ts, e_ts, initial_capital
    )
    summary_rows.append({"Asset": name, **metrics})
    fig_nom.add_trace(go.Scatter(x=nom_curve.index, y=nom_curve.values, mode="lines", name=name))
    fig_real.add_trace(go.Scatter(x=real_curve.index, y=real_curve.values, mode="lines", name=name))

df_summary = pd.DataFrame(summary_rows).sort_values("Real Gain (%)", ascending=False)

st.subheader(f"Performance from {purchase_date} to {cache_end}")
st.dataframe(df_summary, use_container_width=True, hide_index=True)

col1, col2 = st.columns(2)
with col1:
    fig_nom.update_layout(title="Nominal Value", yaxis_title="Value", hovermode="x unified", height=420)
    st.plotly_chart(fig_nom, use_container_width=True)

with col2:
    fig_real.update_layout(
        title=f"Real Value (Deflated by {deflator})",
        yaxis_title="Purchasing Power",
        hovermode="x unified",
        height=420,
    )
    st.plotly_chart(fig_real, use_container_width=True)
