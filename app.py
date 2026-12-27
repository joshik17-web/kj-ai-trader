import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.express as px
from datetime import date

st.set_page_config(page_title="KJ AI Trader 12.2", layout="wide")
st.title("KJ AI Trader | Version 12.2")
st.caption("Historical market-data audit and descriptive analytics. No trading signals or order instructions.")

STOCKS = {
    "RELIANCE.NS": "RELIANCE",
    "LT.NS": "LT",
    "SBIN.NS": "SBIN",
    "TCS.NS": "TCS",
    "BHARTIARTL.NS": "BHARTIARTL",
    "SUNPHARMA.NS": "SUNPHARMA",
    "HDFCBANK.NS": "HDFCBANK",
}

with st.sidebar:
    st.header("Data settings")
    period = st.selectbox("Historical period", ["2y", "5y", "10y"], index=2)
    start_date = st.date_input("Start date (optional)", value=date(2016, 1, 1))
    use_date_filter = st.checkbox("Use selected start date", value=False)
    run = st.button("Run 12.2 data audit", type="primary", use_container_width=True)

st.info(
    "12.2 focuses on validating historical daily OHLCV data and descriptive statistics. "
    "It does not generate BUY/SELL signals, rank stocks, or simulate trades."
)

@st.cache_data(ttl=3600, show_spinner=False)
def load_data(ticker, hist_period):
    df = yf.download(
        ticker, period=hist_period, interval="1d",
        auto_adjust=True, progress=False, threads=False
    )
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    needed = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in df.columns for c in needed):
        return pd.DataFrame()
    df = df[needed].copy()
    for c in needed:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df

def audit_data(raw, label):
    if raw.empty:
        return None, {"Stock": label, "Rows": 0, "Missing rows": 0,
                      "Duplicate dates": 0, "Invalid OHLC rows": 0,
                      "Zero-volume rows": 0, "Status": "No data"}
    d = raw.copy()
    missing = int(d.isna().any(axis=1).sum())
    duplicates = int(d.index.duplicated(keep="last").sum())
    valid_ohlc = (
        (d["High"] >= d[["Open", "Close", "Low"]].max(axis=1)) &
        (d["Low"] <= d[["Open", "Close", "High"]].min(axis=1)) &
        (d[["Open", "High", "Low", "Close"]] > 0).all(axis=1) &
        (d["Volume"] >= 0)
    )
    invalid = int((~valid_ohlc.fillna(False)).sum())
    zero_volume = int((d["Volume"] == 0).sum())
    clean = d.dropna().copy()
    clean = clean.loc[valid_ohlc.reindex(clean.index).fillna(False)]
    clean["Daily Change %"] = clean["Close"].pct_change() * 100
    clean["Range %"] = (clean["High"] - clean["Low"]) / clean["Close"] * 100
    clean["Rolling Volatility 20D %"] = (
        clean["Daily Change %"].rolling(20).std() * np.sqrt(252)
    )
    clean["Drawdown from High %"] = (
        clean["Close"] / clean["Close"].cummax() - 1
    ) * 100
    clean["Year"] = clean.index.year
    clean["Month"] = clean.index.to_period("M").astype(str)

    changes = clean["Daily Change %"].dropna()
    start_close = float(clean["Close"].iloc[0]) if len(clean) else np.nan
    end_close = float(clean["Close"].iloc[-1]) if len(clean) else np.nan
    total_return = ((end_close / start_close) - 1) * 100 if len(clean) > 1 else np.nan
    years = (clean.index[-1] - clean.index[0]).days / 365.25 if len(clean) > 1 else np.nan
    cagr = ((end_close / start_close) ** (1 / years) - 1) * 100 if years and years > 0 and start_close > 0 else np.nan

    stats = {
        "Stock": label,
        "Rows": len(d),
        "Clean rows": len(clean),
        "Missing rows": missing,
        "Duplicate dates": duplicates,
        "Invalid OHLC rows": invalid,
        "Zero-volume rows": zero_volume,
        "First date": clean.index.min().date() if len(clean) else None,
        "Last date": clean.index.max().date() if len(clean) else None,
        "Period return %": round(total_return, 2) if pd.notna(total_return) else np.nan,
        "Annualized return %": round(cagr, 2) if pd.notna(cagr) else np.nan,
        "Daily volatility %": round(float(changes.std()), 3) if len(changes) else np.nan,
        "Worst daily change %": round(float(changes.min()), 2) if len(changes) else np.nan,
        "Best daily change %": round(float(changes.max()), 2) if len(changes) else np.nan,
        "Maximum close-to-close drawdown %": round(float(clean["Drawdown from High %"].min()), 2) if len(clean) else np.nan,
        "Status": "Review" if missing or duplicates or invalid else "Basic checks passed",
    }
    return clean, stats

if run:
    clean_data, audit_rows = {}, []
    with st.spinner("Downloading and checking historical data..."):
        for ticker, label in STOCKS.items():
            raw = load_data(ticker, period)
            if raw.empty:
                audit_rows.append({"Stock": label, "Rows": 0, "Missing rows": 0,
                                   "Duplicate dates": 0, "Invalid OHLC rows": 0,
                                   "Zero-volume rows": 0, "Status": "No data"})
                continue
            if use_date_filter:
                raw = raw.loc[pd.to_datetime(start_date):]
            clean, stats = audit_data(raw, label)
            audit_rows.append(stats)
            if clean is not None and not clean.empty:
                clean_data[label] = clean

    st.session_state["v122_audit"] = pd.DataFrame(audit_rows)
    st.session_state["v122_data"] = clean_data

if "v122_audit" not in st.session_state:
    st.write("Choose the period in the sidebar and tap **Run 12.2 data audit**.")
else:
    audit = st.session_state["v122_audit"]
    data = st.session_state["v122_data"]

    st.subheader("1. Data integrity audit")
    st.dataframe(audit, use_container_width=True, hide_index=True)
    st.download_button(
        "Download data audit CSV",
        audit.to_csv(index=False).encode("utf-8-sig"),
        "kj_ai_trader_12_2_data_audit.csv",
        "text/csv"
    )

    if data:
        st.subheader("2. Descriptive price history")
        stock = st.selectbox("Select stock", list(data.keys()))
        d = data[stock]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Clean daily rows", f"{len(d):,}")
        c2.metric("Latest adjusted close", f"₹{d['Close'].iloc[-1]:,.2f}")
        c3.metric("Period change", f"{((d['Close'].iloc[-1] / d['Close'].iloc[0])-1)*100:.2f}%")
        c4.metric("Max drawdown", f"{d['Drawdown from High %'].min():.2f}%")

        fig = px.line(d, x=d.index, y="Close", title=f"{stock} — adjusted daily close")
        fig.update_layout(xaxis_title="Date", yaxis_title="Adjusted price (₹)")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("3. Annual descriptive statistics")
        annual = d.groupby("Year").agg(
            First_Close=("Close", "first"),
            Last_Close=("Close", "last"),
            Average_Daily_Range=("Range %", "mean"),
            Daily_Volatility=("Daily Change %", "std"),
            Observations=("Close", "count"),
        ).reset_index()
        annual["Calendar Year Change %"] = (
            annual["Last_Close"] / annual["First_Close"] - 1
        ) * 100
        annual["Daily Volatility %"] = annual["Daily_Volatility"]
        annual = annual.drop(columns=["Daily_Volatility"])
        st.dataframe(annual.round(2), use_container_width=True, hide_index=True)
        st.download_button(
            "Download selected stock history CSV",
            d.to_csv(index=True).encode("utf-8-sig"),
            f"{stock.lower()}_12_2_clean_history.csv",
            "text/csv"
        )

        st.subheader("4. Cross-stock descriptive comparison")
        comparison = audit[[
            "Stock", "Clean rows", "Period return %", "Annualized return %",
            "Daily volatility %", "Maximum close-to-close drawdown %", "Status"
        ]].copy()
        st.dataframe(comparison, use_container_width=True, hide_index=True)

        st.subheader("5. Daily return distribution")
        ret = d[["Daily Change %"]].dropna().reset_index()
        ret.columns = ["Date", "Daily Change %"]
        hist = px.histogram(
            ret, x="Daily Change %", nbins=50,
            title=f"{stock} — distribution of daily percentage changes"
        )
        st.plotly_chart(hist, use_container_width=True)

    st.caption(
        "Data source: Yahoo Finance via yfinance. Adjusted daily OHLCV may be revised "
        "or unavailable. Descriptive historical statistics are not forecasts. "
        "This dashboard does not validate a trading strategy or model broker execution."
    )
