
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from datetime import date

st.set_page_config(
    page_title="KJ AI Trader 11.25",
    page_icon="📈",
    layout="wide"
)

st.title("KJ AI Trader 11.25")
st.caption("Market Data Research | Indicator Analysis | Historical Audit")

STOCKS = {
    "RELIANCE": "RELIANCE.NS",
    "LT": "LT.NS",
    "HDFCBANK": "HDFCBANK.NS",
    "SBIN": "SBIN.NS",
    "TCS": "TCS.NS",
    "BHARTIARTL": "BHARTIARTL.NS",
    "SUNPHARMA": "SUNPHARMA.NS",
}

@st.cache_data(ttl=1800)
def load_data(symbol, period):
    df = yf.download(
        symbol,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False
    )

    if df.empty:
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    required = ["Open", "High", "Low", "Close", "Volume"]

    if not all(c in df.columns for c in required):
        return pd.DataFrame()

    df = df[required].copy()

    for c in required:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df.dropna(subset=["Open", "High", "Low", "Close"], inplace=True)
    df = df[~df.index.duplicated(keep="last")].sort_index()

    return calculate_indicators(df)


def calculate_indicators(df):
    d = df.copy()

    d["EMA20"] = d["Close"].ewm(
        span=20, adjust=False
    ).mean()

    d["EMA50"] = d["Close"].ewm(
        span=50, adjust=False
    ).mean()

    d["EMA200"] = d["Close"].ewm(
        span=200, adjust=False
    ).mean()

    delta = d["Close"].diff()

    gain = delta.clip(lower=0).ewm(
        alpha=1/14, adjust=False
    ).mean()

    loss = (-delta.clip(upper=0)).ewm(
        alpha=1/14, adjust=False
    ).mean()

    rs = gain / loss.replace(0, np.nan)

    d["RSI"] = 100 - (100 / (1 + rs))

    d.loc[(loss == 0) & (gain > 0), "RSI"] = 100
    d.loc[(loss == 0) & (gain == 0), "RSI"] = 50

    tr = pd.concat([
        d["High"] - d["Low"],
        (d["High"] - d["Close"].shift()).abs(),
        (d["Low"] - d["Close"].shift()).abs()
    ], axis=1).max(axis=1)

    d["ATR"] = tr.ewm(
        alpha=1/14, adjust=False
    ).mean()

    d["VolumeAvg20"] = d["Volume"].rolling(20).mean()

    d["VolumeRatio"] = (
        d["Volume"] / d["VolumeAvg20"].replace(0, np.nan)
    )

    d["EMA50_Change"] = d["EMA50"] - d["EMA50"].shift(5)

    d["Above_EMA200"] = d["Close"] > d["EMA200"]
    d["EMA50_Above_EMA200"] = d["EMA50"] > d["EMA200"]
    d["EMA20_Above_EMA50"] = d["EMA20"] > d["EMA50"]

    return d.replace([np.inf, -np.inf], np.nan)


st.sidebar.header("Research Settings")

period = st.sidebar.selectbox(
    "Historical period",
    ["1y", "2y", "5y", "10y"],
    index=3
)

selected_stock = st.sidebar.selectbox(
    "Select stock",
    list(STOCKS.keys())
)

if st.sidebar.button("REFRESH MARKET DATA"):
    st.cache_data.clear()

@st.cache_data(ttl=1800)
def load_universe(period):
    result = {}
    errors = {}

    for stock, symbol in STOCKS.items():
        try:
            df = load_data(symbol, period)
            if not df.empty:
                result[stock] = df
            else:
                errors[stock] = "Data unavailable"
        except Exception as e:
            errors[stock] = str(e)[:150]

    return result, errors


with st.spinner("Loading historical market data..."):
    universe, errors = load_universe(period)

if not universe:
    st.error("Market data unavailable. Please retry.")
    st.stop()

st.success(
    f"Successfully loaded {len(universe)} of {len(STOCKS)} stocks."
)

# Universe overview
st.header("1. Stock Universe Overview")

overview = []

for stock, df in universe.items():
    last = df.iloc[-1]
    previous = df.iloc[-2]

    overview.append({
        "Stock": stock,
        "Date": df.index[-1].date(),
        "Close ₹": round(last["Close"], 2),
        "Daily Change %": round(
            (last["Close"] / previous["Close"] - 1) * 100, 2
        ),
        "EMA20 ₹": round(last["EMA20"], 2),
        "EMA50 ₹": round(last["EMA50"], 2),
        "EMA200 ₹": round(last["EMA200"], 2),
        "RSI": round(last["RSI"], 2),
        "ATR ₹": round(last["ATR"], 2),
        "Volume Ratio": round(last["VolumeRatio"], 2),
    })

overview_df = pd.DataFrame(overview)
st.dataframe(overview_df, use_container_width=True, hide_index=True)

# Individual stock research
st.divider()
st.header("2. Individual Stock Analysis")

df = universe.get(selected_stock)

if df is None:
    st.warning("Selected stock data unavailable.")
    st.stop()

last = df.iloc[-1]

c1, c2, c3, c4 = st.columns(4)

c1.metric("Latest Close", f"₹{last['Close']:.2f}")
c2.metric("RSI", f"{last['RSI']:.2f}")
c3.metric("ATR", f"₹{last['ATR']:.2f}")
c4.metric("Volume Ratio", f"{last['VolumeRatio']:.2f}")

st.subheader("Price and Moving Averages")

fig = go.Figure()

fig.add_trace(go.Candlestick(
    x=df.index,
    open=df["Open"],
    high=df["High"],
    low=df["Low"],
    close=df["Close"],
    name="Daily Price"
))

for column in ["EMA20", "EMA50", "EMA200"]:
    fig.add_trace(go.Scatter(
        x=df.index,
        y=df[column],
        mode="lines",
        name=column
    ))

fig.update_layout(
    height=550,
    xaxis_rangeslider_visible=False,
    yaxis_title="Price ₹"
)

st.plotly_chart(fig, use_container_width=True)

st.subheader("RSI History")

rsi_fig = go.Figure()

rsi_fig.add_trace(go.Scatter(
    x=df.index,
    y=df["RSI"],
    name="RSI"
))

rsi_fig.add_hline(y=70, line_dash="dash")
rsi_fig.add_hline(y=30, line_dash="dash")

rsi_fig.update_layout(height=280)

st.plotly_chart(rsi_fig, use_container_width=True)

# Indicator condition audit
st.header("3. Indicator Condition Audit")

conditions = {
    "Close above EMA200": last["Above_EMA200"],
    "EMA50 above EMA200": last["EMA50_Above_EMA200"],
    "EMA20 above EMA50": last["EMA20_Above_EMA50"],
    "EMA50 rising over 5 sessions": last["EMA50_Change"] > 0,
    "RSI between 48 and 68": 48 <= last["RSI"] <= 68,
    "Volume ratio above 0.70": last["VolumeRatio"] >= 0.70,
}

audit = pd.DataFrame([
    {
        "Condition": name,
        "Result": "TRUE" if bool(value) else "FALSE"
    }
    for name, value in conditions.items()
])

st.dataframe(audit, use_container_width=True, hide_index=True)

# Historical indicator audit
st.header("4. Historical Indicator Audit")

audit_history = df[
    [
        "Open", "High", "Low", "Close", "Volume",
        "EMA20", "EMA50", "EMA200",
        "RSI", "ATR", "VolumeRatio",
        "Above_EMA200",
        "EMA50_Above_EMA200",
        "EMA20_Above_EMA50",
        "EMA50_Change"
    ]
].copy()

audit_history.index.name = "Date"

st.dataframe(
    audit_history.tail(100),
    use_container_width=True
)

# Data quality
st.header("5. Data Quality")

quality = []

for stock, data in universe.items():
    quality.append({
        "Stock": stock,
        "Rows": len(data),
        "First Date": data.index.min().date(),
        "Last Date": data.index.max().date(),
        "Missing Close": int(data["Close"].isna().sum()),
        "Missing Volume": int(data["Volume"].isna().sum()),
    })

st.dataframe(
    pd.DataFrame(quality),
    use_container_width=True,
    hide_index=True
)

# Downloads
st.header("6. Download Research Data")

csv = audit_history.to_csv().encode("utf-8-sig")

st.download_button(
    "Download Selected Stock Audit CSV",
    csv,
    file_name=f"{selected_stock}_research_audit.csv",
    mime="text/csv",
    use_container_width=True
)

st.download_button(
    "Download Universe Overview CSV",
    overview_df.to_csv(index=False).encode("utf-8-sig"),
    file_name="KJ_11_25_universe_overview.csv",
    mime="text/csv",
    use_container_width=True
)

for stock, error in errors.items():
    st.warning(f"{stock}: {error}")

st.divider()

st.caption(
    "KJ AI Trader 11.25 | Historical market-data research only. "
    "Indicators describe historical price behaviour and are not "
    "personalized trading recommendations."
)
