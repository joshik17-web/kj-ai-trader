import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go

st.set_page_config(page_title="KJ AI Trader 11.26", page_icon="📈", layout="wide")
st.title("KJ AI Trader 11.26")
st.caption("Automated Market Data Research | Seven-Stock Scanner | Indicator Audit")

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
    df = yf.download(symbol, period=period, interval="1d",
                     auto_adjust=True, progress=False)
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
    d["EMA20"] = d["Close"].ewm(span=20, adjust=False).mean()
    d["EMA50"] = d["Close"].ewm(span=50, adjust=False).mean()
    d["EMA200"] = d["Close"].ewm(span=200, adjust=False).mean()

    delta = d["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    d["RSI"] = 100 - (100 / (1 + rs))
    d.loc[(loss == 0) & (gain > 0), "RSI"] = 100
    d.loc[(loss == 0) & (gain == 0), "RSI"] = 50

    tr = pd.concat([
        d["High"] - d["Low"],
        (d["High"] - d["Close"].shift()).abs(),
        (d["Low"] - d["Close"].shift()).abs()
    ], axis=1).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1/14, adjust=False).mean()
    d["VolumeAvg20"] = d["Volume"].rolling(20).mean()
    d["VolumeRatio"] = d["Volume"] / d["VolumeAvg20"].replace(0, np.nan)
    d["EMA50_Change"] = d["EMA50"] - d["EMA50"].shift(5)
    d["Above_EMA200"] = d["Close"] > d["EMA200"]
    d["EMA50_Above_EMA200"] = d["EMA50"] > d["EMA200"]
    d["EMA20_Above_EMA50"] = d["EMA20"] > d["EMA50"]
    return d.replace([np.inf, -np.inf], np.nan)

st.sidebar.header("Research Settings")
period = st.sidebar.selectbox("Historical period", ["1y", "2y", "5y", "10y"], index=3)
selected_stock = st.sidebar.selectbox("Select stock", list(STOCKS.keys()))
if st.sidebar.button("REFRESH MARKET DATA"):
    st.cache_data.clear()

@st.cache_data(ttl=1800)
def load_universe(period):
    result, errors = {}, {}
    for stock, symbol in STOCKS.items():
        try:
            data = load_data(symbol, period)
            if not data.empty:
                result[stock] = data
            else:
                errors[stock] = "Data unavailable"
        except Exception as exc:
            errors[stock] = str(exc)[:150]
    return result, errors

with st.spinner("Loading historical market data for seven stocks..."):
    universe, errors = load_universe(period)

if not universe:
    st.error("Market data unavailable. Please retry later.")
    st.stop()

st.success(f"Successfully loaded {len(universe)} of {len(STOCKS)} stocks.")

# Automated multi-stock research scanner
st.header("1. Seven-Stock Research Scanner")
st.caption("Automated condition audit. This classifies indicator alignment only; it does not issue trading instructions.")

scanner_rows = []
for stock, data in universe.items():
    if len(data) < 205:
        scanner_rows.append({
            "Stock": stock, "Latest Date": data.index[-1].date(),
            "Research State": "Insufficient history",
            "Trend Checks": "—", "Momentum": "—", "Volume": "—",
            "Conditions Met": "—", "Data Status": "Need 205+ sessions"
        })
        continue

    row = data.iloc[-1]
    checks = {
        "Close > EMA200": pd.notna(row["EMA200"]) and row["Close"] > row["EMA200"],
        "EMA50 > EMA200": pd.notna(row["EMA50"]) and row["EMA50"] > row["EMA200"],
        "EMA20 > EMA50": pd.notna(row["EMA20"]) and row["EMA20"] > row["EMA50"],
        "EMA50 rising": pd.notna(row["EMA50_Change"]) and row["EMA50_Change"] > 0,
        "RSI 48–68": pd.notna(row["RSI"]) and 48 <= row["RSI"] <= 68,
        "Volume ratio ≥ 0.70": pd.notna(row["VolumeRatio"]) and row["VolumeRatio"] >= 0.70,
    }
    trend_count = sum(bool(checks[k]) for k in [
        "Close > EMA200", "EMA50 > EMA200", "EMA20 > EMA50", "EMA50 rising"
    ])
    momentum_ok = bool(checks["RSI 48–68"])
    volume_ok = bool(checks["Volume ratio ≥ 0.70"])
    total = sum(bool(v) for v in checks.values())

    if trend_count == 4 and momentum_ok and volume_ok:
        state = "All research conditions aligned"
    elif trend_count >= 3:
        state = "Trend conditions mostly aligned"
    elif trend_count >= 2:
        state = "Mixed conditions"
    else:
        state = "Trend conditions weak"

    scanner_rows.append({
        "Stock": stock,
        "Latest Date": data.index[-1].date(),
        "Close ₹": round(float(row["Close"]), 2),
        "Research State": state,
        "Trend Checks": f"{trend_count}/4",
        "Momentum": "Pass" if momentum_ok else "Not met",
        "Volume": "Pass" if volume_ok else "Not met",
        "Conditions Met": f"{total}/6",
        "Data Status": "OK"
    })

scanner_df = pd.DataFrame(scanner_rows)
st.dataframe(scanner_df, use_container_width=True, hide_index=True)
st.download_button(
    "Download Research Scanner CSV",
    scanner_df.to_csv(index=False).encode("utf-8-sig"),
    file_name="KJ_research_scanner.csv",
    mime="text/csv"
)
with st.expander("Scanner rule definitions"):
    st.write("Trend checks: Close above EMA200, EMA50 above EMA200, EMA20 above EMA50, and EMA50 rising over five sessions.")
    st.write("Momentum check: RSI between 48 and 68. Volume check: current volume at least 0.70 times its 20-session average.")
    st.write("These states summarize historical indicator alignment only. They are not entry, exit, buy, or sell recommendations.")

# Universe overview
st.divider()
st.header("2. Stock Universe Overview")
overview = []
for stock, data in universe.items():
    if len(data) < 2:
        continue
    last, previous = data.iloc[-1], data.iloc[-2]
    overview.append({
        "Stock": stock, "Date": data.index[-1].date(),
        "Close ₹": round(float(last["Close"]), 2),
        "Daily Change %": round(float((last["Close"] / previous["Close"] - 1) * 100), 2),
        "EMA20 ₹": round(float(last["EMA20"]), 2) if pd.notna(last["EMA20"]) else np.nan,
        "EMA50 ₹": round(float(last["EMA50"]), 2) if pd.notna(last["EMA50"]) else np.nan,
        "EMA200 ₹": round(float(last["EMA200"]), 2) if pd.notna(last["EMA200"]) else np.nan,
        "RSI": round(float(last["RSI"]), 2) if pd.notna(last["RSI"]) else np.nan,
        "ATR ₹": round(float(last["ATR"]), 2) if pd.notna(last["ATR"]) else np.nan,
        "Volume Ratio": round(float(last["VolumeRatio"]), 2) if pd.notna(last["VolumeRatio"]) else np.nan,
    })
overview_df = pd.DataFrame(overview)
st.dataframe(overview_df, use_container_width=True, hide_index=True)

# Individual stock research
st.divider()
st.header("3. Individual Stock Analysis")
data = universe.get(selected_stock)
if data is None:
    st.warning("Selected stock data unavailable.")
    st.stop()
last = data.iloc[-1]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Latest Close", f"₹{last['Close']:.2f}")
c2.metric("RSI", f"{last['RSI']:.2f}" if pd.notna(last["RSI"]) else "N/A")
c3.metric("ATR", f"₹{last['ATR']:.2f}" if pd.notna(last["ATR"]) else "N/A")
c4.metric("Volume Ratio", f"{last['VolumeRatio']:.2f}" if pd.notna(last["VolumeRatio"]) else "N/A")

st.subheader("Price and Moving Averages")
fig = go.Figure()
fig.add_trace(go.Candlestick(
    x=data.index, open=data["Open"], high=data["High"],
    low=data["Low"], close=data["Close"], name="Daily Price"
))
for column in ["EMA20", "EMA50", "EMA200"]:
    fig.add_trace(go.Scatter(x=data.index, y=data[column], mode="lines", name=column))
fig.update_layout(height=550, xaxis_rangeslider_visible=False, yaxis_title="Price ₹")
st.plotly_chart(fig, use_container_width=True)

st.subheader("RSI History")
rsi_fig = go.Figure()
rsi_fig.add_trace(go.Scatter(x=data.index, y=data["RSI"], name="RSI"))
rsi_fig.add_hline(y=70, line_dash="dash")
rsi_fig.add_hline(y=30, line_dash="dash")
rsi_fig.update_layout(height=280)
st.plotly_chart(rsi_fig, use_container_width=True)

# Current condition audit
st.header("4. Current Indicator Condition Audit")
conditions = {
    "Close above EMA200": bool(last["Above_EMA200"]) if pd.notna(last["Above_EMA200"]) else False,
    "EMA50 above EMA200": bool(last["EMA50_Above_EMA200"]) if pd.notna(last["EMA50_Above_EMA200"]) else False,
    "EMA20 above EMA50": bool(last["EMA20_Above_EMA50"]) if pd.notna(last["EMA20_Above_EMA50"]) else False,
    "EMA50 rising over 5 sessions": bool(last["EMA50_Change"] > 0) if pd.notna(last["EMA50_Change"]) else False,
    "RSI between 48 and 68": bool(48 <= last["RSI"] <= 68) if pd.notna(last["RSI"]) else False,
    "Volume ratio above 0.70": bool(last["VolumeRatio"] >= 0.70) if pd.notna(last["VolumeRatio"]) else False,
}
audit = pd.DataFrame([
    {"Condition": name, "Result": "TRUE" if value else "FALSE"}
    for name, value in conditions.items()
])
st.dataframe(audit, use_container_width=True, hide_index=True)

# Historical indicator audit
st.header("5. Historical Indicator Audit")
audit_columns = [
    "Open", "High", "Low", "Close", "Volume", "EMA20", "EMA50",
    "EMA200", "RSI", "ATR", "VolumeRatio", "Above_EMA200",
    "EMA50_Above_EMA200", "EMA20_Above_EMA50", "EMA50_Change"
]
audit_history = data[audit_columns].copy()
audit_history.index.name = "Date"
st.dataframe(audit_history.tail(100), use_container_width=True)

# Data quality
st.header("6. Data Quality")
quality = []
for stock, frame in universe.items():
    quality.append({
        "Stock": stock, "Rows": len(frame),
        "First Date": frame.index.min().date(),
        "Last Date": frame.index.max().date(),
        "Missing Close": int(frame["Close"].isna().sum()),
        "Missing Volume": int(frame["Volume"].isna().sum()),
    })
st.dataframe(pd.DataFrame(quality), use_container_width=True, hide_index=True)

# Downloads
st.header("7. Download Research Data")
st.download_button(
    "Download Selected Stock Audit CSV",
    audit_history.to_csv().encode("utf-8-sig"),
    file_name=f"{selected_stock}_research_audit.csv",
    mime="text/csv", use_container_width=True
)
st.download_button(
    "Download Universe Overview CSV",
    overview_df.to_csv(index=False).encode("utf-8-sig"),
    file_name="KJ_11_26_universe_overview.csv",
    mime="text/csv", use_container_width=True
)

for stock, error in errors.items():
    st.warning(f"{stock}: {error}")

st.divider()
st.caption(
    "KJ AI Trader 11.26 | Historical market-data research. "
    "Indicator classifications describe historical price behaviour only "
    "and are not personalized trading recommendations."
)
