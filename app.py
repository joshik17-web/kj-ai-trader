
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import hashlib

st.set_page_config(
    page_title="KJ AI Trader 2.0",
    page_icon="📈",
    layout="wide"
)

st.title("📈 KJ AI Trader 2.0")
st.caption("Indian Market | Educational Intraday Paper Trading")

st.warning(
    "Educational simulator only. All prices and market data are fictional. "
    "Signals are not real trading recommendations."
)

# Virtual account
if "capital" not in st.session_state:
    st.session_state.capital = 25000.0

if "trades" not in st.session_state:
    st.session_state.trades = []

stocks = {
    "RELIANCE": 1481.13,
    "TCS": 3250.00,
    "INFY": 1650.00,
    "HDFCBANK": 920.00,
    "ICICIBANK": 1350.00,
    "SBIN": 850.00,
    "ITC": 410.00,
    "TATAMOTORS": 720.00,
    "BHARTIARTL": 1950.00,
    "LT": 3600.00
}

def make_data(symbol, base_price):
    seed = int(hashlib.md5(symbol.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)

    returns = rng.normal(0.0002, 0.009, 100)
    prices = base_price * np.exp(np.cumsum(returns))

    volume = rng.integers(100000, 800000, 100)

    return pd.DataFrame({
        "Close": prices,
        "Volume": volume
    })

def calculate_indicators(df):
    df = df.copy()

    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()

    delta = df["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1/14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))
    df["RSI"] = df["RSI"].fillna(50)

    df["AvgVolume"] = df["Volume"].rolling(20).mean()
    df["VolumeRatio"] = df["Volume"] / df["AvgVolume"]

    return df

def get_signal(row):
    if (
        row["EMA20"] > row["EMA50"]
        and 50 < row["RSI"] < 70
        and row["VolumeRatio"] > 1.05
    ):
        return "BUY", "Uptrend, positive RSI and stronger volume"

    if (
        row["EMA20"] < row["EMA50"]
        and row["RSI"] < 50
        and row["VolumeRatio"] > 1.05
    ):
        return "SELL", "Downtrend, weak RSI and stronger volume"

    return "WAIT", "Conditions are not sufficiently aligned"

# Scan all stocks
results = []
stock_data = {}

for symbol, base_price in stocks.items():
    data = make_data(symbol, base_price)
    data = calculate_indicators(data)
    stock_data[symbol] = data

    latest = data.iloc[-1]
    signal, reason = get_signal(latest)

    results.append({
        "Stock": symbol,
        "Sample Price": round(latest["Close"], 2),
        "EMA 20": round(latest["EMA20"], 2),
        "EMA 50": round(latest["EMA50"], 2),
        "RSI": round(latest["RSI"], 2),
        "Volume Ratio": round(latest["VolumeRatio"], 2),
        "Signal": signal,
        "Reason": reason
    })

scanner = pd.DataFrame(results)

st.subheader("💰 Virtual Account")

c1, c2 = st.columns(2)
c1.metric("Virtual Capital", f"₹{st.session_state.capital:,.2f}")
c2.metric("Practice Trades", len(st.session_state.trades))

st.divider()

st.subheader("📊 Intraday Stock Scanner")

signal_filter = st.selectbox(
    "Filter signals",
    ["ALL", "BUY", "SELL", "WAIT"]
)

if signal_filter != "ALL":
    display_data = scanner[scanner["Signal"] == signal_filter]
else:
    display_data = scanner

st.dataframe(display_data, use_container_width=True, hide_index=True)

st.caption("Indicator values are calculated from fictional sample prices.")

st.divider()

st.subheader("🔎 Individual Stock Analysis")

selected_stock = st.selectbox("Select stock", list(stocks.keys()))
df = stock_data[selected_stock]
latest = df.iloc[-1]

signal, reason = get_signal(latest)

a, b, c = st.columns(3)
a.metric("Sample Price", f"₹{latest['Close']:,.2f}")
b.metric("RSI", f"{latest['RSI']:.2f}")
c.metric("Volume Ratio", f"{latest['VolumeRatio']:.2f}")

if signal == "BUY":
    st.success("Educational Signal: BUY")
elif signal == "SELL":
    st.error("Educational Signal: SELL")
else:
    st.info("Educational Signal: WAIT")

st.write("**Analysis:**", reason)

fig = go.Figure()
fig.add_trace(go.Scatter(
    y=df["Close"],
    mode="lines",
    name="Sample Price"
))
fig.add_trace(go.Scatter(
    y=df["EMA20"],
    mode="lines",
    name="EMA 20"
))
fig.add_trace(go.Scatter(
    y=df["EMA50"],
    mode="lines",
    name="EMA 50"
))

fig.update_layout(
    title=f"{selected_stock} - Sample Price and EMA",
    xaxis_title="Sample Period",
    yaxis_title="Price (₹)",
    height=400
)

st.plotly_chart(fig, use_container_width=True)

st.divider()

st.subheader("🧪 Virtual Trade Practice")

quantity = st.number_input(
    "Virtual quantity",
    min_value=1,
    max_value=1000,
    value=1,
    step=1
)

order_value = float(latest["Close"]) * quantity
st.write(f"Practice order value: ₹{order_value:,.2f}")

if st.button("Record Virtual Practice Trade"):
    st.session_state.trades.append({
        "Stock": selected_stock,
        "Quantity": quantity,
        "Sample Price": round(float(latest["Close"]), 2),
        "Order Value": round(order_value, 2),
        "Signal at Entry": signal
    })
    st.success("Virtual practice trade recorded!")

if st.session_state.trades:
    st.subheader("📒 Practice Trade History")
    st.dataframe(
        pd.DataFrame(st.session_state.trades),
        use_container_width=True,
        hide_index=True
    )

st.divider()
st.caption("KJ AI Trader | Version 2.0 | Learning Simulator")
