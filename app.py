
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime

st.set_page_config(
    page_title="KJ AI Trader 3.0",
    page_icon="📈",
    layout="wide"
)

st.title("📈 KJ AI Trader 3.0")
st.caption("Free NSE Market Data | Educational Paper Trading")

st.warning(
    "Educational tool only. Yahoo Finance data may be delayed, "
    "incomplete or unavailable. Signals are not trading recommendations."
)

stocks = {
    "RELIANCE": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "INFY": "INFY.NS",
    "HDFCBANK": "HDFCBANK.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "SBIN": "SBIN.NS",
    "ITC": "ITC.NS",
    "TATAMOTORS": "TATAMOTORS.NS",
    "BHARTIARTL": "BHARTIARTL.NS",
    "LT": "LT.NS"
}

@st.cache_data(ttl=300)
def fetch_data(symbol, period, interval):
    ticker = yf.Ticker(symbol)
    data = ticker.history(
        period=period,
        interval=interval,
        auto_adjust=True
    )
    return data

def indicators(data):
    data = data.copy()

    data["EMA20"] = data["Close"].ewm(
        span=20, adjust=False
    ).mean()

    data["EMA50"] = data["Close"].ewm(
        span=50, adjust=False
    ).mean()

    delta = data["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14, adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14, adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    data["RSI"] = 100 - (100 / (1 + rs))
    data["RSI"] = data["RSI"].fillna(50)

    typical = (
        data["High"] + data["Low"] + data["Close"]
    ) / 3

    cumulative_volume = data["Volume"].cumsum()

    data["VWAP"] = (
        typical * data["Volume"]
    ).cumsum() / cumulative_volume.replace(0, np.nan)

    data["AvgVolume"] = data["Volume"].rolling(20).mean()

    data["VolumeRatio"] = (
        data["Volume"] / data["AvgVolume"].replace(0, np.nan)
    )

    return data

def analyse(row):
    bullish = (
        row["EMA20"] > row["EMA50"]
        and row["Close"] > row["VWAP"]
        and row["RSI"] > 50
    )

    bearish = (
        row["EMA20"] < row["EMA50"]
        and row["Close"] < row["VWAP"]
        and row["RSI"] < 50
    )

    if bullish:
        return "BULLISH", "EMA trend, VWAP and RSI are positive"

    if bearish:
        return "BEARISH", "EMA trend, VWAP and RSI are negative"

    return "WAIT", "Indicators are mixed or inconclusive"

st.subheader("⚙️ Market Scanner")

interval = st.selectbox(
    "Candle interval",
    ["5m", "15m", "30m", "1d"]
)

period = "5d" if interval in ["5m", "15m", "30m"] else "1y"

if interval == "30m":
    period = "60d"

if st.button("🔄 Scan NSE Stocks"):
    st.cache_data.clear()

@st.cache_data(ttl=300)
def scan_market(stock_items, selected_period, selected_interval):
    results = []

    for name, symbol in stock_items:
        try:
            raw = fetch_data(
                symbol, selected_period, selected_interval
            )

            if raw.empty or len(raw) < 50:
                continue

            data = indicators(raw)
            row = data.iloc[-1]

            signal, reason = analyse(row)

            results.append({
                "Stock": name,
                "Price": round(float(row["Close"]), 2),
                "EMA20": round(float(row["EMA20"]), 2),
                "EMA50": round(float(row["EMA50"]), 2),
                "RSI": round(float(row["RSI"]), 2),
                "VWAP": round(float(row["VWAP"]), 2),
                "Volume Ratio": round(float(row["VolumeRatio"]), 2)
                if pd.notna(row["VolumeRatio"]) else None,
                "Analysis": signal,
                "Reason": reason
            })

        except Exception:
            continue

    return results

if "scan_results" not in st.session_state:
    st.session_state.scan_results = []

if st.button("📊 Fetch Market Data"):
    with st.spinner("Fetching available market data..."):
        st.session_state.scan_results = scan_market(
            tuple(stocks.items()), period, interval
        )

if st.session_state.scan_results:
    result_df = pd.DataFrame(st.session_state.scan_results)

    st.subheader("📋 NSE Stock Results")
    st.dataframe(
        result_df,
        use_container_width=True,
        hide_index=True
    )
else:
    st.info("Tap Fetch Market Data to start scanning.")

st.divider()

st.subheader("🔍 Individual Stock Analysis")

selected_stock = st.selectbox(
    "Select NSE stock",
    list(stocks.keys())
)

if st.button("Analyse Selected Stock"):
    with st.spinner("Downloading stock data..."):
        try:
            raw = fetch_data(
                stocks[selected_stock], period, interval
            )

            if raw.empty or len(raw) < 50:
                st.error("Insufficient market data available.")
            else:
                data = indicators(raw)
                row = data.iloc[-1]

                signal, reason = analyse(row)

                st.metric(
                    "Latest available price",
                    f"₹{row['Close']:,.2f}"
                )

                a, b, c = st.columns(3)
                a.metric("RSI", f"{row['RSI']:.2f}")
                b.metric("EMA 20", f"₹{row['EMA20']:,.2f}")
                c.metric("EMA 50", f"₹{row['EMA50']:,.2f}")

                st.metric("VWAP", f"₹{row['VWAP']:,.2f}")

                if signal == "BULLISH":
                    st.success("Educational Analysis: BULLISH")
                elif signal == "BEARISH":
                    st.error("Educational Analysis: BEARISH")
                else:
                    st.info("Educational Analysis: WAIT")

                st.write("**Reason:**", reason)

                st.caption(
                    "Latest candle timestamp: "
                    + str(data.index[-1])
                )

                fig = go.Figure()

                fig.add_trace(go.Scatter(
                    x=data.index,
                    y=data["Close"],
                    name="Price"
                ))

                fig.add_trace(go.Scatter(
                    x=data.index,
                    y=data["EMA20"],
                    name="EMA 20"
                ))

                fig.add_trace(go.Scatter(
                    x=data.index,
                    y=data["EMA50"],
                    name="EMA 50"
                ))

                fig.add_trace(go.Scatter(
                    x=data.index,
                    y=data["VWAP"],
                    name="VWAP"
                ))

                fig.update_layout(
                    title=selected_stock + " Price Analysis",
                    height=450
                )

                st.plotly_chart(
                    fig, use_container_width=True
                )

        except Exception as error:
            st.error("Market data could not be fetched.")
            st.caption(str(error))

st.divider()

st.caption(
    "KJ AI Trader 3.0 | Free Data Learning Version | "
    + datetime.now().strftime("%d-%m-%Y %H:%M")
)
