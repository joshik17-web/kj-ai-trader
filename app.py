
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime

st.set_page_config(page_title="KJ AI Trader 4.0", layout="wide")

st.title("🚀 KJ AI Trader 4.0")
st.caption("Educational market scanner | Paper trading only")

st.info("Market data Yahoo Finance se aata hai. Data delayed ya incomplete ho sakta hai. Signals guaranteed nahi hain.")

STOCKS = {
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
    df = yf.Ticker(symbol).history(
        period=period,
        interval=interval,
        auto_adjust=True
    )
    if df.empty:
        return df
    return df.dropna(subset=["Close", "High", "Low", "Volume"])

def add_indicators(df):
    df = df.copy()

    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()

    delta = df["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, min_periods=14, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))
    df["RSI"] = df["RSI"].fillna(50)

    typical = (df["High"] + df["Low"] + df["Close"]) / 3
    volume = df["Volume"].replace(0, np.nan)
    df["VWAP"] = (typical * volume).cumsum() / volume.cumsum()

    df["Volume_Avg"] = df["Volume"].rolling(20).mean()
    df["Volume_Ratio"] = (
        df["Volume"] / df["Volume_Avg"].replace(0, np.nan)
    )

    return df.dropna(subset=["EMA50", "VWAP"])

def analyse_stock(df):
    if len(df) < 55:
        return None

    row = df.iloc[-1]
    bull = 0
    bear = 0
    reasons = []

    if row["EMA20"] > row["EMA50"]:
        bull += 25
        reasons.append("EMA20 above EMA50")
    else:
        bear += 25
        reasons.append("EMA20 below EMA50")

    if row["Close"] > row["VWAP"]:
        bull += 20
        reasons.append("Price above VWAP")
    else:
        bear += 20
        reasons.append("Price below VWAP")

    if 50 <= row["RSI"] <= 70:
        bull += 20
        reasons.append("RSI bullish zone")
    elif row["RSI"] < 45:
        bear += 20
        reasons.append("RSI weak zone")

    if row["Close"] > row["EMA20"]:
        bull += 20
        reasons.append("Price above EMA20")
    else:
        bear += 20
        reasons.append("Price below EMA20")

    if pd.notna(row["Volume_Ratio"]) and row["Volume_Ratio"] > 1.2:
        if bull > bear:
            bull += 15
        elif bear > bull:
            bear += 15
        reasons.append("Volume confirmation")

    if bull >= 65 and bull > bear:
        signal = "BUY"
        score = bull
    elif bear >= 65 and bear > bull:
        signal = "SELL"
        score = bear
    else:
        signal = "WAIT"
        score = max(bull, bear)

    return {
        "Signal": signal,
        "Score": min(int(score), 100),
        "Price": round(float(row["Close"]), 2),
        "RSI": round(float(row["RSI"]), 2),
        "EMA20": round(float(row["EMA20"]), 2),
        "EMA50": round(float(row["EMA50"]), 2),
        "VWAP": round(float(row["VWAP"]), 2),
        "Volume Ratio": round(float(row["Volume_Ratio"]), 2)
            if pd.notna(row["Volume_Ratio"]) else 0,
        "Reasons": reasons
    }

def backtest(df):
    data = df.copy()

    data["Entry"] = (
        (data["EMA20"] > data["EMA50"]) &
        (data["RSI"] > 50) &
        (data["Close"] > data["VWAP"])
    )

    data["Exit"] = (
        (data["EMA20"] < data["EMA50"]) |
        (data["RSI"] < 45)
    )

    position = []
    holding = 0

    for _, row in data.iterrows():
        if holding == 0 and row["Entry"]:
            holding = 1
        elif holding == 1 and row["Exit"]:
            holding = 0
        position.append(holding)

    data["Position"] = position

    # Next candle return use hota hai, taaki look-ahead bias kam ho.
    data["Strategy_Return"] = (
        data["Position"].shift(1).fillna(0) *
        data["Close"].pct_change().fillna(0)
    )

    data["Equity"] = (
        1 + data["Strategy_Return"]
    ).cumprod()

    data["BuyHold"] = (
        1 + data["Close"].pct_change().fillna(0)
    ).cumprod()

    completed_trades = (
        (data["Position"].diff() == 1).sum()
    )

    active_returns = data.loc[
        data["Position"].shift(1).fillna(0) == 1,
        "Strategy_Return"
    ]

    wins = (active_returns > 0).sum()
    win_rate = (
        wins / len(active_returns) * 100
        if len(active_returns) > 0 else 0
    )

    total_return = (data["Equity"].iloc[-1] - 1) * 100
    buy_hold_return = (data["BuyHold"].iloc[-1] - 1) * 100

    drawdown = (
        data["Equity"] / data["Equity"].cummax() - 1
    )
    max_drawdown = drawdown.min() * 100

    return data, {
        "Strategy Return": round(total_return, 2),
        "Buy & Hold Return": round(buy_hold_return, 2),
        "Entry Signals": int(completed_trades),
        "Positive Periods": round(win_rate, 2),
        "Max Drawdown": round(max_drawdown, 2)
    }

st.sidebar.header("⚙️ Scanner Settings")

interval = st.sidebar.selectbox(
    "Time Interval",
    ["5m", "15m", "30m", "1d"]
)

period = "1y" if interval == "1d" else (
    "60d" if interval == "30m" else "5d"
)

st.sidebar.caption("Data source: Yahoo Finance")

if "scan_results" not in st.session_state:
    st.session_state.scan_results = None

if st.button("🔄 Fetch Market Data", type="primary"):
    results = []

    progress = st.progress(0)
    status = st.empty()

    for i, (name, symbol) in enumerate(STOCKS.items()):
        status.write(f"Scanning {name}...")

        try:
            df = fetch_data(symbol, period, interval)

            if not df.empty:
                df = add_indicators(df)
                analysis = analyse_stock(df)

                if analysis:
                    results.append({
                        "Stock": name,
                        **{k: v for k, v in analysis.items()
                           if k != "Reasons"}
                    })
        except Exception:
            pass

        progress.progress((i + 1) / len(STOCKS))

    st.session_state.scan_results = pd.DataFrame(results)
    status.success("Scanning completed!")

if st.session_state.scan_results is not None:
    st.subheader("📊 NSE Stock Scanner")

    results = pd.DataFrame(st.session_state.scan_results)
    if results.empty:
        st.warning("Data available nahi hai. Thodi der baad try karein.")
    else:
        st.dataframe(results, use_container_width=True)

        st.caption("BUY / SELL / WAIT educational indicator signals hain.")

st.divider()
st.subheader("🔍 Analyze Selected Stock")

selected = st.selectbox("Select Stock", list(STOCKS.keys()))

if st.button("Analyze Selected Stock"):
    try:
        df = fetch_data(STOCKS[selected], period, interval)

        if df.empty:
            st.error("Market data available nahi hai.")
        else:
            df = add_indicators(df)
            analysis = analyse_stock(df)

            if analysis is None:
                st.warning("Analysis ke liye sufficient data nahi hai.")
            else:
                st.subheader(f"{selected} Analysis")

                c1, c2, c3 = st.columns(3)
                c1.metric("Signal", analysis["Signal"])
                c2.metric("Signal Score", f'{analysis["Score"]}/100')
                c3.metric("Price", f'₹{analysis["Price"]}')

                c4, c5, c6 = st.columns(3)
                c4.metric("RSI", analysis["RSI"])
                c5.metric("EMA20", analysis["EMA20"])
                c6.metric("EMA50", analysis["EMA50"])

                c7, c8 = st.columns(2)
                c7.metric("VWAP", analysis["VWAP"])
                c8.metric("Volume Ratio", analysis["Volume Ratio"])

                st.write("**Analysis Reasons:**")
                for reason in analysis["Reasons"]:
                    st.write("•", reason)

                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=df.index, y=df["Close"],
                    name="Price"
                ))
                fig.add_trace(go.Scatter(
                    x=df.index, y=df["EMA20"],
                    name="EMA20"
                ))
                fig.add_trace(go.Scatter(
                    x=df.index, y=df["EMA50"],
                    name="EMA50"
                ))
                fig.add_trace(go.Scatter(
                    x=df.index, y=df["VWAP"],
                    name="VWAP"
                ))

                fig.update_layout(
                    title=f"{selected} Price & Indicators",
                    xaxis_title="Date",
                    yaxis_title="Price",
                    height=500
                )
                st.plotly_chart(fig, use_container_width=True)

                st.divider()
                st.subheader("🧪 Historical Backtesting")
                st.caption(
                    "Illustrative long-only strategy. "
                    "Transaction costs, slippage and taxes are not included. "
                    "Past results do not predict future performance."
                )

                test_data, metrics = backtest(df)

                a, b, c = st.columns(3)
                a.metric("Strategy Return", f'{metrics["Strategy Return"]}%')
                b.metric("Buy & Hold", f'{metrics["Buy & Hold Return"]}%')
                c.metric("Entry Signals", metrics["Entry Signals"])

                d, e = st.columns(2)
                d.metric("Positive Periods", f'{metrics["Positive Periods"]}%')
                e.metric("Maximum Drawdown", f'{metrics["Max Drawdown"]}%')

                chart = go.Figure()
                chart.add_trace(go.Scatter(
                    x=test_data.index,
                    y=test_data["Equity"],
                    name="Strategy"
                ))
                chart.add_trace(go.Scatter(
                    x=test_data.index,
                    y=test_data["BuyHold"],
                    name="Buy & Hold"
                ))
                chart.update_layout(
                    title="Historical Growth of ₹1 (before costs)",
                    height=400
                )
                st.plotly_chart(chart, use_container_width=True)

    except Exception as error:
        st.error(f"Analysis error: {error}")

st.divider()
st.caption(
    "KJ AI Trader 4.0 | Educational paper-trading project | "
    "No real trades are executed."
)
st.caption(f"Last app update: {datetime.now().strftime('%d-%m-%Y %H:%M')}")
