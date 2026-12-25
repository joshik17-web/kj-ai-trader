import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go

st.set_page_config(
    page_title="KJ AI Trader 7.0",
    page_icon="📈",
    layout="wide"
)

st.title("📈 KJ AI Trader 7.0")
st.caption("Educational paper analysis only | Not investment advice | No live trading")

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
    "LT": "LT.NS",
}

INTERVALS = {
    "5 min": ("5m", "30d"),
    "15 min": ("15m", "60d"),
    "30 min": ("30m", "60d"),
    "1 Day": ("1d", "2y"),
}


@st.cache_data(ttl=180, show_spinner=False)
def get_data(symbol, interval, period):
    try:
        df = yf.download(
            symbol,
            period=period,
            interval=interval,
            auto_adjust=True,
            progress=False,
            threads=False
        )
        if df is None or df.empty:
            return pd.DataFrame()

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        needed = ["Open", "High", "Low", "Close", "Volume"]
        if not all(col in df.columns for col in needed):
            return pd.DataFrame()

        df = df[needed].copy()
        for col in needed:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["Open", "High", "Low", "Close"])
        return df
    except Exception:
        return pd.DataFrame()


def calculate_indicators(raw, intraday=True):
    df = raw.copy()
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
    volume = df["Volume"].fillna(0)

    if intraday:
        session_key = pd.Series(df.index.date, index=df.index)
        cum_pv = (typical * volume).groupby(session_key).cumsum()
        cum_vol = volume.groupby(session_key).cumsum().replace(0, np.nan)
        df["VWAP"] = cum_pv / cum_vol
    else:
        cum_pv = (typical * volume).cumsum()
        cum_vol = volume.cumsum().replace(0, np.nan)
        df["VWAP"] = cum_pv / cum_vol

    df["VWAP"] = df["VWAP"].fillna(df["Close"])
    df["VolumeAvg20"] = volume.rolling(20).mean()
    df["VolumeRatio"] = (
        volume / df["VolumeAvg20"].replace(0, np.nan)
    ).replace([np.inf, -np.inf], np.nan).fillna(0)
    return df.dropna(subset=["EMA20", "EMA50"])


def analyze(df):
    if df.empty:
        return {"Signal": "WAIT", "Score": 0, "Reasons": ["No data available"]}

    last = df.iloc[-1]
    score = 0
    reasons = []

    if last["EMA20"] > last["EMA50"]:
        score += 35
        reasons.append("EMA20 is above EMA50 (positive trend)")
    else:
        reasons.append("EMA20 is below EMA50 (weak trend)")

    if last["Close"] > last["VWAP"]:
        score += 25
        reasons.append("Price is above VWAP reference")
    else:
        reasons.append("Price is below VWAP reference")

    if 50 <= last["RSI"] <= 70:
        score += 20
        reasons.append("RSI is in the 50–70 positive zone")
    elif last["RSI"] > 70:
        score += 10
        reasons.append("RSI is above 70 (strong but stretched)")
    else:
        reasons.append("RSI is below 50")

    if last["VolumeRatio"] >= 1.5:
        score += 20
        reasons.append("Volume is at least 1.5 times its 20-bar average")
    elif last["VolumeRatio"] >= 1:
        score += 10
        reasons.append("Volume is at or above its 20-bar average")
    else:
        reasons.append("Volume is below its 20-bar average")

    if score >= 70 and last["EMA20"] > last["EMA50"] and last["Close"] > last["VWAP"]:
        signal = "BUY"
    elif score <= 30 and last["EMA20"] < last["EMA50"] and last["Close"] < last["VWAP"]:
        signal = "SELL"
    else:
        signal = "WAIT"

    return {
        "Signal": signal,
        "Score": int(score),
        "Reasons": reasons,
        "Price": float(last["Close"]),
        "RSI": float(last["RSI"]),
        "EMA20": float(last["EMA20"]),
        "EMA50": float(last["EMA50"]),
        "VWAP": float(last["VWAP"]),
        "VolumeRatio": float(last["VolumeRatio"]),
    }


def backtest(df, cost_bps):
    """
    Simplified close-to-close educational model.
    A signal calculated on one candle is applied to the following candle.
    Costs are charged on each entry/exit position change.
    """
    data = df.copy()
    if len(data) < 60:
        return None

    entry_signal = (
        (data["Close"] > data["EMA20"]) &
        (data["EMA20"] > data["EMA50"]) &
        (data["Close"] > data["VWAP"]) &
        (data["RSI"] >= 50) &
        (data["RSI"] <= 70)
    )
    exit_signal = (
        (data["Close"] < data["EMA20"]) |
        (data["RSI"] < 45)
    )

    desired = []
    holding = 0
    for i in range(len(data)):
        if holding == 0 and bool(entry_signal.iloc[i]):
            holding = 1
        elif holding == 1 and bool(exit_signal.iloc[i]):
            holding = 0
        desired.append(holding)

    data["SignalPosition"] = desired
    data["HeldPosition"] = data["SignalPosition"].shift(1).fillna(0)

    market_return = data["Close"].pct_change().replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0)

    turnover = data["HeldPosition"].diff().abs()
    turnover.iloc[0] = abs(data["HeldPosition"].iloc[0])
    costs = turnover * (float(cost_bps) / 10000.0)

    data["StrategyReturn"] = (
        data["HeldPosition"] * market_return - costs
    )
    data["Equity"] = (1 + data["StrategyReturn"]).cumprod()
    data["BuyHold"] = (1 + market_return).cumprod()

    trade_returns = []
    in_trade = False
    trade_equity = 1.0
    for i in range(len(data)):
        pos = int(data["HeldPosition"].iloc[i])
        if pos == 1:
            in_trade = True
            trade_equity *= (1 + float(data["StrategyReturn"].iloc[i]))
        elif in_trade:
            # Include the exit-row transaction cost in this completed trade.
            trade_equity *= (1 + float(data["StrategyReturn"].iloc[i]))
            trade_returns.append(trade_equity - 1)
            trade_equity = 1.0
            in_trade = False

    open_trades = 1 if in_trade else 0
    trades = pd.Series(trade_returns, dtype=float)
    wins = int((trades > 0).sum())
    total_trades = len(trades)
    win_rate = wins / total_trades * 100 if total_trades else 0.0

    gross_profit = float(trades[trades > 0].sum()) if total_trades else 0.0
    gross_loss = abs(float(trades[trades < 0].sum())) if total_trades else 0.0
    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0:
        profit_factor = np.inf
    else:
        profit_factor = 0.0

    drawdown = data["Equity"] / data["Equity"].cummax() - 1
    return {
        "data": data,
        "strategy_return": (float(data["Equity"].iloc[-1]) - 1) * 100,
        "buy_hold_return": (float(data["BuyHold"].iloc[-1]) - 1) * 100,
        "trades": total_trades,
        "open_trades": open_trades,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "max_drawdown": float(drawdown.min()) * 100,
    }


st.sidebar.header("Analysis Settings")
selected_stock = st.sidebar.selectbox("Select Stock", list(STOCKS.keys()))
selected_interval = st.sidebar.selectbox("Time Interval", list(INTERVALS.keys()), index=0)
cost_bps = st.sidebar.number_input(
    "Estimated cost per transaction (bps)",
    min_value=0,
    max_value=200,
    value=20,
    step=5,
    help="Simplified assumed cost per entry or exit, not an exact broker charge."
)

st.subheader("1. Selected Stock Analysis")
if st.button("Analyze Selected Stock", type="primary"):
    interval_code, period = INTERVALS[selected_interval]
    raw = get_data(STOCKS[selected_stock], interval_code, period)
    if raw.empty:
        st.error("Market data unavailable. Try again later; no signal can be inferred.")
    else:
        df = calculate_indicators(raw, intraday=(interval_code != "1d"))
        result = analyze(df)
        st.session_state["single_result"] = (selected_stock, selected_interval, result)

if "single_result" in st.session_state:
    stock_name, interval_name, result = st.session_state["single_result"]
    st.write(f"**{stock_name} — {interval_name}**")
    a, b, c = st.columns(3)
    a.metric("Signal", result["Signal"])
    b.metric("Signal Score", f'{result["Score"]}/100')
    c.metric("Price", f'₹{result.get("Price", 0):,.2f}')
    st.caption("Signal score is a rule-based indicator score, not a probability of profit.")
    with st.expander("Indicator details and reasons", expanded=True):
        st.write(f'RSI: {result.get("RSI", 0):.2f}')
        st.write(f'EMA20: ₹{result.get("EMA20", 0):,.2f}')
        st.write(f'EMA50: ₹{result.get("EMA50", 0):,.2f}')
        st.write(f'VWAP reference: ₹{result.get("VWAP", 0):,.2f}')
        st.write(f'Volume ratio: {result.get("VolumeRatio", 0):.2f}')
        for reason in result["Reasons"]:
            st.write("• " + reason)

st.divider()
st.subheader("2. Multi-Timeframe Analysis")
if st.button("Analyze All Timeframes"):
    rows = []
    chart_data = {}
    for interval_name, (interval_code, period) in INTERVALS.items():
        raw = get_data(STOCKS[selected_stock], interval_code, period)
        if raw.empty:
            rows.append({"Interval": interval_name, "Signal": "NO DATA", "Score": "-"})
            continue
        df = calculate_indicators(raw, intraday=(interval_code != "1d"))
        result = analyze(df)
        rows.append({
            "Interval": interval_name,
            "Signal": result["Signal"],
            "Score": result["Score"],
        })
        chart_data[interval_name] = (df, result)

    st.session_state["multi_rows"] = rows
    st.session_state["multi_chart_data"] = chart_data

if "multi_rows" in st.session_state:
    multi = pd.DataFrame(st.session_state["multi_rows"])
    st.dataframe(multi, use_container_width=True, hide_index=True)

    buy_count = int((multi["Signal"] == "BUY").sum())
    sell_count = int((multi["Signal"] == "SELL").sum())
    wait_count = int((multi["Signal"] == "WAIT").sum())

    st.subheader("Overall Multi-Timeframe Summary")
    c1, c2, c3 = st.columns(3)
    c1.metric("BUY", buy_count)
    c2.metric("SELL", sell_count)
    c3.metric("WAIT", wait_count)

    if buy_count >= 2 and buy_count > sell_count:
        overall = "BULLISH"
    elif sell_count >= 2 and sell_count > buy_count:
        overall = "BEARISH"
    else:
        overall = "MIXED"
    st.header("Overall Status: " + overall)

    if "multi_chart_data" in st.session_state:
        for interval_name, (df, result) in st.session_state["multi_chart_data"].items():
            with st.expander(f'{interval_name} — {result["Signal"]} ({result["Score"]}/100)'):
                for reason in result["Reasons"]:
                    st.write("• " + reason)
                fig = go.Figure()
                for column in ["Close", "EMA20", "EMA50", "VWAP"]:
                    fig.add_trace(go.Scatter(
                        x=df.index, y=df[column], name=column
                    ))
                fig.update_layout(height=380, xaxis_title="Date", yaxis_title="Price")
                st.plotly_chart(fig, use_container_width=True)

st.divider()
st.subheader("3. Historical Backtesting")
if st.button("Run Backtest"):
    interval_code, period = INTERVALS[selected_interval]
    raw = get_data(STOCKS[selected_stock], interval_code, period)
    if raw.empty:
        st.error("Market data unavailable.")
    else:
        df = calculate_indicators(raw, intraday=(interval_code != "1d"))
        result = backtest(df, cost_bps)
        if result is None:
            st.warning("Not enough historical data for backtesting.")
        else:
            st.session_state["backtest_result"] = result

if "backtest_result" in st.session_state:
    bt = st.session_state["backtest_result"]
    c1, c2 = st.columns(2)
    c1.metric("Strategy Return", f'{bt["strategy_return"]:.2f}%')
    c2.metric("Buy & Hold Return", f'{bt["buy_hold_return"]:.2f}%')

    c3, c4 = st.columns(2)
    c3.metric("Completed Trades", bt["trades"])
    c4.metric("Win Rate", f'{bt["win_rate"]:.2f}%')

    c5, c6 = st.columns(2)
    pf = bt["profit_factor"]
    c5.metric("Profit Factor", "∞" if np.isinf(pf) else f"{pf:.2f}")
    c6.metric("Maximum Drawdown", f'{bt["max_drawdown"]:.2f}%')
    st.metric("Open Trade at End", bt["open_trades"])

    equity_fig = go.Figure()
    equity_fig.add_trace(go.Scatter(
        x=bt["data"].index, y=bt["data"]["Equity"], name="Strategy Equity"
    ))
    equity_fig.add_trace(go.Scatter(
        x=bt["data"].index, y=bt["data"]["BuyHold"], name="Buy & Hold"
    ))
    equity_fig.update_layout(
        title="Historical Equity Comparison",
        xaxis_title="Date",
        yaxis_title="Growth of 1 unit",
        height=430
    )
    st.plotly_chart(equity_fig, use_container_width=True)

    st.caption(
        "Simplified educational backtest using next-bar position signals and "
        "close-to-close returns. Assumed transaction costs are applied on entry "
        "and exit. It does not model all taxes, charges, liquidity, slippage, "
        "corporate actions or real execution. Historical results do not predict "
        "future performance."
    )

st.divider()
st.caption(
    "KJ AI Trader 7.0 | Educational paper analysis only | "
    "Signal scores are not probabilities of profit."
)
