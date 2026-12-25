
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go

st.set_page_config(
    page_title="KJ AI Trader 5.0",
    page_icon="📈",
    layout="wide"
)

st.title("📈 KJ AI Trader 5.0")
st.caption("Educational Stock Scanner | Paper Analysis Only")

st.warning(
    "Data source: Yahoo Finance (unofficial). "
    "Data may be delayed, incomplete or unavailable. "
    "Signals are educational indicators, not guaranteed predictions."
)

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

INTERVALS = {
    "5m": ("5m", "30d"),
    "15m": ("15m", "60d"),
    "30m": ("30m", "60d"),
    "1D": ("1d", "2y")
}


@st.cache_data(ttl=180)
def get_data(symbol, interval):
    yf_interval, period = INTERVALS[interval]

    df = yf.download(
        symbol,
        period=period,
        interval=yf_interval,
        auto_adjust=True,
        progress=False,
        threads=False
    )

    if df is None or df.empty:
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    required = ["Open", "High", "Low", "Close", "Volume"]

    if not all(col in df.columns for col in required):
        return pd.DataFrame()

    df = df[required].copy()
    df = df.dropna(subset=["Close"])
    df = df[df["Close"] > 0]

    if df.empty:
        return pd.DataFrame()

    return df


def calculate_indicators(df):
    df = df.copy()

    close = df["Close"]
    volume = df["Volume"].fillna(0)

    df["EMA20"] = close.ewm(
        span=20, adjust=False
    ).mean()

    df["EMA50"] = close.ewm(
        span=50, adjust=False
    ).mean()

    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14, adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14, adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    df["RSI"] = 100 - (100 / (1 + rs))
    df["RSI"] = df["RSI"].fillna(50)

    typical = (
        df["High"] + df["Low"] + df["Close"]
    ) / 3

    # Session-based VWAP
    session = pd.Series(
        df.index.date, index=df.index
    )

    pv = typical * volume

    cumulative_pv = pv.groupby(session).cumsum()
    cumulative_volume = volume.groupby(session).cumsum()

    df["VWAP"] = (
        cumulative_pv /
        cumulative_volume.replace(0, np.nan)
    )

    df["VWAP"] = df["VWAP"].fillna(df["Close"])

    avg_volume = volume.rolling(20).mean()

    df["VolumeRatio"] = (
        volume / avg_volume.replace(0, np.nan)
    ).replace([np.inf, -np.inf], np.nan).fillna(0)

    return df.dropna(subset=["EMA20", "EMA50"])


def analyse(df):
    if len(df) < 55:
        return None

    row = df.iloc[-1]

    price = float(row["Close"])
    ema20 = float(row["EMA20"])
    ema50 = float(row["EMA50"])
    rsi = float(row["RSI"])
    vwap = float(row["VWAP"])
    volume_ratio = float(row["VolumeRatio"])

    score = 0
    reasons = []

    if ema20 > ema50:
        score += 35
        reasons.append("EMA20 above EMA50: bullish trend")
    else:
        reasons.append("EMA20 below EMA50: weak trend")

    if price > vwap:
        score += 25
        reasons.append("Price above session VWAP")
    else:
        reasons.append("Price below session VWAP")

    if 50 <= rsi <= 70:
        score += 20
        reasons.append("RSI in bullish zone")
    elif rsi > 70:
        score += 10
        reasons.append("RSI elevated")
    else:
        reasons.append("RSI below 50: weak momentum")

    if volume_ratio >= 1.5:
        score += 20
        reasons.append("Volume significantly above average")
    elif volume_ratio >= 1:
        score += 10
        reasons.append("Volume around or above average")
    else:
        reasons.append("Volume below average")

    # Conservative educational signal rules
    if score >= 70 and ema20 > ema50 and price > vwap:
        signal = "BUY"
    elif score <= 30 and ema20 < ema50 and price < vwap:
        signal = "SELL"
    else:
        signal = "WAIT"

    return {
        "Signal": signal,
        "Score": score,
        "Price": price,
        "RSI": rsi,
        "EMA20": ema20,
        "EMA50": ema50,
        "VWAP": vwap,
        "VolumeRatio": volume_ratio,
        "Reasons": reasons
    }


def backtest(df, cost_bps):
    data = df.copy()

    if len(data) < 55:
        return None

    # Long-only educational strategy
    entry = (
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

    position = []
    holding = False

    for i in range(len(data)):
        if not holding and entry.iloc[i]:
            holding = True
        elif holding and exit_signal.iloc[i]:
            holding = False

        position.append(1 if holding else 0)

    data["Position"] = position

    # Signal is acted upon on the next candle
    data["HeldPosition"] = (
        data["Position"].shift(1).fillna(0)
    )

    market_return = data["Close"].pct_change().fillna(0)

    turnover = data["HeldPosition"].diff().abs()
    turnover.iloc[0] = data["HeldPosition"].iloc[0]

    transaction_cost = turnover * (cost_bps / 10000)

    data["StrategyReturn"] = (
        data["HeldPosition"] * market_return
        - transaction_cost
    )

    data["Equity"] = (
        1 + data["StrategyReturn"]
    ).cumprod()

    data["BuyHold"] = (
        1 + market_return
    ).cumprod()

    completed = (
        data["StrategyReturn"][
            data["StrategyReturn"] != 0
        ]
    )

    # Round-trip trade statistics from position changes
    changes = data["HeldPosition"].diff().fillna(
        data["HeldPosition"].iloc[0]
    )

    trade_returns = []
    entry_price = None

    for i in range(len(data)):
        if changes.iloc[i] > 0:
            entry_price = float(data["Close"].iloc[i])

        elif changes.iloc[i] < 0 and entry_price is not None:
            exit_price = float(data["Close"].iloc[i])
            trade_returns.append(
                (exit_price / entry_price) - 1
                - (2 * cost_bps / 10000)
            )
            entry_price = None

    trades = pd.Series(trade_returns)

    wins = int((trades > 0).sum())
    total_trades = len(trades)

    win_rate = (
        wins / total_trades * 100
        if total_trades else 0
    )

    gross_profit = trades[trades > 0].sum()
    gross_loss = abs(trades[trades < 0].sum())

    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0:
        profit_factor = np.inf
    else:
        profit_factor = 0

    drawdown = (
        data["Equity"] /
        data["Equity"].cummax() - 1
    )

    strategy_return = (
        data["Equity"].iloc[-1] - 1
    ) * 100

    buy_hold_return = (
        data["BuyHold"].iloc[-1] - 1
    ) * 100

    return {
        "data": data,
        "strategy_return": strategy_return,
        "buy_hold_return": buy_hold_return,
        "trades": total_trades,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "max_drawdown": drawdown.min() * 100
    }


# Sidebar
st.sidebar.header("Scanner Settings")

selected_interval = st.sidebar.selectbox(
    "Time Interval",
    list(INTERVALS.keys()),
    index=0
)

selected_stock = st.sidebar.selectbox(
    "Select Stock",
    list(STOCKS.keys())
)

cost_bps = st.sidebar.slider(
    "Estimated cost per transaction (bps)",
    min_value=0,
    max_value=100,
    value=20
)

st.sidebar.caption(
    "Cost is a simplified assumption, not an actual broker fee calculation."
)

# Stock scanner
st.header("1. NSE Stock Scanner")

if st.button("🔄 Fetch Market Data", type="primary"):
    scanner_results = []

    progress = st.progress(0)
    status = st.empty()

    for i, (name, symbol) in enumerate(STOCKS.items()):
        status.write(f"Fetching {name}...")

        try:
            raw = get_data(symbol, selected_interval)

            if not raw.empty:
                df = calculate_indicators(raw)
                result = analyse(df)

                if result:
                    scanner_results.append({
                        "Stock": name,
                        "Signal": result["Signal"],
                        "Score": result["Score"],
                        "Price": round(result["Price"], 2),
                        "RSI": round(result["RSI"], 2),
                        "EMA20": round(result["EMA20"], 2),
                        "EMA50": round(result["EMA50"], 2),
                        "VWAP": round(result["VWAP"], 2),
                        "Volume Ratio": round(
                            result["VolumeRatio"], 2
                        )
                    })

        except Exception:
            pass

        progress.progress((i + 1) / len(STOCKS))

    st.session_state["scanner_results"] = scanner_results
    status.success("Scanner completed.")

if "scanner_results" in st.session_state:
    results = pd.DataFrame(
        st.session_state["scanner_results"]
    )

    if not results.empty:
        st.dataframe(
            results,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info(
            "No stock data received. Try again later."
        )


# Detailed stock analysis
st.header("2. Multi-Timeframe Stock Analysis")

st.write(f"Selected stock: **{selected_stock}**")

if st.button("🔍 Analyze Selected Stock"):
    all_results = []
    chart_data = {}

    for interval in INTERVALS:
        try:
            raw = get_data(
                STOCKS[selected_stock], interval
            )

            if raw.empty:
                continue

            df = calculate_indicators(raw)
            result = analyse(df)

            if result:
                all_results.append({
                    "Interval": interval,
                    "Signal": result["Signal"],
                    "Score": result["Score"],
                    "Price": round(result["Price"], 2),
                    "RSI": round(result["RSI"], 2),
                    "EMA20": round(result["EMA20"], 2),
                    "EMA50": round(result["EMA50"], 2),
                    "VWAP": round(result["VWAP"], 2)
                })

                chart_data[interval] = (df, result)

        except Exception:
            continue

    st.session_state["multi_results"] = all_results
    st.session_state["chart_data"] = chart_data

if "multi_results" in st.session_state:
    multi = pd.DataFrame(
        st.session_state["multi_results"]
    )

    if not multi.empty:
        st.subheader("Timeframe Comparison")

        st.dataframe(
            multi,
            use_container_width=True,
            hide_index=True
        )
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
        if "chart_data" in st.session_state:
            st.subheader("Selected Stock Indicators")

            for interval, (df, result) in st.session_state[
                "chart_data"
            ].items():

                with st.expander(
                    f"{interval} - {result['Signal']} "
                    f"({result['Score']}/100)",
                    expanded=(interval == selected_interval)
                ):
                    st.write("Analysis reasons:")

                    for reason in result["Reasons"]:
                        st.write("• " + reason)

                    fig = go.Figure()

                    fig.add_trace(go.Scatter(
                        x=df.index,
                        y=df["Close"],
                        name="Close"
                    ))

                    fig.add_trace(go.Scatter(
                        x=df.index,
                        y=df["EMA20"],
                        name="EMA20"
                    ))

                    fig.add_trace(go.Scatter(
                        x=df.index,
                        y=df["EMA50"],
                        name="EMA50"
                    ))

                    fig.add_trace(go.Scatter(
                        x=df.index,
                        y=df["VWAP"],
                        name="Session VWAP"
                    ))

                    fig.update_layout(
                        height=400,
                        xaxis_title="Date",
                        yaxis_title="Price",
                        legend_title="Indicators"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )
    else:
        st.info("No multi-timeframe data available.")


# Backtesting
st.header("3. Historical Backtesting")

if st.button("📊 Run Backtest"):
    raw = get_data(
        STOCKS[selected_stock],
        selected_interval
    )

    if raw.empty:
        st.error("Market data unavailable.")
    else:
        df = calculate_indicators(raw)

        result = backtest(df, cost_bps)

        if result is None:
            st.warning(
                "Not enough historical data for backtesting."
            )
        else:
            st.session_state["backtest_result"] = result

if "backtest_result" in st.session_state:
    bt = st.session_state["backtest_result"]

    c1, c2 = st.columns(2)

    c1.metric(
        "Strategy Return",
        f"{bt['strategy_return']:.2f}%"
    )

    c2.metric(
        "Buy & Hold Return",
        f"{bt['buy_hold_return']:.2f}%"
    )

    c3, c4 = st.columns(2)

    c3.metric(
        "Completed Trades",
        bt["trades"]
    )

    c4.metric(
        "Win Rate",
        f"{bt['win_rate']:.2f}%"
    )

    c5, c6 = st.columns(2)

    pf = bt["profit_factor"]

    c5.metric(
        "Profit Factor",
        "∞" if np.isinf(pf) else f"{pf:.2f}"
    )

    c6.metric(
        "Maximum Drawdown",
        f"{bt['max_drawdown']:.2f}%"
    )

    equity_fig = go.Figure()

    equity_fig.add_trace(go.Scatter(
        x=bt["data"].index,
        y=bt["data"]["Equity"],
        name="Strategy Equity"
    ))

    equity_fig.add_trace(go.Scatter(
        x=bt["data"].index,
        y=bt["data"]["BuyHold"],
        name="Buy & Hold"
    ))

    equity_fig.update_layout(
        title="Historical Equity Comparison",
        xaxis_title="Date",
        yaxis_title="Growth of 1 unit",
        height=450
    )

    st.plotly_chart(
        equity_fig,
        use_container_width=True
    )

    st.caption(
        "Backtest is a simplified historical simulation. "
        "It does not include all taxes, charges, liquidity effects, "
        "corporate actions or execution delays. "
        "Open positions at the end are not counted as completed trades."
    )

st.divider()

st.caption(
    "KJ AI Trader 5.0 | Educational paper analysis only | "
    "Signal scores are not probabilities of profit."
)
