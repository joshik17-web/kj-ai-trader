
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go

st.set_page_config(
    page_title="KJ AI Trader 8.0",
    page_icon="📈",
    layout="wide"
)

st.title("📈 KJ AI Trader 8.0")
st.caption("Advanced Educational Stock Scanner | Paper Analysis Only")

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
    "1 Day": ("1d", "5y"),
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

        cols = ["Open", "High", "Low", "Close", "Volume"]

        if not all(c in df.columns for c in cols):
            return pd.DataFrame()

        df = df[cols].copy()

        for c in cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")

        return df.dropna(subset=cols)

    except Exception:
        return pd.DataFrame()


def calculate_indicators(raw):
    df = raw.copy()

    df["EMA20"] = df["Close"].ewm(
        span=20, adjust=False
    ).mean()

    df["EMA50"] = df["Close"].ewm(
        span=50, adjust=False
    ).mean()

    delta = df["Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14, min_periods=14, adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14, min_periods=14, adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    df["RSI"] = (
        100 - (100 / (1 + rs))
    ).fillna(50)

    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - df["Close"].shift()).abs(),
        (df["Low"] - df["Close"].shift()).abs()
    ], axis=1).max(axis=1)

    df["ATR"] = tr.ewm(
        alpha=1/14, adjust=False
    ).mean()

    typical = (
        df["High"] + df["Low"] + df["Close"]
    ) / 3

    volume = df["Volume"].fillna(0)

    if isinstance(df.index, pd.DatetimeIndex):
        session = pd.Series(df.index.date, index=df.index)
        pv = (typical * volume).groupby(session).cumsum()
        vol = volume.groupby(session).cumsum().replace(0, np.nan)
        df["VWAP"] = pv / vol
    else:
        df["VWAP"] = (
            (typical * volume).cumsum()
            / volume.cumsum().replace(0, np.nan)
        )

    df["VWAP"] = df["VWAP"].fillna(df["Close"])

    df["VolumeAvg20"] = volume.rolling(20).mean()

    df["VolumeRatio"] = (
        volume / df["VolumeAvg20"].replace(0, np.nan)
    ).replace([np.inf, -np.inf], np.nan).fillna(0)

    return df.dropna(
        subset=["EMA20", "EMA50", "ATR"]
    )


def analyze(df):
    if df.empty:
        return {"Signal": "WAIT", "Score": 0}

    last = df.iloc[-1]
    score = 0
    reasons = []

    if last["EMA20"] > last["EMA50"]:
        score += 35
        reasons.append("Positive EMA trend")

    if last["Close"] > last["VWAP"]:
        score += 25
        reasons.append("Price above VWAP")

    if 50 <= last["RSI"] <= 70:
        score += 20
        reasons.append("Positive RSI zone")

    if last["VolumeRatio"] >= 1.5:
        score += 20
        reasons.append("Strong volume")
    elif last["VolumeRatio"] >= 1:
        score += 10
        reasons.append("Above average volume")

    if (
        score >= 70
        and last["EMA20"] > last["EMA50"]
        and last["Close"] > last["VWAP"]
    ):
        signal = "BUY"
    elif (
        score <= 30
        and last["EMA20"] < last["EMA50"]
        and last["Close"] < last["VWAP"]
    ):
        signal = "SELL"
    else:
        signal = "WAIT"

    return {
        "Signal": signal,
        "Score": score,
        "Price": float(last["Close"]),
        "RSI": float(last["RSI"]),
        "EMA20": float(last["EMA20"]),
        "EMA50": float(last["EMA50"]),
        "VWAP": float(last["VWAP"]),
        "VolumeRatio": float(last["VolumeRatio"]),
        "Reasons": reasons
    }


def backtest(
    df,
    cost_bps=20,
    slippage_bps=5,
    stop_pct=2.0,
    target_pct=4.0,
    trailing_pct=1.5
):
    """
    Long-only educational backtest.

    Signals use completed previous candles.
    Entries/exits use the following candle's open.
    Stop and target use intrabar High/Low.
    If both are hit in one candle, stop is assumed first.
    """

    if len(df) < 60:
        return None

    data = df.copy()

    entry_signal = (
        (data["Close"] > data["EMA20"]) &
        (data["EMA20"] > data["EMA50"]) &
        (data["Close"] > data["VWAP"]) &
        (data["RSI"] >= 50) &
        (data["RSI"] <= 70) &
        (data["VolumeRatio"] >= 1)
    )

    exit_signal = (
        (data["Close"] < data["EMA20"]) |
        (data["RSI"] < 45)
    )

    fee = cost_bps / 10000
    slip = slippage_bps / 10000

    equity = 1.0
    peak = 1.0
    equity_values = []
    trade_log = []

    position = False
    entry_price = 0.0
    entry_date = None
    entry_equity = 1.0
    stop = 0.0
    target = 0.0
    highest_close = 0.0
    pending_exit = False

    for i in range(1, len(data)):

        row = data.iloc[i]
        previous = data.iloc[i - 1]

        if position:

            exit_price = None
            exit_reason = None

            if pending_exit:
                exit_price = float(row["Open"])
                exit_reason = "EMA/RSI Exit"

            elif row["Open"] <= stop:
                exit_price = float(row["Open"])
                exit_reason = "Stop Loss Gap"

            elif row["Open"] >= target:
                exit_price = float(row["Open"])
                exit_reason = "Target Gap"

            elif row["Low"] <= stop:
                exit_price = stop
                exit_reason = "Stop Loss"

            elif row["High"] >= target:
                exit_price = target
                exit_reason = "Target"

            if exit_price is not None:

                actual_exit = exit_price * (1 - slip)

                trade_return = (
                    actual_exit / entry_price
                ) * (1 - fee) ** 2 - 1

                equity = entry_equity * (1 + trade_return)

                trade_log.append({
                    "Entry Date": entry_date,
                    "Exit Date": data.index[i],
                    "Entry Price": entry_price,
                    "Exit Price": actual_exit,
                    "Return %": trade_return * 100,
                    "Result": "WIN" if trade_return > 0 else "LOSS",
                    "Exit Reason": exit_reason
                })

                position = False
                pending_exit = False

            else:
                highest_close = max(
                    highest_close,
                    float(row["Close"])
                )

                trailing_stop = (
                    highest_close * (1 - trailing_pct / 100)
                )

                stop = max(stop, trailing_stop)

                # Mark-to-market equity, including entry cost.
                equity = (
                    entry_equity
                    * (float(row["Close"]) / entry_price)
                    * (1 - fee)
                )

                pending_exit = bool(
                    exit_signal.iloc[i]
                )

        if not position and bool(entry_signal.iloc[i - 1]):

            raw_entry = float(row["Open"])
            entry_price = raw_entry * (1 + slip)

            entry_date = data.index[i]
            entry_equity = equity

            stop = entry_price * (1 - stop_pct / 100)
            target = entry_price * (1 + target_pct / 100)

            highest_close = entry_price
            position = True

            # Entry transaction cost.
            equity = entry_equity * (1 - fee)

            # Check whether entry-day range hits stop or target.
            if row["Low"] <= stop:
                exit_price = stop
                exit_reason = "Stop Loss"

            elif row["High"] >= target:
                exit_price = target
                exit_reason = "Target"

            else:
                exit_price = None

            if exit_price is not None:

                actual_exit = exit_price * (1 - slip)

                trade_return = (
                    actual_exit / entry_price
                ) * (1 - fee) ** 2 - 1

                equity = entry_equity * (1 + trade_return)

                trade_log.append({
                    "Entry Date": entry_date,
                    "Exit Date": data.index[i],
                    "Entry Price": entry_price,
                    "Exit Price": actual_exit,
                    "Return %": trade_return * 100,
                    "Result": "WIN" if trade_return > 0 else "LOSS",
                    "Exit Reason": exit_reason
                })

                position = False

        peak = max(peak, equity)
        equity_values.append(equity)

    # Mark the final open position to market.
    if position:
        final_close = float(data["Close"].iloc[-1])

        equity = (
            entry_equity
            * (final_close / entry_price)
            * (1 - fee)
        )

        peak = max(peak, equity)

    peak = 1.0
    drawdowns = []

    for value in equity_values:
        peak = max(peak, value)
        drawdowns.append(value / peak - 1)

    trades = pd.DataFrame(trade_log)

    if len(trades):
        wins = trades[trades["Return %"] > 0]
        losses = trades[trades["Return %"] <= 0]

        gross_profit = wins["Return %"].sum()
        gross_loss = abs(losses["Return %"].sum())

        profit_factor = (
            gross_profit / gross_loss
            if gross_loss > 0
            else (np.inf if gross_profit > 0 else 0)
        )

        win_rate = len(wins) / len(trades) * 100
        avg_trade = trades["Return %"].mean()

    else:
        profit_factor = 0
        win_rate = 0
        avg_trade = 0

    buy_hold = (
        data["Close"].iloc[-1] /
        data["Close"].iloc[0] - 1
    ) * 100

    return {
        "equity": equity,
        "strategy_return": (equity - 1) * 100,
        "buy_hold_return": buy_hold,
        "trades": len(trades),
        "open_trade": position,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "max_drawdown": min(drawdowns, default=0) * 100,
        "avg_trade": avg_trade,
        "trade_log": trades,
        "equity_curve": equity_values,
        "dates": data.index[1:]
    }


# SIDEBAR

st.sidebar.header("Trading Settings")

selected_stock = st.sidebar.selectbox(
    "Select Stock", list(STOCKS.keys())
)

selected_interval = st.sidebar.selectbox(
    "Time Interval", list(INTERVALS.keys())
)

st.sidebar.subheader("Backtesting Parameters")

cost_bps = st.sidebar.number_input(
    "Transaction Cost (bps)",
    0, 200, 20, 5
)

slippage_bps = st.sidebar.number_input(
    "Slippage (bps)",
    0, 100, 5, 5
)

stop_pct = st.sidebar.slider(
    "Stop Loss %",
    0.5, 10.0, 2.0, 0.5
)

target_pct = st.sidebar.slider(
    "Target %",
    1.0, 20.0, 4.0, 0.5
)

trailing_pct = st.sidebar.slider(
    "Trailing Stop %",
    0.5, 10.0, 1.5, 0.5
)


# DATA LOADING

interval_code, period = INTERVALS[selected_interval]

@st.cache_data(ttl=180, show_spinner=False)
def load_analysis(symbol, interval, period):
    raw = get_data(symbol, interval, period)
    if raw.empty:
        return pd.DataFrame()
    return calculate_indicators(raw)


# SECTION 1

st.subheader("1. Selected Stock Analysis")

if st.button("Analyze Selected Stock", type="primary"):

    with st.spinner("Analyzing market data..."):
        df = load_analysis(
            STOCKS[selected_stock],
            interval_code,
            period
        )

    if df.empty:
        st.error("Market data unavailable.")

    else:
        result = analyze(df)

        st.session_state["single_result"] = (
            selected_stock,
            selected_interval,
            result
        )

if "single_result" in st.session_state:

    stock, interval, result = st.session_state["single_result"]

    st.write(f"**{stock} — {interval}**")

    a, b, c = st.columns(3)

    a.metric("Signal", result["Signal"])
    b.metric("Score", f'{result["Score"]}/100')
    c.metric("Price", f'₹{result["Price"]:,.2f}')

    st.caption("Score is not a probability of profit.")

    with st.expander("Indicator Details", expanded=True):

        st.write(f'RSI: {result["RSI"]:.2f}')
        st.write(f'EMA20: ₹{result["EMA20"]:,.2f}')
        st.write(f'EMA50: ₹{result["EMA50"]:,.2f}')
        st.write(f'VWAP: ₹{result["VWAP"]:,.2f}')
        st.write(f'Volume Ratio: {result["VolumeRatio"]:.2f}')

        for reason in result["Reasons"]:
            st.write("• " + reason)


# SECTION 2

st.divider()
st.subheader("2. Automatic Stock Scanner")

if st.button("Scan All 10 Stocks"):

    results = []

    progress = st.progress(0)

    for i, (name, symbol) in enumerate(STOCKS.items()):

        df = load_analysis(symbol, interval_code, period)

        if not df.empty:

            result = analyze(df)

            results.append({
                "Stock": name,
                "Signal": result["Signal"],
                "Score": result["Score"],
                "Price": round(result["Price"], 2),
                "RSI": round(result["RSI"], 2)
            })

        else:

            results.append({
                "Stock": name,
                "Signal": "NO DATA",
                "Score": 0,
                "Price": 0,
                "RSI": 0
            })

        progress.progress((i + 1) / len(STOCKS))

    st.session_state["scanner_results"] = pd.DataFrame(results)

if "scanner_results" in st.session_state:

    scan = st.session_state["scanner_results"]

    st.dataframe(
        scan,
        use_container_width=True,
        hide_index=True
    )

    st.write(
        "BUY:", int((scan["Signal"] == "BUY").sum()),
        "| SELL:", int((scan["Signal"] == "SELL").sum()),
        "| WAIT:", int((scan["Signal"] == "WAIT").sum())
    )


# SECTION 3

st.divider()
st.subheader("3. Multi-Timeframe Analysis")

if st.button("Analyze All Timeframes"):

    rows = []

    for name, (code, days) in INTERVALS.items():

        df = load_analysis(
            STOCKS[selected_stock],
            code,
            days
        )

        if df.empty:

            rows.append({
                "Interval": name,
                "Signal": "NO DATA",
                "Score": 0
            })

        else:

            result = analyze(df)

            rows.append({
                "Interval": name,
                "Signal": result["Signal"],
                "Score": result["Score"]
            })

    st.session_state["multi_results"] = pd.DataFrame(rows)

if "multi_results" in st.session_state:

    st.dataframe(
        st.session_state["multi_results"],
        use_container_width=True,
        hide_index=True
    )


# SECTION 4

st.divider()
st.subheader("4. Advanced Historical Backtesting")

if st.button("Run Advanced Backtest", type="primary"):

    df = load_analysis(
        STOCKS[selected_stock],
        interval_code,
        period
    )

    if df.empty:

        st.error("Market data unavailable.")

    else:

        result = backtest(
            df,
            cost_bps,
            slippage_bps,
            stop_pct,
            target_pct,
            trailing_pct
        )

        if result is None:

            st.warning("Not enough historical data.")

        else:

            st.session_state["advanced_backtest"] = result

if "advanced_backtest" in st.session_state:

    bt = st.session_state["advanced_backtest"]

    st.subheader("Performance Dashboard")

    a, b = st.columns(2)

    a.metric(
        "Strategy Return",
        f'{bt["strategy_return"]:.2f}%'
    )

    b.metric(
        "Buy & Hold Return",
        f'{bt["buy_hold_return"]:.2f}%'
    )

    a, b, c = st.columns(3)

    a.metric("Completed Trades", bt["trades"])
    b.metric("Win Rate", f'{bt["win_rate"]:.2f}%')

    pf = bt["profit_factor"]

    c.metric(
        "Profit Factor",
        "∞" if np.isinf(pf) else f"{pf:.2f}"
    )

    a, b, c = st.columns(3)

    a.metric(
        "Maximum Drawdown",
        f'{bt["max_drawdown"]:.2f}%'
    )

    b.metric(
        "Average Trade",
        f'{bt["avg_trade"]:.2f}%'
    )

    c.metric(
        "Open Trade",
        "YES" if bt["open_trade"] else "NO"
    )

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=bt["dates"],
        y=bt["equity_curve"],
        name="Strategy Equity"
    ))

    fig.update_layout(
        title="Strategy Equity Curve",
        xaxis_title="Date",
        yaxis_title="Growth of 1 unit",
        height=420
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Completed Trade History")

    if not bt["trade_log"].empty:

        st.dataframe(
            bt["trade_log"],
            use_container_width=True,
            hide_index=True
        )

        csv = bt["trade_log"].to_csv(index=False)

        st.download_button(
            "Download Trade History CSV",
            csv,
            "kj_trader_trade_history.csv",
            "text/csv"
        )

    else:

        st.info("No completed trades in this period.")

    st.caption(
        "Educational simulation only. Uses next-bar open execution, "
        "simplified transaction costs and slippage assumptions. "
        "When stop and target are both touched in one candle, "
        "the stop is assumed to execute first. Actual taxes, liquidity, "
        "broker charges and market execution may differ. "
        "Historical results do not predict future returns."
    )


st.divider()

st.caption(
    "KJ AI Trader 8.0 | Educational Paper Analysis Only | "
    "No live trading"
)
