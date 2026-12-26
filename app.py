
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go

st.set_page_config(
    page_title="KJ AI Trader 9.0",
    page_icon="📈",
    layout="wide"
)

st.title("📈 KJ AI Trader 9.0")
st.caption("Advanced Market Scanner | Educational Paper Analysis Only")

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
    "5 min": ("5m", "30d"),
    "15 min": ("15m", "60d"),
    "30 min": ("30m", "60d"),
    "1 Day": ("1d", "5y")
}


# ---------------------------------
# MARKET DATA
# ---------------------------------

@st.cache_data(ttl=180, show_spinner=False)
def get_data(symbol, interval, period):

    try:
        df = yf.download(
            symbol,
            interval=interval,
            period=period,
            auto_adjust=True,
            progress=False,
            threads=False
        )

        if df is None or df.empty:
            return pd.DataFrame()

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        required = [
            "Open", "High", "Low", "Close", "Volume"
        ]

        if not all(c in df.columns for c in required):
            return pd.DataFrame()

        df = df[required].copy()

        for col in required:
            df[col] = pd.to_numeric(
                df[col], errors="coerce"
            )

        df = df.dropna(
            subset=["Open", "High", "Low", "Close"]
        )

        return df

    except Exception:
        return pd.DataFrame()


# ---------------------------------
# INDICATORS
# ---------------------------------

def calculate_indicators(raw):

    df = raw.copy()

    df["EMA20"] = df["Close"].ewm(
        span=20, adjust=False
    ).mean()

    df["EMA50"] = df["Close"].ewm(
        span=50, adjust=False
    ).mean()

    df["EMA200"] = df["Close"].ewm(
        span=200, adjust=False
    ).mean()

    delta = df["Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14,
        min_periods=14,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14,
        min_periods=14,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    df["RSI"] = (
        100 - 100 / (1 + rs)
    )

    df["RSI"] = df["RSI"].fillna(50)

    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - df["Close"].shift()).abs(),
            (df["Low"] - df["Close"].shift()).abs()
        ],
        axis=1
    ).max(axis=1)

    df["ATR"] = tr.ewm(
        alpha=1/14,
        adjust=False
    ).mean()

    typical = (
        df["High"] + df["Low"] + df["Close"]
    ) / 3

    volume = df["Volume"].fillna(0)

    if isinstance(df.index, pd.DatetimeIndex):

        session = pd.Series(
            df.index.date,
            index=df.index
        )

        pv = (
            typical * volume
        ).groupby(session).cumsum()

        vol = (
            volume.groupby(session).cumsum()
        ).replace(0, np.nan)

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
    )

    df["VolumeRatio"] = df["VolumeRatio"].replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0)

    return df.dropna(
        subset=["EMA20", "EMA50", "EMA200", "ATR"]
    )


# ---------------------------------
# SIGNAL ENGINE
# ---------------------------------

def analyze(df):

    if len(df) < 50:
        return {
            "Signal": "WAIT",
            "Score": 0,
            "Reasons": ["Insufficient data"]
        }

    last = df.iloc[-1]

    score = 0
    reasons = []

    if last["EMA20"] > last["EMA50"]:
        score += 25
        reasons.append("EMA20 above EMA50")

    if last["EMA50"] > last["EMA200"]:
        score += 20
        reasons.append("Long-term trend positive")

    if last["Close"] > last["VWAP"]:
        score += 20
        reasons.append("Price above VWAP")

    if 50 <= last["RSI"] <= 68:
        score += 20
        reasons.append("RSI in positive zone")

    elif last["RSI"] > 68:
        score += 5
        reasons.append("RSI stretched")

    if last["VolumeRatio"] >= 1.5:
        score += 15
        reasons.append("Strong volume")

    elif last["VolumeRatio"] >= 1:
        score += 8
        reasons.append("Above average volume")

    if (
        score >= 75
        and last["EMA20"] > last["EMA50"]
        and last["Close"] > last["VWAP"]
    ):
        signal = "BUY"

    elif (
        last["EMA20"] < last["EMA50"]
        and last["EMA50"] < last["EMA200"]
        and last["Close"] < last["VWAP"]
        and last["RSI"] < 45
    ):
        signal = "SELL"

    else:
        signal = "WAIT"

    return {
        "Signal": signal,
        "Score": int(score),
        "Price": float(last["Close"]),
        "RSI": float(last["RSI"]),
        "EMA20": float(last["EMA20"]),
        "EMA50": float(last["EMA50"]),
        "EMA200": float(last["EMA200"]),
        "VWAP": float(last["VWAP"]),
        "VolumeRatio": float(last["VolumeRatio"]),
        "ATR": float(last["ATR"]),
        "Reasons": reasons
    }


# ---------------------------------
# BACKTEST ENGINE 9.0
# ---------------------------------

def backtest(
    df,
    cost_bps=20,
    slippage_bps=5,
    stop_pct=2.0,
    target_pct=4.0,
    trailing_pct=1.5,
    initial_capital=100000
):

    if len(df) < 220:
        return None

    data = df.copy()

    entry_signal = (
        (data["Close"] > data["EMA20"]) &
        (data["EMA20"] > data["EMA50"]) &
        (data["EMA50"] > data["EMA200"]) &
        (data["Close"] > data["VWAP"]) &
        (data["RSI"] >= 50) &
        (data["RSI"] <= 68) &
        (data["VolumeRatio"] >= 1)
    )

    exit_signal = (
        (data["Close"] < data["EMA20"]) |
        (data["RSI"] < 45) |
        (data["EMA20"] < data["EMA50"])
    )

    fee = cost_bps / 10000
    slip = slippage_bps / 10000

    capital = float(initial_capital)

    position = False

    entry_price = 0
    entry_date = None
    entry_capital = 0

    stop = 0
    target = 0
    highest_high = 0
    pending_exit = False

    trade_log = []
    equity_curve = []

    for i in range(1, len(data)):

        row = data.iloc[i]

        # ----- EXIT MANAGEMENT -----

        if position:

            exit_price = None
            exit_reason = None

            if pending_exit:

                exit_price = float(row["Open"])
                exit_reason = "Trend Exit"

            elif row["Open"] <= stop:

                exit_price = float(row["Open"])
                exit_reason = "Stop Gap"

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

                net_factor = (
                    actual_exit / entry_price
                ) * (1 - fee) ** 2

                trade_return = net_factor - 1

                capital = entry_capital * net_factor

                trade_log.append({
                    "Entry Date": entry_date,
                    "Exit Date": data.index[i],
                    "Entry Price": round(entry_price, 2),
                    "Exit Price": round(actual_exit, 2),
                    "Return %": round(trade_return * 100, 2),
                    "P&L ₹": round(
                        entry_capital * trade_return, 2
                    ),
                    "Result": (
                        "WIN" if trade_return > 0 else "LOSS"
                    ),
                    "Exit Reason": exit_reason
                })

                position = False
                pending_exit = False

            else:

                # Update trailing stop for NEXT candle.
                highest_high = max(
                    highest_high,
                    float(row["High"])
                )

                trailing_stop = (
                    highest_high * (1 - trailing_pct / 100)
                )

                stop = max(stop, trailing_stop)

                pending_exit = bool(
                    exit_signal.iloc[i]
                )

        # ----- ENTRY MANAGEMENT -----

        if (
            not position
            and bool(entry_signal.iloc[i - 1])
        ):

            raw_entry = float(row["Open"])

            entry_price = raw_entry * (1 + slip)

            entry_date = data.index[i]
            entry_capital = capital

            stop = entry_price * (
                1 - stop_pct / 100
            )

            target = entry_price * (
                1 + target_pct / 100
            )

            highest_high = entry_price
            position = True

            # Same-candle stop/target handling.
            if row["Low"] <= stop:

                actual_exit = stop * (1 - slip)

                reason = "Stop Loss"

            elif row["High"] >= target:

                actual_exit = target * (1 - slip)

                reason = "Target"

            else:

                actual_exit = None

            if actual_exit is not None:

                net_factor = (
                    actual_exit / entry_price
                ) * (1 - fee) ** 2

                trade_return = net_factor - 1

                capital = entry_capital * net_factor

                trade_log.append({
                    "Entry Date": entry_date,
                    "Exit Date": data.index[i],
                    "Entry Price": round(entry_price, 2),
                    "Exit Price": round(actual_exit, 2),
                    "Return %": round(trade_return * 100, 2),
                    "P&L ₹": round(
                        entry_capital * trade_return, 2
                    ),
                    "Result": (
                        "WIN" if trade_return > 0 else "LOSS"
                    ),
                    "Exit Reason": reason
                })

                position = False

        # ----- EQUITY VALUATION -----

        if position:

            marked_value = (
                entry_capital
                * (float(row["Close"]) / entry_price)
                * (1 - fee) ** 2
            )

        else:

            marked_value = capital

        equity_curve.append(marked_value)

    # Final open position valuation.
    if position:

        final_close = float(data["Close"].iloc[-1])

        final_equity = (
            entry_capital
            * (final_close / entry_price)
            * (1 - fee) ** 2
        )

        open_pnl = final_equity - entry_capital

    else:

        final_equity = capital
        open_pnl = 0

    equity = pd.Series(
        equity_curve,
        index=data.index[1:]
    )

    if position:
        equity.iloc[-1] = final_equity

    peak = equity.cummax()

    drawdown = equity / peak - 1

    trades = pd.DataFrame(trade_log)

    if len(trades):

        wins = trades[trades["Return %"] > 0]
        losses = trades[trades["Return %"] <= 0]

        gross_profit = float(
            wins["P&L ₹"].sum()
        )

        gross_loss = abs(float(
            losses["P&L ₹"].sum()
        ))

        profit_factor = (
            gross_profit / gross_loss
            if gross_loss > 0
            else (
                np.inf if gross_profit > 0 else 0
            )
        )

        win_rate = (
            len(wins) / len(trades) * 100
        )

        avg_trade = float(
            trades["Return %"].mean()
        )

    else:

        profit_factor = 0
        win_rate = 0
        avg_trade = 0

    buy_hold = (
        data["Close"].iloc[-1]
        / data["Close"].iloc[0]
    ) - 1

    return {
        "initial_capital": initial_capital,
        "final_equity": final_equity,
        "strategy_return": (
            final_equity / initial_capital - 1
        ) * 100,
        "buy_hold_return": buy_hold * 100,
        "trades": len(trades),
        "open_trade": position,
        "open_pnl": open_pnl,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "max_drawdown": (
            float(drawdown.min()) * 100
        ),
        "avg_trade": avg_trade,
        "trade_log": trades,
        "equity_curve": equity
    }


# ---------------------------------
# SIDEBAR
# ---------------------------------

st.sidebar.header("Analysis Settings")

selected_stock = st.sidebar.selectbox(
    "Select Stock",
    list(STOCKS.keys())
)

selected_interval = st.sidebar.selectbox(
    "Time Interval",
    list(INTERVALS.keys()),
    index=3
)

st.sidebar.divider()
st.sidebar.subheader("Backtest Settings")

initial_capital = st.sidebar.number_input(
    "Initial Capital ₹",
    min_value=10000,
    max_value=10000000,
    value=100000,
    step=10000
)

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


# ---------------------------------
# DATA LOADER
# ---------------------------------

@st.cache_data(ttl=180, show_spinner=False)
def load_analysis(symbol, interval, period):

    raw = get_data(symbol, interval, period)

    if raw.empty:
        return pd.DataFrame()

    return calculate_indicators(raw)


interval_code, period = INTERVALS[selected_interval]

symbol = STOCKS[selected_stock]


# ---------------------------------
# SECTION 1: STOCK ANALYSIS
# ---------------------------------

st.subheader("1. Selected Stock Analysis")

if st.button("Analyze Selected Stock", type="primary"):

    with st.spinner("Analyzing stock..."):

        df = load_analysis(
            symbol,
            interval_code,
            period
        )

    if df.empty:

        st.error("Market data unavailable.")

    else:

        result = analyze(df)

        st.session_state["single"] = (
            selected_stock,
            selected_interval,
            result
        )

if "single" in st.session_state:

    name, interval, result = st.session_state["single"]

    st.write(f"### {name} — {interval}")

    a, b, c = st.columns(3)

    a.metric("Signal", result["Signal"])
    b.metric("Score", f'{result["Score"]}/100')

    c.metric(
        "Price",
        f'₹{result.get("Price", 0):,.2f}'
    )

    a, b, c = st.columns(3)

    a.metric("RSI", f'{result.get("RSI", 0):.2f}')
    b.metric("ATR", f'{result.get("ATR", 0):.2f}')

    c.metric(
        "Volume Ratio",
        f'{result.get("VolumeRatio", 0):.2f}'
    )

    with st.expander("Indicator Details"):

        for reason in result.get("Reasons", []):
            st.write("• " + reason)


# ---------------------------------
# SECTION 2: AUTOMATIC SCANNER
# ---------------------------------

st.divider()
st.subheader("2. Automatic 10 Stock Scanner")

if st.button("Scan All 10 Stocks"):

    results = []

    progress = st.progress(0)

    for i, (name, stock_symbol) in enumerate(
        STOCKS.items()
    ):

        df = load_analysis(
            stock_symbol,
            interval_code,
            period
        )

        if not df.empty:

            r = analyze(df)

            results.append({
                "Stock": name,
                "Signal": r["Signal"],
                "Score": r["Score"],
                "Price": round(r["Price"], 2),
                "RSI": round(r["RSI"], 2),
                "Volume Ratio": round(
                    r["VolumeRatio"], 2
                )
            })

        else:

            results.append({
                "Stock": name,
                "Signal": "NO DATA",
                "Score": 0,
                "Price": 0,
                "RSI": 0,
                "Volume Ratio": 0
            })

        progress.progress(
            (i + 1) / len(STOCKS)
        )

    st.session_state["scanner"] = pd.DataFrame(
        results
    )

if "scanner" in st.session_state:

    scan = st.session_state["scanner"]

    st.dataframe(
        scan,
        use_container_width=True,
        hide_index=True
    )

    a, b, c = st.columns(3)

    a.metric(
        "BUY",
        int((scan["Signal"] == "BUY").sum())
    )

    b.metric(
        "SELL",
        int((scan["Signal"] == "SELL").sum())
    )

    c.metric(
        "WAIT",
        int((scan["Signal"] == "WAIT").sum())
    )


# ---------------------------------
# SECTION 3: MULTI-TIMEFRAME
# ---------------------------------

st.divider()
st.subheader("3. Multi-Timeframe Analysis")

if st.button("Analyze All Timeframes"):

    rows = []

    for name, (code, days) in INTERVALS.items():

        df = load_analysis(
            symbol,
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

            r = analyze(df)

            rows.append({
                "Interval": name,
                "Signal": r["Signal"],
                "Score": r["Score"]
            })

    st.session_state["multi"] = pd.DataFrame(
        rows
    )

if "multi" in st.session_state:

    multi = st.session_state["multi"]

    st.dataframe(
        multi,
        use_container_width=True,
        hide_index=True
    )

    buy = int((multi["Signal"] == "BUY").sum())
    sell = int((multi["Signal"] == "SELL").sum())

    if buy >= 2 and buy > sell:
        st.success("Overall Trend: BULLISH")

    elif sell >= 2 and sell > buy:
        st.error("Overall Trend: BEARISH")

    else:
        st.info("Overall Trend: MIXED")


# ---------------------------------
# SECTION 4: BACKTESTING
# ---------------------------------

st.divider()
st.subheader("4. Advanced Backtesting 9.0")

if st.button("Run Advanced Backtest", type="primary"):

    with st.spinner("Running historical simulation..."):

        df = load_analysis(
            symbol,
            interval_code,
            period
        )

        if df.empty:

            st.error("Market data unavailable.")

        else:

            result = backtest(
                df,
                cost_bps=cost_bps,
                slippage_bps=slippage_bps,
                stop_pct=stop_pct,
                target_pct=target_pct,
                trailing_pct=trailing_pct,
                initial_capital=initial_capital
            )

            if result is None:

                st.warning(
                    "At least 220 candles are required "
                    "for this backtest."
                )

            else:

                st.session_state["bt9"] = result


if "bt9" in st.session_state:

    bt = st.session_state["bt9"]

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

    a.metric("Final Capital", f'₹{bt["final_equity"]:,.2f}')
    b.metric("Completed Trades", bt["trades"])
    c.metric("Win Rate", f'{bt["win_rate"]:.2f}%')

    a, b, c = st.columns(3)

    pf = bt["profit_factor"]
    a.metric("Profit Factor", "Infinity" if np.isinf(pf) else f"{pf:.2f}")
    b.metric("Maximum Drawdown", f'{bt["max_drawdown"]:.2f}%')
    c.metric("Average Trade", f'{bt["avg_trade"]:.2f}%')

    st.metric("Open Position", "YES" if bt["open_trade"] else "NO")
