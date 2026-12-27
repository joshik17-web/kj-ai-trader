
import streamlit as st
import pandas as pd
import yfinance as yf
import numpy as np

st.set_page_config(
    page_title="KJ AI Trader EMA 9/21",
    layout="wide"
)

st.title("KJ AI Trader | EMA 9/21 Paper Trading")
st.caption("1 Hour | October 2026 | Historical Research")

# =====================================
# STRATEGY SETTINGS
# =====================================

STOCKS = [
    "RELIANCE.NS",
    "LT.NS",
    "SBIN.NS",
    "TCS.NS",
    "BHARTIARTL.NS",
    "SUNPHARMA.NS",
    "HDFCBANK.NS"
]

TOTAL_CAPITAL = 100000
TRADE_CAPITAL = 20000
STOP_LOSS = 0.015
TARGET = 0.03

st.sidebar.header("Strategy Settings")
st.sidebar.metric("Total Capital", "₹1,00,000")
st.sidebar.metric("Capital Per Trade", "₹20,000")
st.sidebar.metric("Stop Loss", "1.5%")
st.sidebar.metric("Target Profit", "3%")
st.sidebar.metric("Maximum Positions", "5")

# =====================================
# HISTORICAL DATA
# =====================================

@st.cache_data(ttl=3600)
def download_data(stock):

    df = yf.download(
        stock,
        start="2026-09-01",
        end="2026-11-01",
        interval="1h",
        auto_adjust=True,
        progress=False
    )

    if df.empty:
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.dropna(
        subset=["Open", "High", "Low", "Close"]
    ).copy()

    # EMA calculations
    df["EMA9"] = df["Close"].ewm(
        span=9,
        adjust=False
    ).mean()

    df["EMA21"] = df["Close"].ewm(
        span=21,
        adjust=False
    ).mean()

    # Bullish crossover
    df["BULL"] = (
        (df["EMA9"].shift(1) <= df["EMA21"].shift(1))
        & (df["EMA9"] > df["EMA21"])
        & (df["Close"] > df["Open"])
    )

    # Bearish crossover
    df["BEAR"] = (
        (df["EMA9"].shift(1) >= df["EMA21"].shift(1))
        & (df["EMA9"] < df["EMA21"])
        & (df["Close"] < df["Open"])
    )

    return df


# =====================================
# PAPER TRADE SIMULATOR
# =====================================

def simulate(df, stock):

    trades = []
    position = None

    for i in range(1, len(df)):

        row = df.iloc[i]
        date = df.index[i]

        # EXIT EXISTING POSITION
        if position is not None:

            entry = position["Entry"]
            side = position["Side"]

            if side == "BUY":

                sl = entry * (1 - STOP_LOSS)
                target = entry * (1 + TARGET)

                sl_hit = row["Low"] <= sl
                target_hit = row["High"] >= target

                if sl_hit or target_hit:

                    # Conservative: SL first if both hit
                    exit_price = sl if sl_hit else target
                    reason = "SL" if sl_hit else "TARGET"

                elif row["BEAR"]:

                    exit_price = row["Close"]
                    reason = "OPPOSITE SIGNAL"

                else:
                    continue

            else:

                sl = entry * (1 + STOP_LOSS)
                target = entry * (1 - TARGET)

                sl_hit = row["High"] >= sl
                target_hit = row["Low"] <= target

                if sl_hit or target_hit:

                    exit_price = sl if sl_hit else target
                    reason = "SL" if sl_hit else "TARGET"

                elif row["BULL"]:

                    exit_price = row["Close"]
                    reason = "OPPOSITE SIGNAL"

                else:
                    continue

            quantity = position["Quantity"]

            if side == "BUY":
                pnl = (exit_price - entry) * quantity
            else:
                pnl = (entry - exit_price) * quantity

            trades.append({
                "Stock": stock,
                "Side": side,
                "Entry Time": position["Time"],
                "Exit Time": date,
                "Entry": round(entry, 2),
                "Exit": round(exit_price, 2),
                "Quantity": quantity,
                "P&L": round(pnl, 2),
                "Exit Reason": reason
            })

            position = None
            continue

        # SIGNAL ON COMPLETED CANDLE
        next_row = (
            df.iloc[i + 1]
            if i + 1 < len(df)
            else None
        )

        if next_row is None:
            continue

        if row["BULL"]:
            side = "BUY"

        elif row["BEAR"]:
            side = "SELL"

        else:
            continue

        entry = float(next_row["Open"])

        if not np.isfinite(entry) or entry <= 0:
            continue

        quantity = int(TRADE_CAPITAL // entry)

        if quantity < 1:
            continue

        position = {
            "Side": side,
            "Entry": entry,
            "Quantity": quantity,
            "Time": df.index[i + 1]
        }

    return trades


# =====================================
# RUN ANALYSIS
# =====================================

if st.button("RUN PAPER TEST", type="primary"):

    all_trades = []
    errors = []

    with st.spinner("Loading historical hourly data..."):

        for stock in STOCKS:

            try:

                df = download_data(stock)

                if df.empty:
                    errors.append(stock)
                    continue

                # October 2026 only
                df = df.loc[
                    (df.index >= "2026-10-01")
                    & (df.index < "2026-11-01")
                ]

                if len(df) < 25:
                    errors.append(stock)
                    continue

                trades = simulate(df, stock)
                all_trades.extend(trades)

            except Exception as e:

                errors.append(stock)
                st.warning(f"{stock}: {e}")

    st.subheader("October 2026 Results")

    if all_trades:

        result = pd.DataFrame(all_trades)

        result = result.sort_values("Entry Time")

        result["Equity"] = (
            TOTAL_CAPITAL + result["P&L"].cumsum()
        )

        total = len(result)

        wins = int(
            (result["P&L"] > 0).sum()
        )

        losses = int(
            (result["P&L"] < 0).sum()
        )

        net = result["P&L"].sum()

        win_rate = wins / total * 100

        gross_profit = result.loc[
            result["P&L"] > 0,
            "P&L"
        ].sum()

        gross_loss = abs(
            result.loc[
                result["P&L"] < 0,
                "P&L"
            ].sum()
        )

        pf = (
            gross_profit / gross_loss
            if gross_loss > 0
            else 0
        )

        drawdown = (
            result["Equity"]
            / result["Equity"].cummax() - 1
        ).min() * 100

        # SUMMARY
        a, b, c = st.columns(3)

        a.metric("Total Trades", total)
        b.metric("Winning Trades", wins)
        c.metric("Losing Trades", losses)

        d, e, f = st.columns(3)

        d.metric("Net P&L", f"₹{net:,.2f}")
        e.metric("Win Rate", f"{win_rate:.2f}%")
        f.metric("Profit Factor", f"{pf:.2f}")

        st.metric(
            "Maximum Drawdown",
            f"{drawdown:.2f}%"
        )

        st.subheader("Individual Trade History")

        st.dataframe(
            result,
            use_container_width=True
        )

        st.download_button(
            "Download Trade History CSV",
            result.to_csv(index=False),
            "EMA921_October_2026.csv",
            "text/csv"
        )

    else:

        st.warning(
            "No completed trades found. "
            "Check historical data availability."
        )

    if errors:

        st.warning(
            "Data unavailable: " + ", ".join(errors)
        )

st.divider()

st.caption(
    "KJ AI Trader | EMA 9/21 | "
    "Virtual research only | No broker orders"
)
