
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import requests
import math
from datetime import datetime

st.set_page_config(
    page_title="KJ AI Trader - Fibonacci 50%",
    layout="wide"
)

# ==========================================
# SETTINGS
# ==========================================

INITIAL_CAPITAL = 100000
TRADE_CAPITAL = 20000
MAX_POSITIONS = 5

STOP_LOSS = 0.015
TARGET = 0.030

START_DATE = "2026-10-01"
END_DATE = "2026-11-01"

INTERVAL = "1h"
COST_RATE = 0.001  # 0.10% per side, estimated transaction cost

st.title("KJ AI Trader | Fibonacci 50%")
st.caption("Historical Paper Trading | October 2026")

st.info(
    "EMA 9/21 + Fibonacci 50% | "
    "SL 1.5% | Target 3% | "
    "Capital ₹1,00,000"
)

# ==========================================
# NSE STOCK UNIVERSE
# ==========================================

@st.cache_data(ttl=86400)
def get_nse_stocks():

    url = (
        "https://archives.nseindia.com/"
        "content/equities/EQUITY_L.csv"
    )

    headers = {
        "User-Agent": "Mozilla/5.0"
    }

    response = requests.get(
        url,
        headers=headers,
        timeout=30
    )

    response.raise_for_status()

    from io import StringIO

    df = pd.read_csv(StringIO(response.text))

    df.columns = df.columns.str.strip().str.upper()

    df["SERIES"] = df["SERIES"].astype(str).str.strip()

    df = df[df["SERIES"] == "EQ"]

    stocks = (
        df["SYMBOL"]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
        .tolist()
    )

    return sorted(stocks)


# ==========================================
# DOWNLOAD HISTORICAL DATA
# ==========================================

@st.cache_data(ttl=3600, show_spinner=False)
def download_market_data(stocks):

    result = {}

    batch_size = 40

    for start in range(0, len(stocks), batch_size):

        batch = stocks[start:start + batch_size]

        tickers = [s + ".NS" for s in batch]

        try:

            raw = yf.download(
                tickers=tickers,
                start=START_DATE,
                end=END_DATE,
                interval=INTERVAL,
                auto_adjust=True,
                group_by="ticker",
                threads=True,
                progress=False
            )

            for symbol in batch:

                ticker = symbol + ".NS"

                try:

                    if isinstance(raw.columns, pd.MultiIndex):

                        if ticker in raw.columns.get_level_values(0):
                            df = raw[ticker].copy()

                        elif ticker in raw.columns.get_level_values(1):
                            df = raw.xs(
                                ticker,
                                axis=1,
                                level=1
                            ).copy()

                        else:
                            continue

                    else:

                        if len(batch) != 1:
                            continue

                        df = raw.copy()

                    required = [
                        "Open",
                        "High",
                        "Low",
                        "Close",
                        "Volume"
                    ]

                    if not all(c in df.columns for c in required):
                        continue

                    df = df[required].dropna()

                    if len(df) < 30:
                        continue

                    df = df[~df.index.duplicated(keep="last")]
                    df = df.sort_index()

                    result[symbol] = df

                except Exception:
                    continue

        except Exception:
            continue

    return result


# ==========================================
# FIBONACCI 50% + EMA STRATEGY
# ==========================================

def calculate_signals(df):

    df = df.copy()

    df["EMA9"] = df["Close"].ewm(
        span=9,
        adjust=False
    ).mean()

    df["EMA21"] = df["Close"].ewm(
        span=21,
        adjust=False
    ).mean()

    df["Signal"] = False

    last_pivot_low = None
    active_fib = None
    swing_id = 0
    used_swing = -1

    highs = df["High"].values
    lows = df["Low"].values
    closes = df["Close"].values
    opens = df["Open"].values

    for i in range(4, len(df)):

        center = i - 2

        window_high = highs[i-4:i+1]
        window_low = lows[i-4:i+1]

        # Confirmed swing low
        if lows[center] <= np.min(window_low):

            last_pivot_low = (
                center,
                lows[center]
            )

        # Confirmed swing high
        if highs[center] >= np.max(window_high):

            if last_pivot_low is not None:

                low_index, swing_low = last_pivot_low

                swing_high = highs[center]

                if center > low_index and swing_high > swing_low:

                    active_fib = (
                        swing_high + swing_low
                    ) / 2

                    swing_id += 1

        if active_fib is None:
            continue

        # Trend confirmation
        bullish_trend = (
            df["EMA9"].iloc[i] >
            df["EMA21"].iloc[i]
        )

        # 50% pullback touch
        fib_touch = (
            lows[i] <= active_fib * 1.003
            and lows[i] >= active_fib * 0.985
        )

        # Bullish reversal candle
        bullish_candle = (
            closes[i] > opens[i]
            and closes[i] > active_fib
        )

        if (
            bullish_trend
            and fib_touch
            and bullish_candle
            and used_swing != swing_id
        ):

            df.iloc[
                df.index.get_loc(df.index[i]),
                df.columns.get_loc("Signal")
            ] = True

            used_swing = swing_id

    # Execute on next candle open
    df["EntrySignal"] = (
        df["Signal"].shift(1).fillna(False)
    )

    return df


# ==========================================
# PAPER TRADING ENGINE
# ==========================================

def run_backtest(market_data):

    cash = float(INITIAL_CAPITAL)

    positions = {}

    closed_trades = []

    equity_history = []

    all_bars = []

    scanned = len(market_data)

    for symbol, original_df in market_data.items():

        df = calculate_signals(original_df)

        df = df.copy()

        df["Symbol"] = symbol

        all_bars.append(df)

    if not all_bars:

        return None

    combined = pd.concat(all_bars)

    combined = combined.sort_index()

    for timestamp, group in combined.groupby(level=0):

        # ----------------------------------
        # EXIT CHECK
        # ----------------------------------

        for symbol in list(positions.keys()):

            if symbol not in group["Symbol"].values:
                continue

            row = group[
                group["Symbol"] == symbol
            ].iloc[0]

            pos = positions[symbol]

            entry = pos["entry"]
            qty = pos["qty"]

            sl = pos["sl"]
            target = pos["target"]

            exit_price = None
            exit_reason = None

            # Gap handling
            if row["Open"] <= sl:

                exit_price = row["Open"]
                exit_reason = "SL"

            elif row["Open"] >= target:

                exit_price = row["Open"]
                exit_reason = "TARGET"

            # Conservative assumption:
            # If both levels hit in same candle, SL first.
            elif row["Low"] <= sl:

                exit_price = sl
                exit_reason = "SL"

            elif row["High"] >= target:

                exit_price = target
                exit_reason = "TARGET"

            if exit_price is not None:

                exit_value = qty * exit_price

                exit_fee = exit_value * COST_RATE

                gross_pnl = (
                    exit_price - entry
                ) * qty

                net_pnl = (
                    gross_pnl
                    - pos["entry_fee"]
                    - exit_fee
                )

                cash += exit_value - exit_fee

                closed_trades.append({

                    "Stock": symbol,
                    "Entry Date": pos["date"],
                    "Exit Date": timestamp,
                    "Entry Price": round(entry, 2),
                    "Exit Price": round(exit_price, 2),
                    "Quantity": qty,
                    "Investment": round(pos["investment"], 2),
                    "Gross P&L": round(gross_pnl, 2),
                    "Net P&L": round(net_pnl, 2),
                    "Exit Reason": exit_reason

                })

                del positions[symbol]

        # ----------------------------------
        # ENTRY CHECK
        # ----------------------------------

        for _, row in group.iterrows():

            symbol = row["Symbol"]

            if not bool(row["EntrySignal"]):
                continue

            if symbol in positions:
                continue

            if len(positions) >= MAX_POSITIONS:
                break

            if cash < TRADE_CAPITAL:
                break

            entry = float(row["Open"])

            if not np.isfinite(entry) or entry <= 0:
                continue

            qty = math.floor(TRADE_CAPITAL / entry)

            if qty <= 0:
                continue

            investment = qty * entry

            entry_fee = investment * COST_RATE

            total_cost = investment + entry_fee

            if total_cost > cash:
                continue

            cash -= total_cost

            positions[symbol] = {

                "date": timestamp,
                "entry": entry,
                "qty": qty,
                "investment": investment,
                "entry_fee": entry_fee,
                "sl": entry * (1 - STOP_LOSS),
                "target": entry * (1 + TARGET),
                "last_price": float(row["Close"])

            }

        # ----------------------------------
        # UPDATE MARKET PRICE
        # ----------------------------------

        for symbol in list(positions.keys()):

            matching = group[
                group["Symbol"] == symbol
            ]

            if not matching.empty:

                positions[symbol]["last_price"] = float(
                    matching.iloc[0]["Close"]
                )

        market_value = sum(
            p["qty"] * p["last_price"]
            for p in positions.values()
        )

        estimated_exit_fees = market_value * COST_RATE

        equity = cash + market_value - estimated_exit_fees

        equity_history.append({

            "Date": timestamp,
            "Cash": cash,
            "Market Value": market_value,
            "Equity": equity

        })

    # ======================================
    # OPEN POSITIONS AT MONTH END
    # ======================================

    open_trades = []

    for symbol, pos in positions.items():

        price = pos["last_price"]

        qty = pos["qty"]

        gross = (price - pos["entry"]) * qty

        estimated_exit_fee = (
            price * qty * COST_RATE
        )

        unrealised = (
            gross
            - pos["entry_fee"]
            - estimated_exit_fee
        )

        open_trades.append({

            "Stock": symbol,
            "Entry Date": pos["date"],
            "Entry Price": round(pos["entry"], 2),
            "Last Price": round(price, 2),
            "Quantity": qty,
            "Investment": round(pos["investment"], 2),
            "Stop Loss": round(pos["sl"], 2),
            "Target": round(pos["target"], 2),
            "Unrealised P&L": round(unrealised, 2)

        })

    closed_df = pd.DataFrame(closed_trades)

    open_df = pd.DataFrame(open_trades)

    equity_df = pd.DataFrame(equity_history)

    market_value = sum(
        p["qty"] * p["last_price"]
        for p in positions.values()
    )

    estimated_exit_fees = market_value * COST_RATE

    final_equity = cash + market_value - estimated_exit_fees

    realised = (
        closed_df["Net P&L"].sum()
        if not closed_df.empty else 0
    )

    unrealised = (
        open_df["Unrealised P&L"].sum()
        if not open_df.empty else 0
    )

    wins = (
        (closed_df["Net P&L"] > 0).sum()
        if not closed_df.empty else 0
    )

    losses = (
        (closed_df["Net P&L"] < 0).sum()
        if not closed_df.empty else 0
    )

    gross_profit = (
        closed_df.loc[
            closed_df["Net P&L"] > 0,
            "Net P&L"
        ].sum()
        if not closed_df.empty else 0
    )

    gross_loss = abs(
        closed_df.loc[
            closed_df["Net P&L"] < 0,
            "Net P&L"
        ].sum()
    ) if not closed_df.empty else 0

    profit_factor = (
        gross_profit / gross_loss
        if gross_loss > 0 else (
            float("inf") if gross_profit > 0 else 0
        )
    )

    if not equity_df.empty:

        peak = equity_df["Equity"].cummax()

        drawdown = (
            (equity_df["Equity"] - peak)
            / peak
        ) * 100

        max_dd = drawdown.min()

    else:
        max_dd = 0

    win_rate = (
        wins / len(closed_df) * 100
        if not closed_df.empty else 0
    )

    return {

        "scanned": scanned,
        "cash": cash,
        "market_value": market_value,
        "realised": realised,
        "unrealised": unrealised,
        "equity": final_equity,
        "closed": closed_df,
        "open": open_df,
        "history": equity_df,
        "wins": wins,
        "losses": losses,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "max_dd": max_dd

    }


# ==========================================
# MAIN APP
# ==========================================

st.subheader("October 2026 Paper Testing")

st.write(
    "NSE EQ-series stocks | Historical 1-hour data"
)

if st.button("START FULL MARKET BACKTEST", type="primary"):

    try:

        with st.spinner("Downloading NSE stock list..."):

            stocks = get_nse_stocks()

        st.write("NSE stocks found:", len(stocks))

        with st.spinner(
            "Downloading October historical data. "
            "This may take time..."
        ):

            data = download_market_data(stocks)

        st.write(
            "Stocks with usable historical data:",
            len(data)
        )

        with st.spinner("Running paper trading engine..."):

            result = run_backtest(data)

        if result is None:

            st.error("No historical data available.")
            st.stop()

        st.success("Backtest completed.")

        # ----------------------------------
        # SUMMARY
        # ----------------------------------

        st.header("Portfolio Results")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Initial Capital",
            "₹1,00,000"
        )

        c2.metric(
            "Final Equity",
            f"₹{result['equity']:,.2f}",
            f"{result['equity'] - INITIAL_CAPITAL:,.2f}"
        )

        c3.metric(
            "Total Return",
            f"{(result['equity']/INITIAL_CAPITAL-1)*100:.2f}%"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Realised P&L",
            f"₹{result['realised']:,.2f}"
        )

        c2.metric(
            "Unrealised P&L",
            f"₹{result['unrealised']:,.2f}"
        )

        c3.metric(
            "Available Cash",
            f"₹{result['cash']:,.2f}"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Closed Trades",
            len(result["closed"])
        )

        c2.metric(
            "Open Positions",
            len(result["open"])
        )

        c3.metric(
            "Win Rate",
            f"{result['win_rate']:.2f}%"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Winning Trades",
            result["wins"]
        )

        c2.metric(
            "Losing Trades",
            result["losses"]
        )

        pf = result["profit_factor"]

        c3.metric(
            "Profit Factor",
            "∞" if np.isinf(pf) else f"{pf:.2f}"
        )

        st.metric(
            "Maximum Drawdown",
            f"{result['max_dd']:.2f}%"
        )

        st.divider()

        # ----------------------------------
        # OPEN POSITIONS
        # ----------------------------------

        st.header("Open Positions - 31 October")

        if not result["open"].empty:

            st.dataframe(
                result["open"],
                use_container_width=True
            )

        else:

            st.info("No open positions at month end.")

        # ----------------------------------
        # CLOSED TRADES
        # ----------------------------------

        st.header("Closed Trade History")

        if not result["closed"].empty:

            st.dataframe(
                result["closed"],
                use_container_width=True
            )

        else:

            st.info("No closed trades found.")

        # ----------------------------------
        # EQUITY CURVE
        # ----------------------------------

        st.header("Portfolio Equity Curve")

        if not result["history"].empty:

            chart = result["history"].set_index("Date")

            st.line_chart(chart["Equity"])

        # ----------------------------------
        # EXPORT
        # ----------------------------------

        st.header("Download Reports")

        if not result["closed"].empty:

            st.download_button(
                "Download Closed Trades CSV",
                result["closed"].to_csv(index=False),
                "fibonacci_closed_trades.csv",
                "text/csv"
            )

        if not result["open"].empty:

            st.download_button(
                "Download Open Positions CSV",
                result["open"].to_csv(index=False),
                "fibonacci_open_positions.csv",
                "text/csv"
            )

        st.download_button(
            "Download Equity History CSV",
            result["history"].to_csv(index=False),
            "fibonacci_equity_history.csv",
            "text/csv"
        )

    except Exception as e:

        st.error(f"Backtest error: {e}")

        st.info(
            "Check internet access, NSE stock list "
            "availability and Yahoo Finance data limits."
        )


st.divider()

st.caption(
    "KJ AI Trader | Fibonacci 50% Research Engine | "
    "Paper trading only"
)
