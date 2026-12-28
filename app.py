
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import requests
import math
from io import StringIO

st.set_page_config(
    page_title="KJ AI Trader Fibonacci V2",
    layout="wide"
)

# =====================================
# CONFIGURATION
# =====================================

CAPITAL = 100000
TRADE_SIZE = 20000
MAX_POSITIONS = 5
COST = 0.001

START = "2026-10-01"
END = "2026-11-01"

st.title("KJ AI Trader | Fibonacci 50% V2")
st.caption("NSE Historical Paper Backtesting | October 2026")

st.info(
    "EMA 9/21 | Fibonacci 50% Entry | "
    "61.8% SL | 100%, 127.2%, 161.8% Targets"
)

# =====================================
# NSE UNIVERSE
# =====================================

@st.cache_data(ttl=86400)
def get_stocks():

    url = (
        "https://archives.nseindia.com/"
        "content/equities/EQUITY_L.csv"
    )

    response = requests.get(
        url,
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=30
    )

    response.raise_for_status()

    df = pd.read_csv(StringIO(response.text))

    df.columns = df.columns.str.strip().str.upper()

    df["SERIES"] = df["SERIES"].astype(str).str.strip()

    return sorted(
        df.loc[df["SERIES"] == "EQ", "SYMBOL"]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
        .tolist()
    )


# =====================================
# HISTORICAL DATA
# =====================================

@st.cache_data(ttl=3600)
def get_data(stocks):

    result = {}
    failed = []

    progress = st.progress(0)

    batch_size = 30

    batches = [
        stocks[i:i + batch_size]
        for i in range(0, len(stocks), batch_size)
    ]

    for batch_no, batch in enumerate(batches):

        tickers = [s + ".NS" for s in batch]

        try:

            raw = yf.download(
                tickers=tickers,
                start=START,
                end=END,
                interval="1h",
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
                            failed.append(symbol)
                            continue

                    else:

                        if len(batch) != 1:
                            failed.append(symbol)
                            continue

                        df = raw.copy()

                    cols = [
                        "Open", "High", "Low",
                        "Close", "Volume"
                    ]

                    df = df[cols].dropna()

                    df = df[
                        ~df.index.duplicated(keep="last")
                    ].sort_index()

                    if len(df) >= 30:
                        result[symbol] = df
                    else:
                        failed.append(symbol)

                except Exception:
                    failed.append(symbol)

        except Exception:
            failed.extend(batch)

        progress.progress(
            (batch_no + 1) / max(len(batches), 1)
        )

    return result, failed


# =====================================
# INDICATORS AND FIBONACCI SIGNALS
# =====================================

def prepare_signals(data):

    df = data.copy()

    df["EMA9"] = df["Close"].ewm(
        span=9,
        adjust=False
    ).mean()

    df["EMA21"] = df["Close"].ewm(
        span=21,
        adjust=False
    ).mean()

    df["EntrySignal"] = False

    df["Fib50"] = np.nan
    df["Fib618"] = np.nan
    df["Target100"] = np.nan
    df["Target127"] = np.nan
    df["Target161"] = np.nan

    last_low = None
    active_setup = None
    setup_id = 0
    used_setup = -1

    high = df["High"].values
    low = df["Low"].values
    close = df["Close"].values
    open_price = df["Open"].values

    for i in range(4, len(df)):

        center = i - 2

        # Confirmed pivot low
        if low[center] <= min(low[i-4:i+1]):

            last_low = (
                center,
                low[center]
            )

        # Confirmed pivot high
        if high[center] >= max(high[i-4:i+1]):

            if last_low is not None:

                low_index, swing_low = last_low
                swing_high = high[center]

                if (
                    center > low_index
                    and swing_high > swing_low
                ):

                    distance = swing_high - swing_low

                    setup_id += 1

                    active_setup = {
                        "id": setup_id,
                        "low": swing_low,
                        "high": swing_high,
                        "fib50": swing_high - distance * 0.50,
                        "fib618": swing_high - distance * 0.618,
                        "target100": swing_high,
                        "target127": swing_low + distance * 1.272,
                        "target161": swing_low + distance * 1.618
                    }

        if active_setup is None:
            continue

        fib = active_setup

        df.iloc[i, df.columns.get_loc("Fib50")] = fib["fib50"]
        df.iloc[i, df.columns.get_loc("Fib618")] = fib["fib618"]
        df.iloc[i, df.columns.get_loc("Target100")] = fib["target100"]
        df.iloc[i, df.columns.get_loc("Target127")] = fib["target127"]
        df.iloc[i, df.columns.get_loc("Target161")] = fib["target161"]

        trend = (
            df["EMA9"].iloc[i] >
            df["EMA21"].iloc[i]
        )

        # Price touches 50% area
        touch = (
            low[i] <= fib["fib50"] * 1.003
            and low[i] >= fib["fib50"] * 0.985
        )

        # Bullish confirmation
        bullish = (
            close[i] > open_price[i]
            and close[i] > fib["fib50"]
        )

        if (
            trend
            and touch
            and bullish
            and used_setup != fib["id"]
        ):

            df.iloc[
                i,
                df.columns.get_loc("EntrySignal")
            ] = True

            used_setup = fib["id"]

    # Next candle open execution
    df["BuyNext"] = (
        df["EntrySignal"].shift(1).fillna(False)
    )

    return df


# =====================================
# PORTFOLIO BACKTEST
# =====================================

def backtest(market):

    cash = float(CAPITAL)

    positions = {}
    closed = []
    history = []

    frames = []

    for symbol, data in market.items():

        df = prepare_signals(data)
        df["Symbol"] = symbol
        frames.append(df)

    if not frames:
        return None

    combined = pd.concat(frames).sort_index()

    for timestamp, group in combined.groupby(level=0):

        # ---------------------------------
        # EXIT EXISTING POSITIONS
        # ---------------------------------

        for symbol in list(positions.keys()):

            match = group[group["Symbol"] == symbol]

            if match.empty:
                continue

            row = match.iloc[0]
            pos = positions[symbol]

            exit_reason = None
            exit_price = None

            # SL gets priority if both SL and
            # target levels hit in same candle.

            if row["Open"] <= pos["sl"]:
                exit_price = float(row["Open"])
                exit_reason = "FIB 61.8 SL"

            elif row["Low"] <= pos["sl"]:
                exit_price = pos["sl"]
                exit_reason = "FIB 61.8 SL"

            else:

                for level, target_name in [
                    ("t100", "FIB 100"),
                    ("t127", "FIB 127.2"),
                    ("t161", "FIB 161.8")
                ]:

                    if (
                        pos[level] is not None
                        and row["High"] >= pos[level]
                    ):

                        exit_price = pos[level]
                        exit_reason = target_name
                        break

            if exit_price is not None:

                qty = pos["qty"]

                value = qty * exit_price
                fee = value * COST

                pnl = (
                    (exit_price - pos["entry"]) * qty
                    - pos["entry_fee"] * qty / pos["original_qty"]
                    - fee
                )

                cash += value - fee

                closed.append({

                    "Stock": symbol,
                    "Entry Date": pos["date"],
                    "Exit Date": timestamp,
                    "Entry Price": round(pos["entry"], 2),
                    "Exit Price": round(exit_price, 2),
                    "Quantity": qty,
                    "P&L": round(pnl, 2),
                    "Exit Reason": exit_reason

                })

                if exit_reason == "FIB 100":
                    pos["t100"] = None

                elif exit_reason == "FIB 127.2":
                    pos["t127"] = None

                elif exit_reason == "FIB 161.8":
                    pos["t161"] = None

                elif exit_reason == "FIB 61.8 SL":
                    del positions[symbol]
                    continue

                if (
                    symbol in positions
                    and pos["t100"] is None
                    and pos["t127"] is None
                    and pos["t161"] is None
                ):
                    del positions[symbol]

        # ---------------------------------
        # NEW BUY ORDERS
        # ---------------------------------

        for _, row in group.iterrows():

            symbol = row["Symbol"]

            if not bool(row["BuyNext"]):
                continue

            if symbol in positions:
                continue

            if len(positions) >= MAX_POSITIONS:
                break

            entry = float(row["Open"])

            if not np.isfinite(entry) or entry <= 0:
                continue

            fib50 = row["Fib50"]
            fib618 = row["Fib618"]

            if pd.isna(fib50) or pd.isna(fib618):
                continue

            if fib618 >= entry or fib50 <= 0:
                continue

            qty = math.floor(TRADE_SIZE / entry)

            if qty <= 0:
                continue

            investment = qty * entry
            fee = investment * COST

            if investment + fee > cash:
                continue

            cash -= investment + fee

            positions[symbol] = {

                "date": timestamp,
                "entry": entry,
                "qty": qty,
                "original_qty": qty,
                "entry_fee": fee,
                "sl": float(fib618),
                "t100": float(row["Target100"]),
                "t127": float(row["Target127"]),
                "t161": float(row["Target161"]),
                "investment": investment,
                "last": float(row["Close"])

            }

        # ---------------------------------
        # PARTIAL TARGET ALLOCATION
        # ---------------------------------

        # Each target closes one-third of the
        # original position. Remaining quantity
        # stays open until the next target.

        # ---------------------------------
        # MARK TO MARKET
        # ---------------------------------

        for symbol in list(positions.keys()):

            match = group[group["Symbol"] == symbol]

            if not match.empty:
                positions[symbol]["last"] = float(
                    match.iloc[0]["Close"]
                )

        market_value = sum(
            p["qty"] * p["last"]
            for p in positions.values()
        )

        equity = cash + market_value * (1 - COST)

        history.append({

            "Date": timestamp,
            "Cash": cash,
            "Market Value": market_value,
            "Equity": equity

        })

    # =====================================
    # OPEN POSITIONS
    # =====================================

    open_rows = []

    for symbol, p in positions.items():

        unrealised = (
            (p["last"] - p["entry"]) * p["qty"]
            - p["entry_fee"]
            - p["last"] * p["qty"] * COST
        )

        open_rows.append({

            "Stock": symbol,
            "Entry Date": p["date"],
            "Entry": round(p["entry"], 2),
            "Last Price": round(p["last"], 2),
            "Quantity": p["qty"],
            "SL 61.8": round(p["sl"], 2),
            "Target 100": round(p["t100"], 2) if p["t100"] else "Hit",
            "Target 127.2": round(p["t127"], 2) if p["t127"] else "Hit",
            "Target 161.8": round(p["t161"], 2) if p["t161"] else "Hit",
            "Unrealised P&L": round(unrealised, 2)

        })

    closed_df = pd.DataFrame(closed)
    open_df = pd.DataFrame(open_rows)
    hist_df = pd.DataFrame(history)

    final_equity = (
        hist_df["Equity"].iloc[-1]
        if not hist_df.empty else CAPITAL
    )

    realised = (
        closed_df["P&L"].sum()
        if not closed_df.empty else 0
    )

    unrealised = (
        open_df["Unrealised P&L"].sum()
        if not open_df.empty else 0
    )

    wins = (
        (closed_df["P&L"] > 0).sum()
        if not closed_df.empty else 0
    )

    losses = (
        (closed_df["P&L"] < 0).sum()
        if not closed_df.empty else 0
    )

    gp = (
        closed_df.loc[
            closed_df["P&L"] > 0, "P&L"
        ].sum()
        if not closed_df.empty else 0
    )

    gl = abs(
        closed_df.loc[
            closed_df["P&L"] < 0, "P&L"
        ].sum()
    ) if not closed_df.empty else 0

    pf = gp / gl if gl else (float("inf") if gp else 0)

    if not hist_df.empty:

        peak = hist_df["Equity"].cummax()

        dd = (
            (hist_df["Equity"] - peak) / peak
        ) * 100

        max_dd = dd.min()

    else:
        max_dd = 0

    return {

        "closed": closed_df,
        "open": open_df,
        "history": hist_df,
        "cash": cash,
        "realised": realised,
        "unrealised": unrealised,
        "equity": final_equity,
        "wins": wins,
        "losses": losses,
        "pf": pf,
        "max_dd": max_dd

    }


# =====================================
# STREAMLIT DASHBOARD
# =====================================

if st.button("RUN OCTOBER 2026 BACKTEST", type="primary"):

    try:

        with st.spinner("Loading NSE EQ universe..."):
            stocks = get_stocks()

        st.write("NSE EQ stocks found:", len(stocks))

        with st.spinner("Downloading historical data..."):
            market, failed = get_data(stocks)

        st.write("Stocks with usable data:", len(market))
        st.write("Stocks without usable data:", len(failed))

        with st.spinner("Running Fibonacci backtest..."):
            result = backtest(market)

        if result is None:
            st.error("No usable historical data found.")
            st.stop()

        st.success("Backtest completed.")

        st.header("Portfolio Summary")

        a, b, c = st.columns(3)

        a.metric("Initial Capital", "₹1,00,000")

        b.metric(
            "Final Equity",
            f"₹{result['equity']:,.2f}"
        )

        c.metric(
            "Net Portfolio Return",
            f"{(result['equity']/CAPITAL-1)*100:.2f}%"
        )

        a, b, c = st.columns(3)

        a.metric("Realised P&L", f"₹{result['realised']:,.2f}")
        b.metric("Unrealised P&L", f"₹{result['unrealised']:,.2f}")
        c.metric("Available Cash", f"₹{result['cash']:,.2f}")

        a, b, c = st.columns(3)

        a.metric("Closed Trade Records", len(result["closed"]))
        b.metric("Open Positions", len(result["open"]))
        c.metric("Winning Exits", result["wins"])

        a, b, c = st.columns(3)

        a.metric("Losing Exits", result["losses"])
        a.metric(
            "Profit Factor",
            "∞" if np.isinf(result["pf"]) else f"{result['pf']:.2f}"
        )
        c.metric("Maximum Drawdown", f"{result['max_dd']:.2f}%")

        st.divider()

        st.subheader("Open Positions - Month End")

        if not result["open"].empty:
            st.dataframe(
                result["open"],
                use_container_width=True
            )
        else:
            st.info("No open positions.")

        st.subheader("Closed Trade Records")

        if not result["closed"].empty:
            st.dataframe(
                result["closed"],
                use_container_width=True
            )
        else:
            st.info("No closed trades.")

        st.subheader("Equity Curve")

        if not result["history"].empty:

            st.line_chart(
                result["history"].set_index("Date")["Equity"]
            )

        st.subheader("Download Reports")

        st.download_button(
            "Download Closed Trades",
            result["closed"].to_csv(index=False),
            "closed_trades.csv",
            "text/csv"
        )

        st.download_button(
            "Download Open Positions",
            result["open"].to_csv(index=False),
            "open_positions.csv",
            "text/csv"
        )

        st.download_button(
            "Download Equity History",
            result["history"].to_csv(index=False),
            "equity_history.csv",
            "text/csv"
        )

    except Exception as e:

        st.error(f"Error: {e}")

st.caption(
    "KJ AI Trader | Fibonacci Research | "
    "Historical simulation only"
)
