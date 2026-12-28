
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import requests
import math
from io import StringIO

st.set_page_config(
    page_title="KJ AI Trader Fibonacci V11",
    layout="wide"
)

# ==============================
# V11 SETTINGS
# ==============================

CAPITAL = 100000.0
TRADE_SIZE = 25000.0
MAX_POSITIONS = 4
MAX_RISK = 1000.0
COST = 0.001

START = "2026-09-28"
END = "2026-12-29"

st.title("KJ AI Trader Fibonacci V11")
st.caption(
    "Historical paper backtest | Fib 78.6% only | "
    "No EMA filter | ₹1,000 maximum initial risk | "
    "Full exit at Target 1"
)

# ==============================
# NSE STOCK UNIVERSE
# ==============================

@st.cache_data(ttl=3600)
def get_stocks():
    url = (
        "https://archives.nseindia.com/content/equities/"
        "EQUITY_L.csv"
    )

    headers = {"User-Agent": "Mozilla/5.0"}

    response = requests.get(
        url,
        headers=headers,
        timeout=30
    )
    response.raise_for_status()

    df = pd.read_csv(StringIO(response.text))
    df.columns = df.columns.str.strip()

    symbols = (
        df["SYMBOL"]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
        .tolist()
    )

    return sorted(symbols)


# ==============================
# HISTORICAL DATA
# EMA9 AND EMA21 REMOVED
# ==============================

@st.cache_data(ttl=1800)
def get_data(symbol, start, end):

    ticker = symbol + ".NS"

    try:
        df = yf.download(
            ticker,
            start=start,
            end=end,
            interval="1h",
            auto_adjust=True,
            progress=False,
            threads=False
        )

        if df.empty:
            return pd.DataFrame()

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = df.loc[:, ~df.columns.duplicated()]
        df = df.dropna(
            subset=["Open", "High", "Low", "Close"]
        )

        return df

    except Exception:
        return pd.DataFrame()


# ==============================
# FIBONACCI SETUP
# ONLY 78.6% ENTRY
# ==============================

def get_setup(df, i):

    if i < 25:
        return None

    previous = df.iloc[i - 20:i]

    swing_high = float(previous["High"].max())
    swing_low = float(previous["Low"].min())

    difference = swing_high - swing_low

    if difference <= 0:
        return None

    buy_786 = swing_high - difference * 0.786

    target_1 = swing_high
    stop_loss = swing_low * 0.995

    if stop_loss >= buy_786:
        return None

    return {
        "swing_high": swing_high,
        "swing_low": swing_low,
        "buy": buy_786,
        "sl": stop_loss,
        "target": target_1
    }


# ==============================
# BACKTEST
# ==============================

def run_backtest(symbols):

    cash = CAPITAL
    positions = {}
    closed = []
    equity_history = []
    failed = []

    all_data = {}

    progress = st.progress(0)
    status = st.empty()

    # Download data
    for count, symbol in enumerate(symbols):

        status.write(
            f"Downloading {symbol} "
            f"({count + 1}/{len(symbols)})"
        )

        df = get_data(symbol, START, END)

        if df.empty or len(df) < 30:
            failed.append({
                "Stock": symbol,
                "Reason": "Insufficient data"
            })
        else:
            all_data[symbol] = df

        progress.progress(
            (count + 1) / max(len(symbols), 1)
        )

    status.write("Running V11 historical backtest...")

    events = []

    for symbol, df in all_data.items():

        for i in range(25, len(df)):
            events.append((
                df.index[i],
                symbol,
                i
            ))

    events.sort(key=lambda x: x[0])

    # Process candles chronologically
    for timestamp, symbol, i in events:

        df = all_data[symbol]
        row = df.iloc[i]

        # ======================
        # EXISTING POSITION EXIT
        # SL CHECKED FIRST
        # ======================

        if symbol in positions:

            pos = positions[symbol]

            if float(row["Low"]) <= pos["sl"]:

                exit_price = pos["sl"]
                qty = pos["qty"]

                gross = (
                    exit_price - pos["entry"]
                ) * qty

                exit_fee = (
                    exit_price * qty * COST
                )

                pnl = (
                    gross
                    - pos["entry_fee"]
                    - exit_fee
                )

                cash += (
                    exit_price * qty - exit_fee
                )

                closed.append({
                    "Stock": symbol,
                    "Entry Date": pos["date"],
                    "Exit Date": timestamp,
                    "Entry Price": pos["entry"],
                    "Exit Price": exit_price,
                    "Quantity": qty,
                    "Entry Fee": pos["entry_fee"],
                    "Exit Fee": exit_fee,
                    "P&L": pnl,
                    "Exit Reason": "SWING LOW SL",
                    "Initial Risk ₹": pos["risk"]
                })

                del positions[symbol]

            elif float(row["High"]) >= pos["target"]:

                exit_price = pos["target"]
                qty = pos["qty"]

                gross = (
                    exit_price - pos["entry"]
                ) * qty

                exit_fee = (
                    exit_price * qty * COST
                )

                pnl = (
                    gross
                    - pos["entry_fee"]
                    - exit_fee
                )

                cash += (
                    exit_price * qty - exit_fee
                )

                closed.append({
                    "Stock": symbol,
                    "Entry Date": pos["date"],
                    "Exit Date": timestamp,
                    "Entry Price": pos["entry"],
                    "Exit Price": exit_price,
                    "Quantity": qty,
                    "Entry Fee": pos["entry_fee"],
                    "Exit Fee": exit_fee,
                    "P&L": pnl,
                    "Exit Reason": "FIB 100 - FULL EXIT",
                    "Initial Risk ₹": pos["risk"]
                })

                del positions[symbol]

        # ======================
        # NEW POSITION ENTRY
        # NO EMA FILTER
        # ======================

        if (
            symbol not in positions
            and len(positions) < MAX_POSITIONS
        ):

            setup = get_setup(df, i)

            if setup is None:
                continue

            # Only Fib 78.6% price touch required
            if float(row["Low"]) > setup["buy"]:
                continue

            if float(row["High"]) < setup["buy"]:
                continue

            entry = min(
                float(row["Open"]),
                setup["buy"]
            )

            risk_per_share = (
                entry - setup["sl"]
            )

            if risk_per_share <= 0:
                continue

            risk_qty = math.floor(
                MAX_RISK / risk_per_share
            )

            capital_qty = math.floor(
                TRADE_SIZE / entry
            )

            qty = min(
                risk_qty,
                capital_qty
            )

            if qty <= 0:
                continue

            investment = entry * qty
            entry_fee = investment * COST

            if investment + entry_fee > cash:
                continue

            initial_risk = (
                risk_per_share * qty
            )

            if initial_risk > MAX_RISK:
                continue

            cash -= investment + entry_fee

            positions[symbol] = {
                "date": timestamp,
                "entry": entry,
                "qty": qty,
                "sl": setup["sl"],
                "target": setup["target"],
                "entry_fee": entry_fee,
                "risk": initial_risk
            }

        # ======================
        # EQUITY RECORD
        # ======================

        market_value = 0.0

        for stock, pos in positions.items():

            stock_df = all_data[stock]

            available = stock_df.loc[
                stock_df.index <= timestamp
            ]

            if available.empty:
                continue

            current_price = float(
                available["Close"].iloc[-1]
            )

            market_value += (
                current_price * pos["qty"]
            )

        equity_history.append({
            "Date": timestamp,
            "Cash": cash,
            "Market Value": market_value,
            "Equity": cash + market_value
        })

    # ==============================
    # OPEN POSITIONS
    # ==============================

    open_rows = []

    for symbol, pos in positions.items():

        last_price = float(
            all_data[symbol]["Close"].iloc[-1]
        )

        unrealised = (
            last_price - pos["entry"]
        ) * pos["qty"] - pos["entry_fee"]

        open_rows.append({
            "Stock": symbol,
            "Entry Date": pos["date"],
            "Entry Price": pos["entry"],
            "Last Price": last_price,
            "Quantity": pos["qty"],
            "Stop Loss": pos["sl"],
            "Target 1": pos["target"],
            "Initial Risk ₹": pos["risk"],
            "Unrealised P&L": unrealised
        })

    closed_df = pd.DataFrame(closed)
    open_df = pd.DataFrame(open_rows)
    equity_df = pd.DataFrame(equity_history)
    failed_df = pd.DataFrame(failed)

    realised = (
        closed_df["P&L"].sum()
        if not closed_df.empty else 0.0
    )

    unrealised = (
        open_df["Unrealised P&L"].sum()
        if not open_df.empty else 0.0
    )

    final_market_value = sum(
        float(all_data[s]["Close"].iloc[-1]) * p["qty"]
        for s, p in positions.items()
    )

    final_equity = cash + final_market_value

    gross_profit = (
        closed_df.loc[
            closed_df["P&L"] > 0, "P&L"
        ].sum()
        if not closed_df.empty else 0.0
    )

    gross_loss = abs(
        closed_df.loc[
            closed_df["P&L"] < 0, "P&L"
        ].sum()
    ) if not closed_df.empty else 0.0

    pf = (
        gross_profit / gross_loss
        if gross_loss > 0 else np.nan
    )

    if not equity_df.empty:

        equity_df["Peak"] = (
            equity_df["Equity"].cummax()
        )

        equity_df["Drawdown %"] = (
            equity_df["Equity"]
            / equity_df["Peak"] - 1
        ) * 100

        max_dd = equity_df["Drawdown %"].min()

    else:
        max_dd = 0.0

    summary = {
        "Initial Capital": CAPITAL,
        "Final Equity": final_equity,
        "Net Portfolio Return %": (
            final_equity / CAPITAL - 1
        ) * 100,
        "Realised P&L": realised,
        "Unrealised P&L": unrealised,
        "Available Cash": cash,
        "Market Value": final_market_value,
        "Closed Records": len(closed_df),
        "Open Positions": len(open_df),
        "Winning Exits": (
            int((closed_df["P&L"] > 0).sum())
            if not closed_df.empty else 0
        ),
        "Losing Exits": (
            int((closed_df["P&L"] < 0).sum())
            if not closed_df.empty else 0
        ),
        "Profit Factor": pf,
        "Maximum Drawdown %": max_dd
    }

    return (
        summary,
        closed_df,
        open_df,
        equity_df,
        failed_df
    )


# ==============================
# USER INTERFACE
# ==============================

try:

    stocks = get_stocks()

    st.write(
        f"NSE equity symbols available: {len(stocks)}"
    )

    selected = st.multiselect(
        "Select stocks to test",
        options=stocks,
        default=[
            s for s in [
                "RELIANCE",
                "TCS",
                "INFY",
                "SBIN",
                "LT",
                "HDFCBANK",
                "SUNPHARMA"
            ] if s in stocks
        ]
    )

    if st.button(
        "Run V11 Backtest",
        type="primary",
        key="run_v11_backtest"
    ):

        if not selected:
            st.error("Please select at least one stock.")

        else:

            (
                summary,
                closed_df,
                open_df,
                equity_df,
                failed_df
            ) = run_backtest(selected)

            st.session_state["v11_summary"] = summary
            st.session_state["v11_closed"] = closed_df
            st.session_state["v11_open"] = open_df
            st.session_state["v11_equity"] = equity_df
            st.session_state["v11_failed"] = failed_df

    if "v11_summary" in st.session_state:

        summary = st.session_state["v11_summary"]
        closed_df = st.session_state["v11_closed"]
        open_df = st.session_state["v11_open"]
        equity_df = st.session_state["v11_equity"]
        failed_df = st.session_state["v11_failed"]

        st.header("Portfolio Summary")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Initial Capital",
            f"₹{summary['Initial Capital']:,.2f}"
        )

        c2.metric(
            "Final Equity",
            f"₹{summary['Final Equity']:,.2f}"
        )

        c3.metric(
            "Net Return",
            f"{summary['Net Portfolio Return %']:.2f}%"
        )

        summary_df = pd.DataFrame(
            list(summary.items()),
            columns=["Metric", "Value"]
        )

        st.dataframe(
            summary_df,
            use_container_width=True
        )

        st.subheader("Closed Trades")
        st.dataframe(
            closed_df,
            use_container_width=True
        )

        with st.expander("Copy Closed Trades Data"):
            st.code(
                closed_df.to_csv(index=False),
                language="text"
            )

        st.download_button(
            "Download Closed Trades CSV",
            data=closed_df.to_csv(index=False).encode("utf-8"),
            file_name="closed_trades_v11.csv",
            mime="text/csv"
        )

        st.subheader("Open Positions")
        st.dataframe(
            open_df,
            use_container_width=True
        )

        with st.expander("Copy Open Positions Data"):
            st.code(
                open_df.to_csv(index=False),
                language="text"
            )

        st.download_button(
            "Download Open Positions CSV",
            data=open_df.to_csv(index=False).encode("utf-8"),
            file_name="open_positions_v11.csv",
            mime="text/csv"
        )

        st.subheader("Equity History")
        st.dataframe(
            equity_df,
            use_container_width=True
        )

        with st.expander("Copy Equity History Data"):
            st.code(
                equity_df.to_csv(index=False),
                language="text"
            )

        st.download_button(
            "Download Equity History CSV",
            data=equity_df.to_csv(index=False).encode("utf-8"),
            file_name="equity_history_v11.csv",
            mime="text/csv"
        )

        st.subheader("Failed Stocks")
        st.dataframe(
            failed_df,
            use_container_width=True
        )

        st.download_button(
            "Download Failed Stocks CSV",
            data=failed_df.to_csv(index=False).encode("utf-8"),
            file_name="failed_stocks_v11.csv",
            mime="text/csv"
        )

except Exception as e:
    st.error(f"Application error: {e}")
