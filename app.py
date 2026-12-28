
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import requests
import math
from io import StringIO

st.set_page_config(
    page_title="KJ AI Trader Fibonacci V3",
    layout="wide"
)

# =====================================
# CONFIGURATION
# =====================================

CAPITAL = 100000.0
TRADE_SIZE = 20000.0
MAX_POSITIONS = 5
COST = 0.001

START = "2026-10-01"
END = "2026-11-01"

# Fibonacci 80% retracement is the
# ultimate stop-loss level.
SL_LEVEL = 0.80

LEVELS = {
    "50": 0.50,
    "61.8": 0.618,
    "78.6": 0.786
}

TARGETS = [
    ("t100", "FIB 100", 1.000),
    ("t127", "FIB 127.2", 1.272),
    ("t161", "FIB 161.8", 1.618)
]

st.title("KJ AI Trader | Fibonacci V3")
st.caption("NSE Historical Paper Backtesting | October 2026")

st.info(
    "EMA 9/21 | BUY: Fib 50%, 61.8%, 78.6% | "
    "SL: Fib 80% | Targets: 100%, 127.2%, 161.8%"
)

# =====================================
# NSE STOCK UNIVERSE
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

                    required = [
                        "Open", "High", "Low",
                        "Close", "Volume"
                    ]

                    df = df[required].dropna()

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

    return result, sorted(set(failed))


# =====================================
# INDICATORS AND FIBONACCI SETUPS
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

    columns = [
        "Fib50", "Fib618", "Fib786",
        "Fib80", "Target100",
        "Target127", "Target161"
    ]

    for col in columns:
        df[col] = np.nan

    df["SetupID"] = 0

    df["Buy50"] = False
    df["Buy618"] = False
    df["Buy786"] = False

    last_low = None
    active_setup = None
    setup_id = 0

    highs = df["High"].values
    lows = df["Low"].values

    for i in range(4, len(df)):

        center = i - 2

        # Confirmed pivot low
        if lows[center] <= min(lows[i-4:i+1]):

            last_low = (
                center,
                float(lows[center])
            )

        # Confirmed pivot high
        if highs[center] >= max(highs[i-4:i+1]):

            if last_low is not None:

                low_index, swing_low = last_low
                swing_high = float(highs[center])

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
                        "fib786": swing_high - distance * 0.786,

                        "fib80": swing_high - distance * 0.80,

                        "target100": swing_high,
                        "target127": swing_low + distance * 1.272,
                        "target161": swing_low + distance * 1.618

                    }

        if active_setup is None:
            continue

        fib = active_setup

        df.iloc[i, df.columns.get_loc("SetupID")] = fib["id"]

        mapping = {
            "Fib50": "fib50",
            "Fib618": "fib618",
            "Fib786": "fib786",
            "Fib80": "fib80",
            "Target100": "target100",
            "Target127": "target127",
            "Target161": "target161"
        }

        for column, key in mapping.items():

            df.iloc[
                i,
                df.columns.get_loc(column)
            ] = fib[key]

        # EMA trend filter
        trend = (
            df["EMA9"].iloc[i] >
            df["EMA21"].iloc[i]
        )

        if not trend:
            continue

        # All three levels are independent.
        # Actual execution is handled by backtest.

        df.iloc[
            i,
            df.columns.get_loc("Buy50")
        ] = (
            lows[i] <= fib["fib50"]
        )

        df.iloc[
            i,
            df.columns.get_loc("Buy618")
        ] = (
            lows[i] <= fib["fib618"]
        )

        df.iloc[
            i,
            df.columns.get_loc("Buy786")
        ] = (
            lows[i] <= fib["fib786"]
        )

    return df


# =====================================
# PORTFOLIO ACCOUNTING
# =====================================

def close_lot(
    cash,
    position,
    lot,
    qty,
    exit_price,
    timestamp,
    reason,
    closed
):

    qty = min(int(qty), int(lot["remaining_qty"]))

    if qty <= 0:
        return cash

    previous_qty = lot["remaining_qty"]

    allocated_entry_fee = (
        lot["entry_fee_remaining"]
        * qty / previous_qty
    )

    exit_value = qty * exit_price
    exit_fee = exit_value * COST

    pnl = (
        (exit_price - lot["entry"]) * qty
        - allocated_entry_fee
        - exit_fee
    )

    cash += exit_value - exit_fee

    closed.append({

        "Stock": position["symbol"],
        "Setup ID": position["setup_id"],
        "Entry Level": lot["level"],

        "Entry Date": lot["date"],
        "Exit Date": timestamp,

        "Entry Price": round(lot["entry"], 2),
        "Exit Price": round(exit_price, 2),

        "Quantity": qty,

        "Gross P&L": round(
            (exit_price - lot["entry"]) * qty,
            2
        ),

        "Entry Fee": round(allocated_entry_fee, 2),
        "Exit Fee": round(exit_fee, 2),

        "P&L": round(pnl, 2),

        "Exit Reason": reason

    })

    lot["remaining_qty"] -= qty

    lot["entry_fee_remaining"] -= allocated_entry_fee

    return cash


# =====================================
# PORTFOLIO BACKTEST
# =====================================

def backtest(market):

    cash = CAPITAL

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

    # =================================
    # MAIN TIMELINE
    # =================================

    for timestamp, group in combined.groupby(level=0):

        # ---------------------------------
        # 1. UPDATE AND EXIT OLD POSITIONS
        # ---------------------------------

        for symbol in list(positions.keys()):

            match = group[group["Symbol"] == symbol]

            if match.empty:
                continue

            row = match.iloc[0]

            pos = positions[symbol]

            pos["last"] = float(row["Close"])

            # Conservative priority:
            # Stop-loss before profit targets.

            if float(row["Low"]) <= pos["sl"]:

                if float(row["Open"]) <= pos["sl"]:
                    exit_price = float(row["Open"])
                else:
                    exit_price = pos["sl"]

                for lot in pos["lots"]:

                    cash = close_lot(
                        cash,
                        pos,
                        lot,
                        lot["remaining_qty"],
                        exit_price,
                        timestamp,
                        "FIB 80% STOP LOSS",
                        closed
                    )

                del positions[symbol]

                continue

            # ---------------------------------
            # PARTIAL TARGET EXITS
            # ---------------------------------

            for target_key, target_name, fraction in TARGETS:

                if target_key in pos["target_hits"]:
                    continue

                target_price = pos[target_key]

                if float(row["High"]) < target_price:
                    continue

                if float(row["Open"]) > target_price:
                    exit_price = float(row["Open"])
                else:
                    exit_price = target_price

                for lot in pos["lots"]:

                    if lot["remaining_qty"] <= 0:
                        continue

                    if target_key == "t100":
                        qty = lot["target_qty"][0]

                    elif target_key == "t127":
                        qty = lot["target_qty"][1]

                    else:
                        qty = lot["target_qty"][2]

                    cash = close_lot(
                        cash,
                        pos,
                        lot,
                        qty,
                        exit_price,
                        timestamp,
                        target_name,
                        closed
                    )

                pos["target_hits"].add(target_key)

            # Remove fully closed position

            total_remaining = sum(
                lot["remaining_qty"]
                for lot in pos["lots"]
            )

            if total_remaining <= 0:
                del positions[symbol]

        # ---------------------------------
        # 2. NEW BUY ORDERS
        # ---------------------------------

        for _, row in group.iterrows():

            symbol = row["Symbol"]

            setup_id = int(row["SetupID"])

            if setup_id <= 0:
                continue

            if not (
                row["EMA9"] > row["EMA21"]
            ):
                continue

            # Do not replace an existing setup.
            if symbol in positions:

                if positions[symbol]["setup_id"] != setup_id:
                    continue

                pos = positions[symbol]

            else:

                if len(positions) >= MAX_POSITIONS:
                    continue

                pos = {

                    "symbol": symbol,
                    "setup_id": setup_id,

                    "sl": float(row["Fib80"]),

                    "t100": float(row["Target100"]),
                    "t127": float(row["Target127"]),
                    "t161": float(row["Target161"]),

                    "lots": [],
                    "used_levels": set(),
                    "target_hits": set(),

                    "last": float(row["Close"])

                }

                if not np.isfinite(pos["sl"]):
                    continue

            if not np.isfinite(pos["sl"]):
                continue

            # Do not buy if opening price is
            # already below the stop-loss.

            open_price = float(row["Open"])

            if open_price <= pos["sl"]:
                continue

            # ---------------------------------
            # THREE INDEPENDENT BUY LEVELS
            # ---------------------------------

            buy_levels = [
                ("50", "Buy50", "Fib50"),
                ("61.8", "Buy618", "Fib618"),
                ("78.6", "Buy786", "Fib786")
            ]

            for level_name, signal_col, fib_col in buy_levels:

                if not bool(row[signal_col]):
                    continue

                if level_name in pos["used_levels"]:
                    continue

                fib_price = row[fib_col]

                if pd.isna(fib_price):
                    continue

                fib_price = float(fib_price)

                # Price must touch the level.
                if float(row["Low"]) > fib_price:
                    continue

                # Better execution if market gaps
                # below the limit entry level.

                if open_price <= fib_price:
                    entry = open_price
                else:
                    entry = fib_price

                # Never enter below the SL.
                if entry <= pos["sl"]:
                    continue

                qty = math.floor(
                    TRADE_SIZE / (entry * (1 + COST))
                )

                if qty <= 0:
                    continue

                investment = qty * entry
                entry_fee = investment * COST

                if investment + entry_fee > cash:
                    continue

                cash -= investment + entry_fee

                base = qty // 3

                target_qty = [
                    math.ceil(qty / 3),
                    base,
                    qty - math.ceil(qty / 3) - base
                ]

                lot = {

                    "level": level_name,

                    "date": timestamp,
                    "entry": entry,

                    "original_qty": qty,
                    "remaining_qty": qty,

                    "entry_fee_remaining": entry_fee,

                    "target_qty": target_qty

                }

                pos["lots"].append(lot)

                pos["used_levels"].add(level_name)

            if pos["lots"]:
                positions[symbol] = pos

        # ---------------------------------
        # 3. SAME-CANDLE STOP CHECK
        # ---------------------------------

        # If a candle touches all buy levels
        # and subsequently touches SL, the
        # conservative simulation exits.

        for symbol in list(positions.keys()):

            match = group[group["Symbol"] == symbol]

            if match.empty:
                continue

            row = match.iloc[0]

            pos = positions[symbol]

            if float(row["Low"]) <= pos["sl"]:

                exit_price = pos["sl"]

                for lot in pos["lots"]:

                    cash = close_lot(
                        cash,
                        pos,
                        lot,
                        lot["remaining_qty"],
                        exit_price,
                        timestamp,
                        "FIB 80% STOP LOSS",
                        closed
                    )

                del positions[symbol]

        # ---------------------------------
        # 4. MARK TO MARKET
        # ---------------------------------

        for symbol in list(positions.keys()):

            match = group[group["Symbol"] == symbol]

            if not match.empty:

                positions[symbol]["last"] = float(
                    match.iloc[0]["Close"]
                )

        market_value = 0.0

        for pos in positions.values():

            market_value += sum(
                lot["remaining_qty"] * pos["last"]
                for lot in pos["lots"]
            )

        estimated_exit_fee = market_value * COST

        equity = cash + market_value - estimated_exit_fee

        history.append({

            "Date": timestamp,

            "Cash": cash,

            "Market Value": market_value,

            "Estimated Exit Fee": estimated_exit_fee,

            "Equity": equity

        })

    # =====================================
    # FINAL OPEN POSITIONS
    # =====================================

    open_rows = []

    unrealised_total = 0.0

    for symbol, pos in positions.items():

        total_qty = 0
        total_investment = 0
        total_entry_fees = 0

        for lot in pos["lots"]:

            qty = lot["remaining_qty"]

            if qty <= 0:
                continue

            total_qty += qty

            total_investment += qty * lot["entry"]

            total_entry_fees += lot["entry_fee_remaining"]

        if total_qty <= 0:
            continue

        last = pos["last"]

        market_value = total_qty * last

        exit_fee = market_value * COST

        unrealised = (
            market_value
            - total_investment
            - total_entry_fees
            - exit_fee
        )

        unrealised_total += unrealised

        open_rows.append({

            "Stock": symbol,

            "Setup ID": pos["setup_id"],

            "Entry Levels": ", ".join(
                sorted(pos["used_levels"])
            ),

            "Quantity": total_qty,

            "Average Entry": round(
                total_investment / total_qty,
                2
            ),

            "Last Price": round(last, 2),

            "Market Value": round(market_value, 2),

            "SL 80%": round(pos["sl"], 2),

            "Target 100": round(pos["t100"], 2),

            "Target 127.2": round(pos["t127"], 2),

            "Target 161.8": round(pos["t161"], 2),

            "Unrealised P&L": round(unrealised, 2)

        })

    # =====================================
    # FINAL ACCOUNTING
    # =====================================

    closed_df = pd.DataFrame(closed)

    open_df = pd.DataFrame(open_rows)

    hist_df = pd.DataFrame(history)

    if closed_df.empty:
        realised = 0.0
    else:
        realised = float(closed_df["P&L"].sum())

    if open_df.empty:
        unrealised = 0.0
    else:
        unrealised = float(open_df["Unrealised P&L"].sum())

    # Equity calculated independently
    # from actual cash and market value.

    market_value = sum(
        p["last"] * sum(
            lot["remaining_qty"]
            for lot in p["lots"]
        )
        for p in positions.values()
    )

    final_exit_fee = market_value * COST

    final_equity = (
        cash + market_value - final_exit_fee
    )

    # Independent reconciliation

    expected_equity = (
        CAPITAL + realised + unrealised
    )

    reconciliation_difference = (
        final_equity - expected_equity
    )

    wins = (
        int((closed_df["P&L"] > 0).sum())
        if not closed_df.empty else 0
    )

    losses = (
        int((closed_df["P&L"] < 0).sum())
        if not closed_df.empty else 0
    )

    gross_profit = (
        float(
            closed_df.loc[
                closed_df["P&L"] > 0, "P&L"
            ].sum()
        )
        if not closed_df.empty else 0.0
    )

    gross_loss = abs(
        float(
            closed_df.loc[
                closed_df["P&L"] < 0, "P&L"
            ].sum()
        )
    ) if not closed_df.empty else 0.0

    if gross_loss > 0:
        pf = gross_profit / gross_loss
    elif gross_profit > 0:
        pf = float("inf")
    else:
        pf = 0.0

    if not hist_df.empty:

        peak = hist_df["Equity"].cummax()

        dd = (
            (hist_df["Equity"] - peak) / peak
        ) * 100

        max_dd = float(dd.min())

    else:
        max_dd = 0.0

    return {

        "closed": closed_df,
        "open": open_df,
        "history": hist_df,

        "cash": cash,

        "market_value": market_value,

        "realised": realised,
        "unrealised": unrealised,

        "equity": final_equity,

        "expected_equity": expected_equity,

        "reconciliation": reconciliation_difference,

        "wins": wins,
        "losses": losses,

        "pf": pf,

        "max_dd": max_dd

    }


# =====================================
# DASHBOARD
# =====================================

if st.button(
    "RUN OCTOBER 2026 BACKTEST",
    type="primary"
):

    try:

        with st.spinner("Loading NSE EQ universe..."):

            stocks = get_stocks()

        st.write(
            "NSE EQ stocks found:",
            len(stocks)
        )

        with st.spinner("Downloading historical data..."):

            market, failed = get_data(stocks)

        st.write(
            "Stocks with usable data:",
            len(market)
        )

        st.write(
            "Stocks without usable data:",
            len(failed)
        )

        with st.spinner("Running Fibonacci backtest..."):

            result = backtest(market)

        if result is None:
            st.error("No usable historical data found.")
            st.stop()

        st.success("Backtest completed.")

        # =================================
        # PORTFOLIO SUMMARY
        # =================================

        st.header("Portfolio Summary")

        a, b, c = st.columns(3)

        a.metric(
            "Initial Capital",
            f"₹{CAPITAL:,.2f}"
        )

        b.metric(
            "Final Equity",
            f"₹{result['equity']:,.2f}"
        )

        c.metric(
            "Net Portfolio Return",
            f"{(result['equity']/CAPITAL-1)*100:.2f}%"
        )

        a, b, c = st.columns(3)

        a.metric(
            "Realised P&L",
            f"₹{result['realised']:,.2f}"
        )

        b.metric(
            "Unrealised P&L",
            f"₹{result['unrealised']:,.2f}"
        )

        c.metric(
            "Available Cash",
            f"₹{result['cash']:,.2f}"
        )

        a, b, c = st.columns(3)

        a.metric(
            "Market Value",
            f"₹{result['market_value']:,.2f}"
        )

        b.metric(
            "Closed Trade Records",
            len(result["closed"])
        )

        c.metric(
            "Open Positions",
            len(result["open"])
        )

        a, b, c = st.columns(3)

        a.metric(
            "Winning Exits",
            result["wins"]
        )

        b.metric(
            "Losing Exits",
            result["losses"]
        )

        c.metric(
            "Profit Factor",
            "∞" if np.isinf(result["pf"])
            else f"{result['pf']:.2f}"
        )

        st.metric(
            "Maximum Drawdown",
            f"{result['max_dd']:.2f}%"
        )

        # =================================
        # ACCOUNTING AUDIT
        # =================================

        st.divider()

        st.header("Portfolio Accounting Audit")

        st.write(
            "Equity = Available Cash + Market Value "
            "- Estimated Exit Charges"
        )

        st.write(
            f"Final Equity: ₹{result['equity']:,.2f}"
        )

        st.write(
            "Capital + Realised P&L + Unrealised P&L: "
            f"₹{result['expected_equity']:,.2f}"
        )

        difference = abs(result["reconciliation"])

        if difference < 0.02:

            st.success(
                "Accounting reconciled successfully. "
                f"Difference: ₹{difference:.4f}"
            )

        else:

            st.error(
                "Accounting mismatch detected: "
                f"₹{difference:.2f}"
            )

        # =================================
        # OPEN POSITIONS
        # =================================

        st.divider()

        st.subheader("Open Positions - Month End")

        if not result["open"].empty:

            st.dataframe(
                result["open"],
                use_container_width=True
            )

        else:

            st.info("No open positions.")

        # =================================
        # CLOSED TRADES
        # =================================

        st.subheader("Closed Trade Records")

        if not result["closed"].empty:

            st.dataframe(
                result["closed"],
                use_container_width=True
            )

        else:

            st.info("No closed trades.")

        # =================================
        # EQUITY CURVE
        # =================================

        st.subheader("Equity Curve")

        if not result["history"].empty:

            st.line_chart(
                result["history"].set_index("Date")["Equity"]
            )

        # =================================
        # DOWNLOAD REPORTS
        # =================================

        st.divider()

        st.subheader("Download Reports")

        st.download_button(
            "Download Closed Trades",
            result["closed"].to_csv(index=False),
            "closed_trades_v3.csv",
            "text/csv"
        )

        st.download_button(
            "Download Open Positions",
            result["open"].to_csv(index=False),
            "open_positions_v3.csv",
            "text/csv"
        )

        st.download_button(
            "Download Equity History",
            result["history"].to_csv(index=False),
            "equity_history_v3.csv",
            "text/csv"
        )

        st.download_button(
            "Download Failed Stocks",
            pd.DataFrame({
                "Failed Stock": failed
            }).to_csv(index=False),
            "failed_stocks_v3.csv",
            "text/csv"
        )

    except Exception as e:

        st.error(f"Error: {e}")

st.caption(
    "KJ AI Trader V3 | Fibonacci Scale-In Research | "
    "Historical paper simulation only"
)
