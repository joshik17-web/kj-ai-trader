
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import requests
import math
from io import StringIO

st.set_page_config(
    page_title="KJ AI Trader Fibonacci V4",
    layout="wide"
)

CAPITAL = 100000.0
TRADE_SIZE = 20000.0
MAX_POSITIONS = 5
COST = 0.001

START = "2026-10-01"
END = "2026-11-01"

st.title("KJ AI Trader | Fibonacci V4")
st.caption("Optimized NSE Historical Paper Backtesting | October 2026")

st.info(
    "EMA 9/21 | BUY 50%, 61.8%, 78.6% | "
    "SL 80% | Targets 100%, 127.2%, 161.8%"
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

    r = requests.get(
        url,
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=30
    )

    r.raise_for_status()

    df = pd.read_csv(StringIO(r.text))

    df.columns = df.columns.str.strip().str.upper()

    df["SERIES"] = df["SERIES"].astype(str).str.strip()

    return sorted(
        df.loc[df["SERIES"] == "EQ", "SYMBOL"]
        .dropna().astype(str).str.strip().unique().tolist()
    )


# =====================================
# HISTORICAL DATA
# =====================================

@st.cache_data(ttl=3600, show_spinner=False)
def get_data(stocks):

    result = {}
    failed = []

    batches = [
        stocks[i:i + 30]
        for i in range(0, len(stocks), 30)
    ]

    progress = st.progress(0)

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

                    df = df[
                        ["Open", "High", "Low", "Close", "Volume"]
                    ].dropna()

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
            (batch_no + 1) / max(1, len(batches))
        )

    progress.empty()

    return result, sorted(set(failed))


# =====================================
# SIGNAL PREPARATION
# =====================================

def prepare_signals(data):

    df = data.copy()

    df["EMA9"] = df["Close"].ewm(
        span=9, adjust=False
    ).mean()

    df["EMA21"] = df["Close"].ewm(
        span=21, adjust=False
    ).mean()

    # Use previous completed candle for trend.
    df["Trend"] = (
        df["EMA9"].shift(1) >
        df["EMA21"].shift(1)
    )

    cols = [
        "Fib50", "Fib618", "Fib786",
        "Fib80", "Target100",
        "Target127", "Target161"
    ]

    for col in cols:
        df[col] = np.nan

    df["SetupID"] = 0

    df["Buy50"] = False
    df["Buy618"] = False
    df["Buy786"] = False

    last_low = None
    active = None
    setup_id = 0

    highs = df["High"].to_numpy()
    lows = df["Low"].to_numpy()

    for i in range(4, len(df)):

        center = i - 2
        new_setup = False

        if lows[center] <= np.min(lows[i-4:i+1]):

            last_low = (
                center,
                float(lows[center])
            )

        if highs[center] >= np.max(highs[i-4:i+1]):

            if last_low is not None:

                low_index, swing_low = last_low
                swing_high = float(highs[center])

                if center > low_index and swing_high > swing_low:

                    distance = swing_high - swing_low

                    setup_id += 1

                    active = {

                        "id": setup_id,

                        "fib50": swing_high - distance * 0.50,
                        "fib618": swing_high - distance * 0.618,
                        "fib786": swing_high - distance * 0.786,

                        "fib80": swing_high - distance * 0.80,

                        "target100": swing_high,
                        "target127": swing_low + distance * 1.272,
                        "target161": swing_low + distance * 1.618

                    }

                    new_setup = True

        if active is None or new_setup:
            continue

        df.iloc[i, df.columns.get_loc("SetupID")] = active["id"]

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
                i, df.columns.get_loc(column)
            ] = active[key]

        if not bool(df["Trend"].iloc[i]):
            continue

        # Each level has its own entry trigger.
        df.iloc[i, df.columns.get_loc("Buy50")] = (
            lows[i] <= active["fib50"]
        )

        df.iloc[i, df.columns.get_loc("Buy618")] = (
            lows[i] <= active["fib618"]
        )

        df.iloc[i, df.columns.get_loc("Buy786")] = (
            lows[i] <= active["fib786"]
        )

    return df


# =====================================
# CLOSE TRADE LOT
# =====================================

def close_lot(cash, pos, lot, qty, price, timestamp, reason, closed):

    qty = min(int(qty), int(lot["remaining"]))

    if qty <= 0:
        return cash

    old_qty = lot["remaining"]

    entry_fee = (
        lot["fee_remaining"] * qty / old_qty
    )

    exit_value = qty * price
    exit_fee = exit_value * COST

    pnl = (
        (price - lot["entry"]) * qty
        - entry_fee
        - exit_fee
    )

    cash += exit_value - exit_fee

    closed.append({

        "Stock": pos["symbol"],
        "Setup ID": pos["setup"],
        "Entry Level": lot["level"],

        "Entry Date": lot["date"],
        "Exit Date": timestamp,

        "Entry Price": round(lot["entry"], 2),
        "Exit Price": round(price, 2),

        "Quantity": qty,

        "Entry Fee": round(entry_fee, 2),
        "Exit Fee": round(exit_fee, 2),

        "P&L": round(pnl, 2),

        "Exit Reason": reason

    })

    lot["remaining"] -= qty
    lot["fee_remaining"] -= entry_fee

    return cash


# =====================================
# FAST PORTFOLIO BACKTEST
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

    # Process each timestamp once.
    # Build one dictionary for direct stock lookup.

    for timestamp, group in combined.groupby(level=0, sort=True):

        rows = {
            row.Symbol: row
            for row in group.itertuples()
        }

        # =================================
        # EXISTING POSITION EXITS
        # =================================

        for symbol in list(positions.keys()):

            row = rows.get(symbol)

            if row is None:
                continue

            pos = positions[symbol]

            pos["last"] = float(row.Close)

            # Stop-loss has priority.

            if float(row.Low) <= pos["sl"]:

                if float(row.Open) <= pos["sl"]:
                    exit_price = float(row.Open)
                else:
                    exit_price = pos["sl"]

                for lot in pos["lots"]:

                    cash = close_lot(
                        cash,
                        pos,
                        lot,
                        lot["remaining"],
                        exit_price,
                        timestamp,
                        "FIB 80% SL",
                        closed
                    )

                del positions[symbol]
                continue

            # Target partial exits.

            targets = [
                ("t100", "FIB 100", 0),
                ("t127", "FIB 127.2", 1),
                ("t161", "FIB 161.8", 2)
            ]

            for key, name, target_index in targets:

                if key in pos["hits"]:
                    continue

                target = pos[key]

                if float(row.High) < target:
                    continue

                if float(row.Open) >= target:
                    exit_price = float(row.Open)
                else:
                    exit_price = target

                for lot in pos["lots"]:

                    if lot["remaining"] <= 0:
                        continue

                    qty = lot["target_qty"][target_index]

                    cash = close_lot(
                        cash,
                        pos,
                        lot,
                        qty,
                        exit_price,
                        timestamp,
                        name,
                        closed
                    )

                pos["hits"].add(key)

            remaining = sum(
                lot["remaining"]
                for lot in pos["lots"]
            )

            if remaining <= 0:
                del positions[symbol]

        # =================================
        # NEW BUY ORDERS
        # =================================

        for symbol, row in rows.items():

            setup = int(row.SetupID)

            if setup <= 0:
                continue

            if not bool(row.Trend):
                continue

            if symbol in positions:

                pos = positions[symbol]

                if pos["setup"] != setup:
                    continue

            else:

                if len(positions) >= MAX_POSITIONS:
                    continue

                pos = {

                    "symbol": symbol,
                    "setup": setup,

                    "sl": float(row.Fib80),

                    "t100": float(row.Target100),
                    "t127": float(row.Target127),
                    "t161": float(row.Target161),

                    "lots": [],
                    "used": set(),
                    "hits": set(),

                    "last": float(row.Close)

                }

                if not np.isfinite(pos["sl"]):
                    continue

            # If SL is already breached in this
            # candle, do not initiate new buys.

            if float(row.Low) <= pos["sl"]:
                continue

            levels = [
                ("50", row.Buy50, row.Fib50),
                ("61.8", row.Buy618, row.Fib618),
                ("78.6", row.Buy786, row.Fib786)
            ]

            for name, signal, fib_price in levels:

                if not bool(signal):
                    continue

                if name in pos["used"]:
                    continue

                if pd.isna(fib_price):
                    continue

                fib_price = float(fib_price)

                if float(row.Low) > fib_price:
                    continue

                entry = min(float(row.Open), fib_price)

                if entry <= pos["sl"] or entry <= 0:
                    continue

                qty = math.floor(
                    TRADE_SIZE / (entry * (1 + COST))
                )

                if qty <= 0:
                    continue

                investment = qty * entry
                fee = investment * COST

                if investment + fee > cash:
                    continue

                cash -= investment + fee

                first = math.ceil(qty / 3)
                second = qty // 3
                third = qty - first - second

                pos["lots"].append({

                    "level": name,
                    "date": timestamp,
                    "entry": entry,

                    "remaining": qty,

                    "fee_remaining": fee,

                    "target_qty": [
                        first, second, third
                    ]

                })

                pos["used"].add(name)

            if pos["lots"]:
                positions[symbol] = pos

        # =================================
        # MARK TO MARKET
        # =================================

        market_value = 0.0

        for symbol, pos in positions.items():

            row = rows.get(symbol)

            if row is not None:
                pos["last"] = float(row.Close)

            qty = sum(
                lot["remaining"]
                for lot in pos["lots"]
            )

            market_value += qty * pos["last"]

        estimated_exit_fee = market_value * COST

        equity = (
            cash + market_value - estimated_exit_fee
        )

        history.append({

            "Date": timestamp,
            "Cash": cash,
            "Market Value": market_value,
            "Equity": equity

        })

    # =====================================
    # FINAL OPEN POSITIONS
    # =====================================

    open_rows = []

    for symbol, pos in positions.items():

        qty = sum(
            lot["remaining"]
            for lot in pos["lots"]
        )

        invested = sum(
            lot["entry"] * lot["remaining"]
            for lot in pos["lots"]
        )

        entry_fees = sum(
            lot["fee_remaining"]
            for lot in pos["lots"]
        )

        last = pos["last"]

        value = qty * last

        exit_fee = value * COST

        unrealised = (
            value - invested - entry_fees - exit_fee
        )

        open_rows.append({

            "Stock": symbol,
            "Setup ID": pos["setup"],

            "Entry Levels": ", ".join(
                sorted(pos["used"])
            ),

            "Quantity": qty,

            "Average Entry": round(invested / qty, 2),

            "Last Price": round(last, 2),

            "Market Value": round(value, 2),

            "SL 80%": round(pos["sl"], 2),

            "Target 100": round(pos["t100"], 2),
            "Target 127.2": round(pos["t127"], 2),
            "Target 161.8": round(pos["t161"], 2),

            "Unrealised P&L": round(unrealised, 2)

        })

    closed_df = pd.DataFrame(closed)
    open_df = pd.DataFrame(open_rows)
    hist_df = pd.DataFrame(history)

    realised = (
        float(closed_df["P&L"].sum())
        if not closed_df.empty else 0.0
    )

    unrealised = (
        float(open_df["Unrealised P&L"].sum())
        if not open_df.empty else 0.0
    )

    market_value = sum(
        p["last"] * sum(
            lot["remaining"] for lot in p["lots"]
        )
        for p in positions.values()
    )

    final_equity = cash + market_value - market_value * COST

    expected_equity = CAPITAL + realised + unrealised

    difference = final_equity - expected_equity

    wins = (
        int((closed_df["P&L"] > 0).sum())
        if not closed_df.empty else 0
    )

    losses = (
        int((closed_df["P&L"] < 0).sum())
        if not closed_df.empty else 0
    )

    gp = (
        float(closed_df.loc[
            closed_df["P&L"] > 0, "P&L"
        ].sum())
        if not closed_df.empty else 0.0
    )

    gl = abs(
        float(closed_df.loc[
            closed_df["P&L"] < 0, "P&L"
        ].sum())
    ) if not closed_df.empty else 0.0

    pf = (
        gp / gl if gl > 0
        else float("inf") if gp > 0
        else 0.0
    )

    if not hist_df.empty:

        peak = hist_df["Equity"].cummax()

        max_dd = float(
            (
                (hist_df["Equity"] - peak) / peak
            ).min() * 100
        )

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
        "difference": difference,

        "wins": wins,
        "losses": losses,

        "pf": pf,
        "max_dd": max_dd

    }


# =====================================
# DASHBOARD
# =====================================

if st.button("RUN OCTOBER 2026 BACKTEST", type="primary"):

    try:

        with st.spinner("Loading NSE universe..."):
            stocks = get_stocks()

        st.write("NSE EQ stocks found:", len(stocks))

        with st.spinner("Loading historical data (cached where available)..."):

            market, failed = get_data(stocks)

        st.write("Stocks with usable data:", len(market))
        st.write("Stocks without usable data:", len(failed))

        with st.spinner("Optimized portfolio backtesting..."):

            result = backtest(market)

        if result is None:
            st.error("No usable historical data.")
            st.stop()

        st.success("Backtest completed.")

        st.header("Portfolio Summary")

        a, b, c = st.columns(3)

        a.metric("Initial Capital", f"₹{CAPITAL:,.2f}")
        b.metric("Final Equity", f"₹{result['equity']:,.2f}")

        c.metric(
            "Net Portfolio Return",
            f"{(result['equity'] / CAPITAL - 1) * 100:.2f}%"
        )

        a, b, c = st.columns(3)

        a.metric("Realised P&L", f"₹{result['realised']:,.2f}")
        b.metric("Unrealised P&L", f"₹{result['unrealised']:,.2f}")
        c.metric("Available Cash", f"₹{result['cash']:,.2f}")

        a, b, c = st.columns(3)

        a.metric("Market Value", f"₹{result['market_value']:,.2f}")
        b.metric("Closed Trade Records", len(result["closed"]))
        c.metric("Open Positions", len(result["open"]))

        a, b, c = st.columns(3)

        a.metric("Winning Exits", result["wins"])
        b.metric("Losing Exits", result["losses"])

        c.metric(
            "Profit Factor",
            "∞" if np.isinf(result["pf"])
            else f"{result['pf']:.2f}"
        )

        st.metric(
            "Maximum Drawdown",
            f"{result['max_dd']:.2f}%"
        )

        st.divider()

        st.subheader("Accounting Reconciliation")

        st.write(
            f"Final Equity: ₹{result['equity']:,.2f}"
        )

        st.write(
            f"Capital + Realised + Unrealised: "
            f"₹{result['expected_equity']:,.2f}"
        )

        if abs(result["difference"]) < 0.02:
            st.success(
                f"Accounting reconciled. Difference: "
                f"₹{result['difference']:.4f}"
            )
        else:
            st.error(
                f"Accounting mismatch: "
                f"₹{result['difference']:,.2f}"
            )

        st.divider()

        st.subheader("Open Positions")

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
            "closed_trades_v4.csv",
            "text/csv"
        )

        st.download_button(
            "Download Open Positions",
            result["open"].to_csv(index=False),
            "open_positions_v4.csv",
            "text/csv"
        )

        st.download_button(
            "Download Equity History",
            result["history"].to_csv(index=False),
            "equity_history_v4.csv",
            "text/csv"
        )

        st.download_button(
            "Download Failed Stocks",
            pd.DataFrame({
                "Failed Stock": failed
            }).to_csv(index=False),
            "failed_stocks_v4.csv",
            "text/csv"
        )

    except Exception as e:

        st.error(f"Error: {e}")

st.caption(
    "KJ AI Trader V4 | Optimized Fibonacci Paper Backtesting"
)
