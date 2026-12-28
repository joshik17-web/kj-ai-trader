
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import requests
import math
from io import StringIO

st.set_page_config(
    page_title="KJ AI Trader Fibonacci V8",
    layout="wide"
)

CAPITAL = 100000.0
TRADE_SIZE = 20000.0
MAX_POSITIONS = 5
COST = 0.001

SL_BUFFER_PCT = 0.005

START = "2026-10-01"
END = "2026-11-01"

RECOVERY_LOOKAHEAD = 5

st.title("KJ AI Trader | Fibonacci V8")

st.caption(
    "61.8% & 78.6% Entries | "
    "50-25-25 Target Booking | SL Diagnostics"
)

st.info(
    "EMA 9/21 | BUY 61.8%, 78.6% | "
    "SL below original swing low | "
    "Targets: 50% at 100%, 25% at 127.2%, "
    "remaining 25% at 161.8%"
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
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
        .tolist()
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
    status = st.empty()

    for batch_no, batch in enumerate(batches):

        status.write(
            f"Downloading batch {batch_no + 1}/{len(batches)}"
        )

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
    status.empty()

    return result, sorted(set(failed))


# =====================================
# SIGNAL PREPARATION
# =====================================

def prepare_signals(data):

    df = data.copy()

    highs = df["High"].to_numpy(dtype=float)
    lows = df["Low"].to_numpy(dtype=float)

    ema9 = df["Close"].ewm(
        span=9,
        adjust=False
    ).mean().to_numpy()

    ema21 = df["Close"].ewm(
        span=21,
        adjust=False
    ).mean().to_numpy()

    trend = np.roll(ema9 > ema21, 1)
    trend[0] = False

    n = len(df)

    fib618 = np.full(n, np.nan)
    fib786 = np.full(n, np.nan)

    swing_low_arr = np.full(n, np.nan)
    stop_loss = np.full(n, np.nan)

    target100 = np.full(n, np.nan)
    target127 = np.full(n, np.nan)
    target161 = np.full(n, np.nan)

    setup_ids = np.zeros(n, dtype=np.int32)

    buy618 = np.zeros(n, dtype=bool)
    buy786 = np.zeros(n, dtype=bool)

    last_low = None
    active = None
    setup_id = 0

    for i in range(4, n):

        center = i - 2
        new_setup = False

        # Confirmed swing low

        if lows[center] <= np.min(lows[i - 4:i + 1]):

            last_low = (
                center,
                float(lows[center])
            )

        # Confirmed swing high

        if highs[center] >= np.max(highs[i - 4:i + 1]):

            if last_low is not None:

                low_index, swing_low = last_low
                swing_high = float(highs[center])

                if (
                    center > low_index
                    and swing_high > swing_low
                ):

                    distance = swing_high - swing_low

                    setup_id += 1

                    sl = swing_low * (1 - SL_BUFFER_PCT)

                    active = {

                        "id": setup_id,

                        "swing_low": swing_low,
                        "sl": sl,

                        "fib618": swing_high - distance * 0.618,
                        "fib786": swing_high - distance * 0.786,

                        "target100": swing_high,
                        "target127": swing_low + distance * 1.272,
                        "target161": swing_low + distance * 1.618

                    }

                    new_setup = True

        if active is None or new_setup:
            continue

        setup_ids[i] = active["id"]

        fib618[i] = active["fib618"]
        fib786[i] = active["fib786"]

        swing_low_arr[i] = active["swing_low"]
        stop_loss[i] = active["sl"]

        target100[i] = active["target100"]
        target127[i] = active["target127"]
        target161[i] = active["target161"]

        if not trend[i]:
            continue

        buy618[i] = lows[i] <= active["fib618"]
        buy786[i] = lows[i] <= active["fib786"]

    df["EMA9"] = ema9
    df["EMA21"] = ema21
    df["Trend"] = trend

    df["SetupID"] = setup_ids

    df["Fib618"] = fib618
    df["Fib786"] = fib786

    df["SwingLow"] = swing_low_arr
    df["StopLoss"] = stop_loss

    df["Target100"] = target100
    df["Target127"] = target127
    df["Target161"] = target161

    df["Buy618"] = buy618
    df["Buy786"] = buy786

    return df


# =====================================
# CLOSE LOT
# =====================================

def close_lot(
    cash,
    pos,
    lot,
    qty,
    price,
    timestamp,
    reason,
    closed,
    diagnostics=None
):

    qty = min(
        int(qty),
        int(lot["remaining"])
    )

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

    record = {

        "Stock": pos["symbol"],
        "Setup ID": pos["setup"],
        "Entry Level": lot["level"],

        "Entry Date": lot["date"],
        "Exit Date": timestamp,

        "Entry Price": float(lot["entry"]),
        "Exit Price": float(price),

        "Quantity": qty,

        "Entry Fee": float(entry_fee),
        "Exit Fee": float(exit_fee),

        "P&L": float(pnl),

        "Exit Reason": reason

    }

    if diagnostics:
        record.update(diagnostics)

    closed.append(record)

    lot["remaining"] -= qty
    lot["fee_remaining"] -= entry_fee

    return cash


# =====================================
# SL RECOVERY ANALYSIS
# =====================================

def add_recovery_diagnostics(closed_df, market):

    if closed_df.empty:
        return closed_df

    df = closed_df.copy()

    df["Recovery Candles Available"] = np.nan
    df["Recovery 5 Bars Max High"] = np.nan
    df["Recovered Entry in 5 Bars"] = np.nan
    df["Recovered T1 in 5 Bars"] = np.nan

    sl_mask = df["Exit Reason"] == "SWING LOW SL"

    for idx in df.index[sl_mask]:

        trade = df.loc[idx]

        symbol = trade["Stock"]
        stock_data = market.get(symbol)

        if stock_data is None:
            continue

        try:

            exit_time = pd.Timestamp(trade["Exit Date"])

            location = stock_data.index.get_indexer(
                [exit_time]
            )[0]

            if location < 0:
                continue

            future = stock_data.iloc[
                location + 1:
                location + 1 + RECOVERY_LOOKAHEAD
            ]

            if future.empty:
                df.at[idx, "Recovery Candles Available"] = 0
                df.at[idx, "Recovered Entry in 5 Bars"] = False
                df.at[idx, "Recovered T1 in 5 Bars"] = False
                continue

            max_high = float(future["High"].max())

            entry_price = float(trade["Entry Price"])
            target1 = float(trade["Target 1 Price"])

            df.at[idx, "Recovery Candles Available"] = len(future)
            df.at[idx, "Recovery 5 Bars Max High"] = max_high

            df.at[idx, "Recovered Entry in 5 Bars"] = (
                max_high >= entry_price
            )

            df.at[idx, "Recovered T1 in 5 Bars"] = (
                max_high >= target1
            )

        except Exception:
            continue

    return df


# =====================================
# PORTFOLIO BACKTEST
# =====================================

def backtest(market):

    cash = CAPITAL

    positions = {}
    closed = []
    history = []

    frames = []

    prep_progress = st.progress(0)
    prep_status = st.empty()

    total_stocks = len(market)

    for count, (symbol, data) in enumerate(market.items(), 1):

        df = prepare_signals(data)
        df["Symbol"] = symbol

        frames.append(df)

        if count % 25 == 0 or count == total_stocks:

            prep_progress.progress(
                count / max(1, total_stocks)
            )

            prep_status.write(
                f"Preparing signals: {count}/{total_stocks}"
            )

    prep_progress.empty()
    prep_status.empty()

    if not frames:
        return None

    combined = pd.concat(
        frames,
        axis=0,
        copy=False
    ).sort_index()

    del frames

    grouped = combined.groupby(
        level=0,
        sort=True
    )

    total_times = combined.index.nunique()

    progress = st.progress(0)
    status = st.empty()

    for time_no, (timestamp, group) in enumerate(grouped, 1):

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

            # Update each lot's progress before exit checks.

            for lot in pos["lots"]:

                if lot["remaining"] > 0:

                    lot["bars_held"] += 1

                    lot["max_high"] = max(
                        lot["max_high"],
                        float(row.High)
                    )

            # =================================
            # STOP LOSS
            # =================================

            if float(row.Low) <= pos["sl"]:

                if float(row.Open) <= pos["sl"]:
                    exit_price = float(row.Open)
                else:
                    exit_price = pos["sl"]

                candle_high = float(row.High)

                same_candle_t1 = (
                    candle_high >= pos["t100"]
                )

                same_candle_t2 = (
                    candle_high >= pos["t127"]
                )

                same_candle_t3 = (
                    candle_high >= pos["t161"]
                )

                if same_candle_t3:
                    highest_target = "FIB 161.8"
                elif same_candle_t2:
                    highest_target = "FIB 127.2"
                elif same_candle_t1:
                    highest_target = "FIB 100"
                else:
                    highest_target = "NONE"

                for lot in pos["lots"]:

                    if lot["remaining"] <= 0:
                        continue

                    entry = float(lot["entry"])
                    sl = float(pos["sl"])

                    risk_per_share = entry - sl

                    risk_pct = (
                        risk_per_share / entry * 100
                        if entry > 0
                        else 0.0
                    )

                    max_high = float(lot["max_high"])

                    max_favourable_pct = (
                        (max_high - entry) / entry * 100
                        if entry > 0
                        else 0.0
                    )

                    diagnostics = {

                        "Swing Low": float(pos["swing_low"]),
                        "Stop Loss Price": sl,

                        "Target 1 Price": float(pos["t100"]),

                        "Risk Per Share": risk_per_share,
                        "Initial Risk %": risk_pct,

                        "Initial Lot Quantity": int(lot["original_qty"]),
                        "Initial Lot Risk ₹": (
                            risk_per_share * lot["original_qty"]
                        ),

                        "Bars Held": int(lot["bars_held"]),

                        "Max High Before SL": max_high,
                        "Max Favorable Move %": max_favourable_pct,

                        "SL Same Candle As Entry": (
                            timestamp == lot["date"]
                        ),

                        "T1 Hit Earlier": bool(
                            lot["t1_hit_before"]
                        ),

                        "SL & T1 Same Candle": same_candle_t1,

                        "SL & Any Target Same Candle": (
                            same_candle_t1
                            or same_candle_t2
                            or same_candle_t3
                        ),

                        "Highest Target Touched On SL Candle": (
                            highest_target
                        )

                    }

                    cash = close_lot(
                        cash,
                        pos,
                        lot,
                        lot["remaining"],
                        exit_price,
                        timestamp,
                        "SWING LOW SL",
                        closed,
                        diagnostics
                    )

                del positions[symbol]
                continue

            # =================================
            # TARGET PARTIAL EXITS
            # =================================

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

            # If T1 was reached on a previous non-SL candle,
            # retain that information for any later SL.

            if float(row.High) >= pos["t100"]:

                for lot in pos["lots"]:
                    lot["t1_hit_before"] = True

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

                if not np.isfinite(row.StopLoss):
                    continue

                pos = {

                    "symbol": symbol,
                    "setup": setup,

                    "swing_low": float(row.SwingLow),
                    "sl": float(row.StopLoss),

                    "t100": float(row.Target100),
                    "t127": float(row.Target127),
                    "t161": float(row.Target161),

                    "lots": [],
                    "used": set(),
                    "hits": set(),

                    "last": float(row.Close)

                }

            # Do not enter if stop has already been breached.

            if float(row.Low) <= pos["sl"]:
                continue

            levels = [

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

                entry = min(
                    float(row.Open),
                    fib_price
                )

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

                # Exact 50% / 25% / remaining 25%

                first = math.ceil(qty * 0.50)
                second = math.floor(qty * 0.25)
                third = qty - first - second

                pos["lots"].append({

                    "level": name,
                    "date": timestamp,
                    "entry": entry,

                    "remaining": qty,
                    "original_qty": qty,

                    "fee_remaining": fee,

                    "target_qty": [
                        first,
                        second,
                        third
                    ],

                    "max_high": entry,
                    "bars_held": 0,

                    "t1_hit_before": False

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

        equity = (
            cash + market_value - market_value * COST
        )

        history.append({

            "Date": timestamp,
            "Cash": cash,
            "Market Value": market_value,
            "Equity": equity

        })

        update_every = max(
            1,
            total_times // 100
        )

        if (
            time_no % update_every == 0
            or time_no == total_times
        ):

            progress.progress(
                time_no / max(1, total_times)
            )

            status.write(
                f"Backtesting: {time_no}/{total_times} candles | "
                f"Open positions: {len(positions)} | "
                f"Closed records: {len(closed)}"
            )

    progress.empty()
    status.empty()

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

            "Average Entry": invested / qty,
            "Last Price": last,
            "Market Value": value,

            "Swing Low": pos["swing_low"],
            "Stop Loss": pos["sl"],

            "Target 100": pos["t100"],
            "Target 127.2": pos["t127"],
            "Target 161.8": pos["t161"],

            "Unrealised P&L": unrealised

        })

    closed_df = pd.DataFrame(closed)

    # Add post-SL recovery information.
    closed_df = add_recovery_diagnostics(
        closed_df,
        market
    )

    open_df = pd.DataFrame(open_rows)
    hist_df = pd.DataFrame(history)

    realised = (
        float(closed_df["P&L"].sum())
        if not closed_df.empty
        else 0.0
    )

    unrealised = (
        float(open_df["Unrealised P&L"].sum())
        if not open_df.empty
        else 0.0
    )

    market_value = sum(
        p["last"] * sum(
            lot["remaining"]
            for lot in p["lots"]
        )
        for p in positions.values()
    )

    final_equity = (
        cash + market_value - market_value * COST
    )

    expected_equity = (
        CAPITAL + realised + unrealised
    )

    difference = final_equity - expected_equity

    wins = (
        int((closed_df["P&L"] > 0).sum())
        if not closed_df.empty
        else 0
    )

    losses = (
        int((closed_df["P&L"] < 0).sum())
        if not closed_df.empty
        else 0
    )

    gp = (
        float(
            closed_df.loc[
                closed_df["P&L"] > 0,
                "P&L"
            ].sum()
        )
        if not closed_df.empty
        else 0.0
    )

    gl = abs(
        float(
            closed_df.loc[
                closed_df["P&L"] < 0,
                "P&L"
            ].sum()
        )
    ) if not closed_df.empty else 0.0

    pf = (
        gp / gl
        if gl > 0
        else float("inf")
        if gp > 0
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
# SL DIAGNOSTIC TABLES
# =====================================

def make_sl_reports(closed_df):

    if closed_df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    sl_df = closed_df[
        closed_df["Exit Reason"] == "SWING LOW SL"
    ].copy()

    if sl_df.empty:
        return sl_df, pd.DataFrame(), pd.DataFrame()

    entry_summary = (
        sl_df.groupby("Entry Level")
        .agg(
            SL_Exits=("P&L", "count"),
            SL_PnL=("P&L", "sum"),
            Average_Risk_Pct=("Initial Risk %", "mean"),
            Average_Max_Favourable_Pct=(
                "Max Favorable Move %",
                "mean"
            ),
            T1_Hit_Earlier=("T1 Hit Earlier", "sum"),
            SL_T1_Same_Candle=(
                "SL & T1 Same Candle",
                "sum"
            ),
            Recovered_Entry_5_Bars=(
                "Recovered Entry in 5 Bars",
                "sum"
            ),
            Recovered_T1_5_Bars=(
                "Recovered T1 in 5 Bars",
                "sum"
            )
        )
        .reset_index()
    )

    stock_summary = (
        sl_df.groupby("Stock")
        .agg(
            SL_Exits=("P&L", "count"),
            SL_PnL=("P&L", "sum"),
            Average_Risk_Pct=("Initial Risk %", "mean"),
            Average_Max_Favourable_Pct=(
                "Max Favorable Move %",
                "mean"
            ),
            T1_Hit_Earlier=("T1 Hit Earlier", "sum"),
            Recovered_Entry_5_Bars=(
                "Recovered Entry in 5 Bars",
                "sum"
            )
        )
        .reset_index()
        .sort_values("SL_PnL")
    )

    candle_summary = pd.DataFrame({

        "Diagnostic": [

            "SL on same candle as entry",
            "T1 touched on earlier candle before SL",
            "SL and T1 touched on same candle",
            "SL and any target touched on same candle",
            "Recovered entry within next 5 candles",
            "Recovered T1 within next 5 candles"

        ],

        "Count": [

            int(sl_df["SL Same Candle As Entry"].sum()),

            int(sl_df["T1 Hit Earlier"].sum()),

            int(sl_df["SL & T1 Same Candle"].sum()),

            int(sl_df["SL & Any Target Same Candle"].sum()),

            int(
                sl_df["Recovered Entry in 5 Bars"]
                .fillna(False)
                .astype(bool)
                .sum()
            ),

            int(
                sl_df["Recovered T1 in 5 Bars"]
                .fillna(False)
                .astype(bool)
                .sum()
            )

        ]

    })

    entry_summary.columns = [
        str(c).replace("_", " ")
        for c in entry_summary.columns
    ]

    stock_summary.columns = [
        str(c).replace("_", " ")
        for c in stock_summary.columns
    ]

    return sl_df, entry_summary, stock_summary, candle_summary


# =====================================
# DASHBOARD
# =====================================

if st.button(
    "RUN OCTOBER 2026 BACKTEST",
    type="primary"
):

    try:

        with st.spinner("Loading NSE universe..."):
            stocks = get_stocks()

        st.write("NSE EQ stocks found:", len(stocks))

        with st.spinner("Loading historical data..."):
            market, failed = get_data(stocks)

        st.write("Stocks with usable data:", len(market))
        st.write("Stocks without usable data:", len(failed))

        result = backtest(market)

        if result is None:
            st.error("No usable historical data.")
            st.stop()

        st.success("V8 Backtest completed.")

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
            f"{(result['equity'] / CAPITAL - 1) * 100:.2f}%"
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

        a.metric("Winning Exits", result["wins"])
        b.metric("Losing Exits", result["losses"])

        c.metric(
            "Profit Factor",
            "∞"
            if np.isinf(result["pf"])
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
            "Capital + Realised + Unrealised: "
            f"₹{result['expected_equity']:,.2f}"
        )

        if abs(result["difference"]) < 0.02:

            st.success(
                "Accounting reconciled. Difference: "
                f"₹{result['difference']:.4f}"
            )

        else:

            st.error(
                "Accounting mismatch: "
                f"₹{result['difference']:,.2f}"
            )

        st.divider()

        # =================================
        # SL DIAGNOSTICS
        # =================================

        st.header("Stop Loss Diagnostics")

        (
            sl_df,
            entry_summary,
            stock_summary,
            candle_summary
        ) = make_sl_reports(result["closed"])

        if not sl_df.empty:

            st.subheader("61.8% vs 78.6% SL Comparison")

            st.dataframe(
                entry_summary.round(2),
                use_container_width=True
            )

            st.subheader("SL Behaviour Summary")

            st.dataframe(
                candle_summary,
                use_container_width=True
            )

            st.subheader("Stock-wise SL Analysis")

            st.dataframe(
                stock_summary.round(2),
                use_container_width=True
            )

            st.subheader("Individual SL Records")

            sl_columns = [

                "Stock",
                "Entry Level",
                "Entry Date",
                "Exit Date",
                "Entry Price",
                "Stop Loss Price",
                "Risk Per Share",
                "Initial Risk %",
                "Initial Lot Risk ₹",
                "Bars Held",
                "Max High Before SL",
                "Max Favorable Move %",
                "T1 Hit Earlier",
                "SL & T1 Same Candle",
                "Highest Target Touched On SL Candle",
                "Recovery 5 Bars Max High",
                "Recovered Entry in 5 Bars",
                "Recovered T1 in 5 Bars",
                "P&L"

            ]

            available_columns = [
                c for c in sl_columns
                if c in sl_df.columns
            ]

            st.dataframe(
                sl_df[available_columns].round(2),
                use_container_width=True
            )

            st.download_button(
                "Download SL Diagnostics",
                sl_df.to_csv(index=False),
                "sl_diagnostics_v8.csv",
                "text/csv"
            )

        else:

            st.info("No stop-loss exits were recorded.")

        st.divider()

        # =================================
        # OPEN POSITIONS
        # =================================

        st.subheader("Open Positions")

        if not result["open"].empty:

            st.dataframe(
                result["open"].round(2),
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
                result["closed"].round(2),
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

        st.subheader("Download Reports")

        st.download_button(
            "Download Closed Trades",
            result["closed"].to_csv(index=False),
            "closed_trades_v8.csv",
            "text/csv"
        )

        st.download_button(
            "Download Open Positions",
            result["open"].to_csv(index=False),
            "open_positions_v8.csv",
            "text/csv"
        )

        st.download_button(
            "Download Equity History",
            result["history"].to_csv(index=False),
            "equity_history_v8.csv",
            "text/csv"
        )

        st.download_button(
            "Download Failed Stocks",
            pd.DataFrame({
                "Failed Stock": failed
            }).to_csv(index=False),
            "failed_stocks_v8.csv",
            "text/csv"
        )

    except Exception as e:

        st.error(f"Error: {e}")

st.caption(
    "KJ AI Trader V8 | 61.8% & 78.6% Entries | "
    "50-25-25 Target Booking | SL Diagnostics | "
    "Paper Backtesting"
)
