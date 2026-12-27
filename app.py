import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
import io
import zipfile

# KJ AI Trader 11.21
# Historical virtual research only. No broker connection or live orders.

st.set_page_config(page_title="KJ AI Trader 11.21", page_icon="📈", layout="wide")
st.title("📈 KJ AI Trader 11.21 — Strategy Research & Execution Audit")
st.caption("November 2026 historical virtual simulation only | No broker connection or live orders")

TEST_START_DATE = pd.Timestamp("2026-11-01")
TEST_END_DATE = pd.Timestamp("2026-11-30")

# Preserve the exact 11.20 four-stock universe for a fair version-to-version comparison.
STOCKS = {
    "RELIANCE": "RELIANCE.NS",
    "SBI": "SBIN.NS",
    "BHARTI AIRTEL": "BHARTIARTL.NS",
    "SUN PHARMA": "SUNPHARMA.NS"
}

# Original 11.20 tests are retained unchanged.
TESTS = {
    "OLD BASELINE": ("OLD", "old"),
    "OLD 2-CLOSE": ("OLD", "old_2close"),
    "OLD EMA50": ("OLD", "old_ema50"),
    "NEW BASELINE": ("NEW", "new"),
    "NEW EMA50": ("NEW", "new_ema50"),
    "HYBRID BASELINE": ("HYBRID", "hybrid"),

    # New research families. Each uses next-available-open execution.
    "MOMENTUM BREAKOUT": ("BREAKOUT", "new_ema50"),
    "PULLBACK CONTINUATION": ("PULLBACK", "new_ema50"),
    "TREND MOMENTUM": ("MOMENTUM", "new_ema50")
}
COSTS = [10, 20, 30]


def show_table(title, frame):
    st.subheader(title)
    if frame is None or frame.empty:
        st.info("No records.")
        return
    st.dataframe(frame, use_container_width=True, hide_index=True)
    with st.expander("Copy table as text"):
        st.code(frame.to_string(index=False), language=None)


def pf_text(value):
    if not np.isfinite(value):
        return "∞"
    return f"{value:.2f}"


def indicators(raw):
    d = raw.copy()
    for n in (20, 50, 200):
        d[f"EMA{n}"] = d.Close.ewm(span=n, adjust=False).mean()

    delta = d.Close.diff()
    up, down = delta.clip(lower=0), -delta.clip(upper=0)
    avg_up = up.ewm(alpha=1/14, adjust=False).mean()
    avg_down = down.ewm(alpha=1/14, adjust=False).mean().replace(0, np.nan)
    d["RSI"] = 100 - 100 / (1 + avg_up / avg_down)

    tr = pd.concat([
        d.High - d.Low,
        (d.High - d.Close.shift()).abs(),
        (d.Low - d.Close.shift()).abs()
    ], axis=1).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1/14, adjust=False).mean()
    d["VolumeRatio"] = d.Volume / d.Volume.rolling(20).mean().replace(0, np.nan)
    d["EMA50_Rising"] = d.EMA50 > d.EMA50.shift(5)

    # Prior 20-session high excludes the current bar to avoid look-ahead.
    d["Prior20High"] = d.High.rolling(20).max().shift(1)
    d["Return63"] = d.Close.pct_change(63)
    d["PriorClose"] = d.Close.shift(1)

    return d.replace([np.inf, -np.inf], np.nan).dropna()


@st.cache_data(ttl=3600)
def load_data(symbol):
    d = yf.download(
        symbol, period="10y", interval="1d",
        auto_adjust=True, progress=False, threads=False
    )
    if d is None or d.empty:
        return pd.DataFrame()

    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)

    cols = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in d.columns for c in cols):
        return pd.DataFrame()

    d = d[cols].apply(pd.to_numeric, errors="coerce").dropna()
    d.index = pd.to_datetime(d.index)
    if getattr(d.index, "tz", None) is not None:
        d.index = d.index.tz_localize(None)

    return indicators(d) if len(d) > 260 else pd.DataFrame()


def make_signals(d, entry_strategy, exit_mode):
    below20 = d.Close < d.EMA20
    two_below20 = below20 & below20.shift(1).fillna(False)

    trend = (
        (d.Close > d.EMA200) &
        (d.Close > d.EMA50) &
        (d.EMA20 > d.EMA50) &
        (d.EMA50 > d.EMA200) &
        d.EMA50_Rising &
        d.RSI.between(52, 67) &
        (d.VolumeRatio >= 0.9)
    )

    old_checks = {
        "Close > EMA200": d.Close > d.EMA200,
        "EMA20 > EMA50": d.EMA20 > d.EMA50,
        "EMA50 > EMA200": d.EMA50 > d.EMA200,
        "RSI 50-68": d.RSI.between(50, 68),
        "VolumeRatio >= 0.8": d.VolumeRatio >= 0.8
    }

    new_checks = {
        "Close > EMA200": d.Close > d.EMA200,
        "Close > EMA50": d.Close > d.EMA50,
        "EMA20 > EMA50": d.EMA20 > d.EMA50,
        "EMA50 > EMA200": d.EMA50 > d.EMA200,
        "EMA50 Rising": d.EMA50_Rising,
        "RSI 52-67": d.RSI.between(52, 67),
        "VolumeRatio >= 0.9": d.VolumeRatio >= 0.9
    }

    if entry_strategy == "OLD":
        buy = pd.Series(True, index=d.index)
        for condition in old_checks.values():
            buy &= condition
        active_checks = old_checks

    elif entry_strategy in ("NEW", "HYBRID"):
        buy = trend.copy()
        active_checks = new_checks

    elif entry_strategy == "BREAKOUT":
        breakout_checks = {
            "Close > EMA200": d.Close > d.EMA200,
            "EMA50 > EMA200": d.EMA50 > d.EMA200,
            "EMA50 Rising": d.EMA50_Rising,
            "Close > Prior 20-Day High": d.Close > d.Prior20High,
            "RSI 55-75": d.RSI.between(55, 75),
            "VolumeRatio >= 1.0": d.VolumeRatio >= 1.0
        }
        buy = pd.Series(True, index=d.index)
        for condition in breakout_checks.values():
            buy &= condition
        active_checks = breakout_checks

    elif entry_strategy == "PULLBACK":
        pullback_checks = {
            "Close > EMA200": d.Close > d.EMA200,
            "EMA50 > EMA200": d.EMA50 > d.EMA200,
            "EMA50 Rising": d.EMA50_Rising,
            "Low <= EMA20": d.Low <= d.EMA20,
            "Close > EMA20": d.Close > d.EMA20,
            "RSI 50-68": d.RSI.between(50, 68)
        }
        buy = pd.Series(True, index=d.index)
        for condition in pullback_checks.values():
            buy &= condition
        active_checks = pullback_checks

    else:  # MOMENTUM
        momentum_checks = {
            "Close > EMA200": d.Close > d.EMA200,
            "EMA50 > EMA200": d.EMA50 > d.EMA200,
            "EMA50 Rising": d.EMA50_Rising,
            "63-Day Return > 0": d.Return63 > 0,
            "RSI 50-72": d.RSI.between(50, 72),
            "VolumeRatio >= 0.8": d.VolumeRatio >= 0.8
        }
        buy = pd.Series(True, index=d.index)
        for condition in momentum_checks.values():
            buy &= condition
        active_checks = momentum_checks

    if exit_mode == "old":
        sell = below20 | (d.RSI < 45)
    elif exit_mode == "old_2close":
        sell = two_below20 | (d.RSI < 45)
    elif exit_mode == "old_ema50":
        sell = (d.Close < d.EMA50) | (d.RSI < 45)
    elif exit_mode == "new":
        sell = two_below20 | (d.RSI < 42)
    elif exit_mode == "new_ema50":
        sell = (d.Close < d.EMA50) | (d.RSI < 42)
    else:
        sell = (d.Close < d.EMA50) | two_below20 | (d.RSI < 40)

    return buy.fillna(False), sell.fillna(False), active_checks, old_checks, new_checks


def trade_stats(trades):
    t = pd.DataFrame(trades)
    if t.empty:
        return t, 0, 0.0, 0.0
    wins = t[t["Net P&L"] > 0]
    losses = t[t["Net P&L"] < 0]
    gp = float(wins["Net P&L"].sum()) if not wins.empty else 0.0
    gl = abs(float(losses["Net P&L"].sum())) if not losses.empty else 0.0
    pf = gp / gl if gl > 0 else (float("inf") if gp > 0 else 0.0)
    return t, len(t), len(wins) / len(t) * 100, pf


def run_portfolio(data_map, test_name, starting_capital, risk_pct,
                  allocation_pct, bps, stop_atr_multiplier=2.0):
    entry_strategy, exit_mode = TESTS[test_name]
    usable = {k: v for k, v in data_map.items() if v is not None and not v.empty}
    if not usable:
        return None

    calendars = sorted(set().union(*[set(df.index) for df in usable.values()]))
    calendars = [
        d for d in calendars
        if TEST_START_DATE <= pd.Timestamp(d) <= TEST_END_DATE
    ]
    if not calendars:
        return None

    sig = {}
    for stock, df in usable.items():
        buy, sell, active, old_checks, new_checks = make_signals(
            df, entry_strategy, exit_mode
        )
        sig[stock] = {
            "buy": buy, "sell": sell, "data": df,
            "active": active, "old_checks": old_checks,
            "new_checks": new_checks
        }

    fee_rate = bps / 10000.0
    trailing_mode = entry_strategy == "HYBRID"
    cash = float(starting_capital)
    positions, trades, equity_rows = {}, [], []
    audit_rows, filter_rows = [], []
    stock_order = sorted(usable)

    def close_position(stock, date, price, reason):
        nonlocal cash
        p = positions.pop(stock)
        qty = p["qty"]
        exit_fee = qty * price * fee_rate
        cash += qty * price - exit_fee
        gross = (price - p["entry"]) * qty
        net = gross - p["entry_fee"] - exit_fee
        trades.append({
            "Stock": stock,
            "Entry Date": p["entry_date"],
            "Exit Date": date,
            "Entry Price": round(p["entry"], 2),
            "Exit Price": round(price, 2),
            "Quantity": qty,
            "Allocation ₹": round(p["entry"] * qty, 2),
            "Planned Risk ₹": round(p["planned_risk"], 2),
            "Gross P&L": round(gross, 2),
            "Entry Fee ₹": round(p["entry_fee"], 2),
            "Exit Fee ₹": round(exit_fee, 2),
            "Net P&L": round(net, 2),
            "Return %": round(net / max(p["entry"] * qty, 1) * 100, 2),
            "Exit Reason": reason,
            "Strategy": test_name
        })

    for date in calendars:
        todays = {
            s: sig[s]["data"].index.get_loc(date)
            for s in stock_order if date in sig[s]["data"].index
        }

        # Exit first: yesterday's completed signal, today's open.
        for stock in stock_order:
            if stock not in positions or stock not in todays:
                continue
            i = todays[stock]
            if i == 0:
                continue
            df = sig[stock]["data"]
            row, prev = df.iloc[i], df.iloc[i - 1]
            op, hi, lo = float(row.Open), float(row.High), float(row.Low)
            atr = float(prev.ATR)

            if bool(sig[stock]["sell"].iloc[i - 1]):
                close_position(stock, date, op, "NEXT-OPEN SIGNAL EXIT")
                continue

            p = positions[stock]
            if trailing_mode:
                p["highclose"] = max(p["highclose"], float(prev.Close))
                p["stop"] = max(p["stop"], p["highclose"] - 3 * atr)

            px, reason = None, None
            if op <= p["stop"]:
                px, reason = op, "STOP GAP"
            elif lo <= p["stop"]:
                px, reason = p["stop"], "STOP"
            elif not trailing_mode and op >= p["target"]:
                px, reason = op, "TARGET GAP"
            elif not trailing_mode and hi >= p["target"]:
                px, reason = p["target"], "TARGET"

            if px is not None:
                close_position(stock, date, px, reason)

        # Audit every stock/date, including BUY signals blocked by an open position.
        for stock in stock_order:
            if stock not in todays:
                continue
            i = todays[stock]
            if i == 0:
                continue

            df = sig[stock]["data"]
            prev = df.iloc[i - 1]
            active_checks = sig[stock]["active"]
            failed = [name for name, condition in active_checks.items()
                      if not bool(condition.iloc[i - 1])]

            old_checks = sig[stock]["old_checks"]
            new_checks = sig[stock]["new_checks"]

            old_pass = all(bool(v.iloc[i - 1]) for v in old_checks.values())
            new_pass = all(bool(v.iloc[i - 1]) for v in new_checks.values())

            filter_rows.append({
                "Test": test_name,
                "Entry Family": entry_strategy,
                "Stock": stock,
                "Signal Date": pd.Timestamp(df.index[i - 1]).date(),
                "OLD BUY Signal": old_pass,
                "NEW BUY Signal": new_pass,
                "Failed Active Filters": ", ".join(failed) if failed
                    else "NONE — BUY SIGNAL"
            })

            if not bool(sig[stock]["buy"].iloc[i - 1]):
                continue

            op = float(df.iloc[i].Open)
            signal_date = df.index[i - 1]
            audit = {
                "Test": test_name,
                "Entry Family": entry_strategy,
                "Stock": stock,
                "Signal Date": signal_date.date(),
                "Entry Date": pd.Timestamp(date).date(),
                "Signal Close": round(float(prev.Close), 2),
                "EMA20": round(float(prev.EMA20), 2),
                "EMA50": round(float(prev.EMA50), 2),
                "EMA200": round(float(prev.EMA200), 2),
                "RSI": round(float(prev.RSI), 2),
                "Volume Ratio": round(float(prev.VolumeRatio), 2),
                "ATR": round(float(prev.ATR), 2),
                "Next Open": round(op, 2),
                "Cash Before Entry ₹": round(cash, 2),
                "Quantity": 0,
                "Status": ""
            }

            if stock in positions:
                audit["Status"] = "SKIPPED — POSITION ALREADY OPEN"
                audit_rows.append(audit)
                continue

            prev_atr = float(prev.ATR)
            if not np.isfinite(prev_atr) or prev_atr <= 0 or not np.isfinite(op) or op <= 0:
                audit["Status"] = "REJECTED — INVALID ATR / OPEN"
                audit_rows.append(audit)
                continue

            marked_equity = cash
            for held, pos in positions.items():
                hdf = sig[held]["data"]
                if date in hdf.index:
                    marked_equity += pos["qty"] * float(hdf.loc[date, "Open"])

            risk_cash = max(0.0, marked_equity * risk_pct / 100)
            allocation_cash = max(0.0, marked_equity * allocation_pct / 100)
            stop_distance = (3 if trailing_mode else stop_atr_multiplier) * prev_atr

            per_share_cost = op * (1 + fee_rate)
            qty_risk = int(risk_cash / stop_distance) if stop_distance > 0 else 0
            qty_alloc = int(allocation_cash / per_share_cost) if per_share_cost > 0 else 0
            qty_cash = int(cash / per_share_cost) if per_share_cost > 0 else 0
            qty = min(qty_risk, qty_alloc, qty_cash)

            audit.update({
                "Marked Equity ₹": round(marked_equity, 2),
                "Risk Budget ₹": round(risk_cash, 2),
                "Allocation Cap ₹": round(allocation_cash, 2),
                "Stop Distance ₹": round(stop_distance, 2),
                "Qty by Risk": qty_risk,
                "Qty by Allocation": qty_alloc,
                "Qty by Cash": qty_cash,
                "Quantity": qty
            })

            if qty <= 0:
                reasons = []
                if qty_risk <= 0:
                    reasons.append("RISK LIMIT")
                if qty_alloc <= 0:
                    reasons.append("ALLOCATION LIMIT")
                if qty_cash <= 0:
                    reasons.append("INSUFFICIENT CASH")
                audit["Status"] = "REJECTED — " + " / ".join(reasons or ["ZERO QUANTITY"])
                audit_rows.append(audit)
                continue

            entry_fee = qty * op * fee_rate
            total_cost = qty * op + entry_fee
            if total_cost > cash:
                audit["Status"] = "REJECTED — INSUFFICIENT CASH AFTER FEES"
                audit_rows.append(audit)
                continue

            cash -= total_cost
            positions[stock] = {
                "qty": qty,
                "entry": op,
                "entry_fee": entry_fee,
                "entry_date": date,
                "stop": op - stop_distance,
                "target": op + 2 * stop_distance if not trailing_mode else float("inf"),
                "highclose": op,
                "planned_risk": qty * stop_distance
            }
            audit["Status"] = "EXECUTED"
            audit_rows.append(audit)

            # Conservative same-day assumption: stop is checked before target.
            p = positions.get(stock)
            lo, hi = float(df.iloc[i].Low), float(df.iloc[i].High)
            if p is not None and lo <= p["stop"]:
                close_position(stock, date, min(op, p["stop"]), "ENTRY-DAY STOP")
            elif p is not None and not trailing_mode and hi >= p["target"]:
                close_position(stock, date, max(op, p["target"]), "ENTRY-DAY TARGET")

        # End-of-day equity: open positions remain open and are marked to close.
        marked = cash
        for stock, p in positions.items():
            df = sig[stock]["data"]
            if date in df.index:
                marked += p["qty"] * float(df.loc[date, "Close"])
            else:
                prior = df[df.index < date]
                if not prior.empty:
                    marked += p["qty"] * float(prior.Close.iloc[-1])

        equity_rows.append((date, marked, len(positions)))

    final_date = calendars[-1]
    open_rows = []
    for stock, p in positions.items():
        df = sig[stock]["data"]
        available = df[df.index <= final_date]
        if available.empty:
            continue
        last = available.iloc[-1]
        mark = float(last.Close)
        exit_fee_est = p["qty"] * mark * fee_rate
        gross_unreal = (mark - p["entry"]) * p["qty"]
        net_unreal = gross_unreal - p["entry_fee"] - exit_fee_est
        open_rows.append({
            "Test": test_name,
            "Stock": stock,
            "Entry Date": pd.Timestamp(p["entry_date"]).date(),
            "Entry Price ₹": round(p["entry"], 2),
            "Quantity": p["qty"],
            "Invested ₹": round(p["entry"] * p["qty"], 2),
            "30-Nov Close ₹": round(mark, 2),
            "Market Value ₹": round(mark * p["qty"], 2),
            "Gross Unrealised P&L ₹": round(gross_unreal, 2),
            "Entry Fee ₹": round(p["entry_fee"], 2),
            "Estimated Exit Fee ₹": round(exit_fee_est, 2),
            "Net Unrealised P&L ₹": round(net_unreal, 2),
            "Unrealised Return %": round(
                net_unreal / max(p["entry"] * p["qty"], 1) * 100, 2
            ),
            "Stop ₹": round(p["stop"], 2)
        })

    equity = pd.DataFrame(
        equity_rows, columns=["Date", "Equity", "Open Positions"]
    )
    equity = equity.drop_duplicates("Date", keep="last").set_index("Date").sort_index()

    trade_df, count, win_rate, pf = trade_stats(trades)
    open_df = pd.DataFrame(open_rows)
    realised = float(trade_df["Net P&L"].sum()) if not trade_df.empty else 0.0
    unrealised = (
        float(open_df["Net Unrealised P&L ₹"].sum()) if not open_df.empty else 0.0
    )
    final_equity = float(equity["Equity"].iloc[-1]) if not equity.empty else starting_capital
    estimated_exit_fees = (
        float(open_df["Estimated Exit Fee ₹"].sum()) if not open_df.empty else 0.0
    )
    net_final_equity = final_equity - estimated_exit_fees
    dd = (
        (equity.Equity / equity.Equity.cummax() - 1).min() * 100
        if not equity.empty else 0.0
    )

    return {
        "Test": test_name,
        "Entry Strategy": entry_strategy,
        "Exit Mode": exit_mode,
        "Final Capital ₹": net_final_equity,
        "Gross Marked Equity ₹": final_equity,
        "Return %": (net_final_equity / starting_capital - 1) * 100,
        "Realised P&L ₹": realised,
        "Unrealised P&L ₹": unrealised,
        "Open Positions": len(open_df),
        "Estimated Exit Fees ₹": estimated_exit_fees,
        "Trades": count,
        "Win Rate %": win_rate,
        "Profit Factor": pf,
        "Max Drawdown %": float(dd),
        "Equity": equity,
        "Trades DF": trade_df,
        "Open Positions DF": open_df,
        "Signal Audit": pd.DataFrame(audit_rows),
        "Filter Diagnostics": pd.DataFrame(filter_rows)
    }


def result_row(test, r, cost):
    return {
        "Test": test,
        "Entry Family": r["Entry Strategy"],
        "Cost BPS/side": cost,
        "Final Net Equity ₹": round(r["Final Capital ₹"], 2),
        "Realised P&L ₹": round(r["Realised P&L ₹"], 2),
        "Unrealised P&L ₹": round(r["Unrealised P&L ₹"], 2),
        "Open Positions": r["Open Positions"],
        "Return %": round(r["Return %"], 2),
        "Closed Trades": r["Trades"],
        "Win Rate %": round(r["Win Rate %"], 2),
        "Profit Factor": pf_text(r["Profit Factor"]),
        "Max Drawdown %": round(r["Max Drawdown %"], 2)
    }


def build_reports(results, stop_results, data_errors, settings):
    summary, trades, opens, audits, filters, equity_rows = [], [], [], [], [], []

    for collection in (results, stop_results):
        for name, r in collection.items():
            if r is None:
                continue
            summary.append(result_row(name, r, settings["Cost BPS/side"]))
            if not r["Trades DF"].empty:
                trades.extend(r["Trades DF"].to_dict("records"))
            if not r["Open Positions DF"].empty:
                opens.extend(r["Open Positions DF"].to_dict("records"))
            if not r["Signal Audit"].empty:
                audits.extend(r["Signal Audit"].to_dict("records"))
            if not r["Filter Diagnostics"].empty:
                filters.extend(r["Filter Diagnostics"].to_dict("records"))
            for dt, row in r["Equity"].iterrows():
                equity_rows.append({
                    "Test": name,
                    "Date": dt.date(),
                    "Equity ₹": row["Equity"],
                    "Open Positions": row["Open Positions"]
                })

    return {
        "summary": pd.DataFrame(summary),
        "closed_trades": pd.DataFrame(trades),
        "open_positions": pd.DataFrame(opens),
        "signal_entry_audit": pd.DataFrame(audits),
        "filter_diagnostics": pd.DataFrame(filters),
        "daily_equity": pd.DataFrame(equity_rows),
        "data_warnings": pd.DataFrame([
            {"Stock": k, "Warning": v} for k, v in data_errors.items()
        ])
    }


def create_zip(reports):
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as z:
        for key, frame in reports.items():
            if isinstance(frame, pd.DataFrame):
                z.writestr(
                    f"11_21_{key}.csv",
                    frame.to_csv(index=False).encode("utf-8")
                )
        z.writestr(
            "README.txt",
            "KJ AI Trader 11.21 — November 2026 historical virtual simulation only.\\n"
            "Original 11.20 OLD/NEW/HYBRID tests are retained. Three experimental "
            "entry families are added: 20-day breakout, pullback continuation and "
            "63-session trend momentum. All entries use the prior completed daily "
            "bar and next available open. Open positions remain open at month end. "
            "No broker connection or live orders. Results are historical research, "
            "not a promise of future performance."
        )
    mem.seek(0)
    return mem.getvalue()


# SIDEBAR
st.sidebar.header("11.21 Research Settings")
st.sidebar.info("Test window: 01-Nov-2026 to 30-Nov-2026")
st.sidebar.caption("10-year daily history provides EMA200 and indicator warm-up.")
capital = st.sidebar.number_input(
    "Starting virtual capital (₹)", 10000, 10000000, 100000, 10000
)
risk = st.sidebar.slider(
    "Risk budget per trade (%)", 0.25, 3.0, 1.0, 0.25
)
allocation = st.sidebar.slider(
    "Maximum allocation per stock (%)", 5, 50, 20, 5
)
base_cost = st.sidebar.number_input(
    "Transaction cost per side (BPS)", 0, 100, 10, 1
)
run = st.sidebar.button(
    "RUN 11.21 RESEARCH", type="primary", use_container_width=True
)

st.info(
    "11.21 preserves all six original 11.20 configurations and adds three "
    "experimental entry families. All tests use the same four stocks, date window, "
    "capital, risk, allocation, costs and next-open execution assumptions. "
    "Experimental strategies are not assumed to be better; the reports decide."
)

if run:
    data_map, errors = {}, {}
    progress = st.progress(0)
    status = st.empty()

    for n, (stock, symbol) in enumerate(STOCKS.items(), 1):
        status.write(f"Loading {stock} — 10 years daily data...")
        try:
            frame = load_data(symbol)
            if frame.empty:
                errors[stock] = "Data unavailable or insufficient history."
            else:
                data_map[stock] = frame
        except Exception as exc:
            errors[stock] = str(exc)[:200]
        progress.progress(n / len(STOCKS))

    if not data_map:
        st.error("No stock data could be loaded. Try again later.")
    else:
        results = {}
        status.write("Running original and experimental entry strategies...")
        for test in TESTS:
            results[test] = run_portfolio(
                data_map, test, capital, risk, allocation, base_cost
            )

        stop_results = {}
        status.write("Running NEW EMA50 ATR stop variants...")
        for mult in [1.5, 2.0, 2.5]:
            label = f"NEW EMA50 STOP {mult:.1f} ATR"
            stop_results[label] = run_portfolio(
                data_map, "NEW EMA50", capital, risk, allocation,
                base_cost, stop_atr_multiplier=mult
            )

        settings = {
            "Version": "11.21",
            "Test Window": "2026-11-01 to 2026-11-30",
            "Warm-up": "10 years daily",
            "Starting Capital ₹": capital,
            "Risk %": risk,
            "Max Allocation %": allocation,
            "Cost BPS/side": base_cost,
            "Loaded Stocks": ", ".join(data_map),
            "Strategy Tests": ", ".join(TESTS)
        }

        reports = build_reports(results, stop_results, errors, settings)
        state = {
            "settings": settings,
            "results": results,
            "stop_results": stop_results,
            "reports": reports,
            "errors": errors
        }
        st.session_state["kj1121"] = state
        progress.progress(1.0)
        status.success("11.21 RESEARCH COMPLETED.")

state = st.session_state.get("kj1121")

if state:
    st.divider()
    st.header("1. Research Settings")
    st.json(state["settings"])

    summary = state["reports"]["summary"]
    show_table(
        "2. Full strategy comparison — realised + open-position mark-to-market",
        summary
    )
    st.caption(
        "Net final equity includes estimated exit fees on positions still open. "
        "Open positions are not counted as closed trades."
    )

    st.header("3. Entry Strategy Family Comparison")
    family_summary = summary[
        ~summary["Test"].str.contains("STOP", na=False)
    ].copy()
    show_table("Original vs experimental entry families", family_summary)

    st.header("4. Open Positions on 30 November")
    opens = state["reports"]["open_positions"]
    show_table("Position-wise unrealised profit/loss", opens)
    if not opens.empty:
        st.metric(
            "Total net unrealised P&L ₹",
            f'{opens["Net Unrealised P&L ₹"].sum():,.2f}'
        )
    else:
        st.info("No position remained open at the end of the test window.")

    st.header("5. Closed Trade History")
    show_table("Actual closed trades only", state["reports"]["closed_trades"])

    st.header("6. BUY Signal & Entry Rejection Audit")
    audit = state["reports"]["signal_entry_audit"]
    show_table("Every eligible BUY signal, executed or skipped", audit)
    if not audit.empty:
        counts = audit.groupby(["Test", "Status"]).size().reset_index(name="Count")
        show_table("Signal / execution counts by strategy", counts)

    st.header("7. Entry Filter Diagnostics")
    filters = state["reports"]["filter_diagnostics"]
    show_table("Daily pass/fail status and failed active conditions", filters)
    if not filters.empty:
        failed = filters[
            filters["Failed Active Filters"] != "NONE — BUY SIGNAL"
        ].copy()
        if not failed.empty:
            failed_counts = (
                failed.assign(
                    Filter=failed["Failed Active Filters"].str.split(", ")
                )
                .explode("Filter")
                .groupby(["Test", "Filter"])
                .size()
                .reset_index(name="Days Failed")
            )
            show_table("Most frequent failed filters by strategy", failed_counts)

    st.header("8. Daily Equity and Open Position Count")
    show_table("Daily portfolio mark-to-market", state["reports"]["daily_equity"])

    st.header("9. Equity Curves")
    for name, r in list(state["results"].items()) + list(state["stop_results"].items()):
        if r is None or r["Equity"].empty:
            continue
        st.subheader(name)
        c = st.columns(4)
        c[0].metric("Net return", f'{r["Return %"]:.2f}%')
        c[1].metric("Closed trades", str(r["Trades"]))
        c[2].metric("Open positions", str(r["Open Positions"]))
        c[3].metric("Max drawdown", f'{r["Max Drawdown %"]:.2f}%')

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=r["Equity"].index,
            y=r["Equity"]["Equity"],
            mode="lines",
            name=name
        ))
        fig.add_hline(
            y=state["settings"]["Starting Capital ₹"],
            line_dash="dash",
            annotation_text="Starting capital"
        )
        fig.update_layout(
            title=f"{name} — Daily Equity",
            yaxis_title="₹",
            height=300
        )
        st.plotly_chart(fig, use_container_width=True)

    st.header("10. Download Reports")
    for key, frame in state["reports"].items():
        st.download_button(
            f"Download {key.replace('_', ' ').title()}",
            data=frame.to_csv(index=False).encode("utf-8"),
            file_name=f"11_21_{key}.csv",
            mime="text/csv",
            use_container_width=True
        )

    st.download_button(
        "📦 DOWNLOAD ALL 11.21 REPORTS — ZIP",
        data=create_zip(state["reports"]),
        file_name="KJ_AI_Trader_11_21_Research_Reports.zip",
        mime="application/zip",
        type="primary",
        use_container_width=True
    )

    if state["errors"]:
        st.header("Data Warnings")
        for stock, msg in state["errors"].items():
            st.warning(f"{stock}: {msg}")

else:
    st.info("Settings check karke RUN 11.21 RESEARCH dabayein.")

st.divider()
st.caption(
    "KJ AI Trader 11.21 — Educational historical simulation only. No broker "
    "connection or live orders. Previous completed daily bar generates the signal; "
    "next available open is used for entry. Entries are processed alphabetically "
    "and cash is reserved sequentially. Month-end open positions remain open and "
    "are marked at the last available close. Unrealised P&L deducts entry fee and "
    "estimated exit fee. Stop-first assumption applies when daily OHLC touches both "
    "stop and target. Slippage, taxes, liquidity, corporate actions, data errors "
    "and actual execution may differ."
)
