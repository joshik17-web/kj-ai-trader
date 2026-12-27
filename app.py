import io
import zipfile
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

# KJ AI Trader 11.24 — corrected portfolio accounting + stronger audit metrics
# Daily swing research / paper simulation only. No broker connection or live orders.

st.set_page_config(page_title="KJ AI Trader 11.24", page_icon="📈", layout="wide")
st.title("📈 KJ AI Trader 11.24 — Entry + Exit Engine")
st.caption("One defined swing system | Next-open execution | ATR stop/target/trailing | Full trade audit")

STOCKS = {
    "RELIANCE": "RELIANCE.NS",
    "SBI": "SBIN.NS",
    "BHARTI AIRTEL": "BHARTIARTL.NS",
    "SUN PHARMA": "SUNPHARMA.NS",
}
DATA_PERIOD = "10y"


def show_table(title, df):
    st.subheader(title)
    if df is None or df.empty:
        st.info("No records in this section for the selected period.")
    else:
        st.dataframe(df, use_container_width=True, hide_index=True)
        with st.expander("Copy table as text"):
            st.code(df.to_string(index=False), language=None)


def indicators(raw):
    d = raw.copy()
    for n in (20, 50, 200):
        d[f"EMA{n}"] = d.Close.ewm(span=n, adjust=False).mean()

    delta = d.Close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    d["RSI"] = 100 - (100 / (1 + rs))
    d.loc[(loss == 0) & (gain > 0), "RSI"] = 100
    d.loc[(loss == 0) & (gain == 0), "RSI"] = 50

    tr = pd.concat(
        [d.High - d.Low, (d.High - d.Close.shift()).abs(), (d.Low - d.Close.shift()).abs()],
        axis=1,
    ).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    d["VolumeAvg20"] = d.Volume.rolling(20, min_periods=20).mean()
    d["VolumeRatio"] = d.Volume / d.VolumeAvg20.replace(0, np.nan)
    d["EMA50_Rising"] = d.EMA50 > d.EMA50.shift(5)

    # Daily-bar pullback: low touches EMA20 and the same day's close recovers above it.
    d["BUY"] = (
        (d.Close > d.EMA200)
        & (d.EMA50 > d.EMA200)
        & d.EMA50_Rising
        & (d.EMA20 > d.EMA50)
        & (d.Low <= d.EMA20)
        & (d.Close > d.EMA20)
        & d.RSI.between(48, 68)
        & (d.VolumeRatio >= 0.70)
    )
    # Signal is read from the prior completed session and filled at the next open.
    d["SELL"] = (
        ((d.Close < d.EMA20) & (d.Close.shift(1) < d.EMA20.shift(1)))
        | (d.Close < d.EMA50)
        | (d.RSI < 42)
    )
    return d.replace([np.inf, -np.inf], np.nan)


@st.cache_data(ttl=1800, show_spinner=False)
def load_data(symbol):
    raw = yf.download(
        symbol, period=DATA_PERIOD, interval="1d", auto_adjust=True,
        progress=False, threads=False,
    )
    if raw is None or raw.empty:
        return pd.DataFrame()

    if isinstance(raw.columns, pd.MultiIndex):
        needed = {"Open", "High", "Low", "Close", "Volume"}
        best_level = max(
            range(raw.columns.nlevels),
            key=lambda level: len(needed.intersection(set(raw.columns.get_level_values(level)))),
        )
        raw.columns = raw.columns.get_level_values(best_level)

    needed = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in raw.columns for c in needed):
        return pd.DataFrame()
    raw = raw.loc[:, needed].copy()
    for col in needed:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    raw = raw.dropna(subset=["Open", "High", "Low", "Close"])
    raw = raw[~raw.index.duplicated(keep="last")].sort_index()
    raw.index = pd.to_datetime(raw.index)
    if raw.index.tz is not None:
        raw.index = raw.index.tz_localize(None)
    return indicators(raw) if len(raw) > 260 else pd.DataFrame()


def run_portfolio(
    data_map, start_date, end_date, capital, risk_pct, pos_cap_pct,
    stock_cap_pct, portfolio_cap_pct, total_risk_pct, cost_bps,
    stop_atr, target_r, trail_atr, max_hold, max_positions,
):
    fee_rate = float(cost_bps) / 10000.0
    usable = {k: v for k, v in data_map.items() if v is not None and not v.empty}
    if not usable:
        return None

    all_dates = sorted(set().union(*[set(df.index) for df in usable.values()]))
    dates = [pd.Timestamp(x) for x in all_dates if pd.Timestamp(start_date) <= pd.Timestamp(x) <= pd.Timestamp(end_date)]
    if not dates:
        return None

    cash = float(capital)
    positions, trades, entry_audit, exit_audit, daily = [], [], [], [], []
    next_id = 1
    last_close = {}
    blocked_reentry = set()

    def marked_equity():
        return cash + sum(p["qty"] * last_close.get(p["stock"], p["entry"]) for p in positions)

    def exposure(stock=None):
        return sum(
            p["qty"] * last_close.get(p["stock"], p["entry"])
            for p in positions if stock is None or p["stock"] == stock
        )

    def open_risk():
        return sum(max(0.0, p["entry"] - p["stop"]) * p["qty"] for p in positions)

    def close_position(pos, dt, px, reason):
        nonlocal cash, positions
        exit_fee = pos["qty"] * px * fee_rate
        cash += pos["qty"] * px - exit_fee
        gross = (px - pos["entry"]) * pos["qty"]
        net = gross - pos["entry_fee"] - exit_fee
        trades.append({
            "Position ID": pos["id"], "Stock": pos["stock"],
            "Entry Date": pos["entry_date"].date(), "Exit Date": pd.Timestamp(dt).date(),
            "Entry Price ₹": round(pos["entry"], 2), "Exit Price ₹": round(px, 2),
            "Quantity": pos["qty"], "Invested ₹": round(pos["entry"] * pos["qty"], 2),
            "Initial Stop ₹": round(pos["initial_stop"], 2), "Final Stop ₹": round(pos["stop"], 2),
            "Target ₹": round(pos["target"], 2), "Holding Sessions": pos["age"],
            "Gross P&L ₹": round(gross, 2), "Entry Fee ₹": round(pos["entry_fee"], 2),
            "Exit Fee ₹": round(exit_fee, 2), "Net P&L ₹": round(net, 2),
            "Return %": round(net / max(pos["entry"] * pos["qty"], 1) * 100, 2),
            "Exit Reason": reason,
        })
        exit_audit.append({
            "Position ID": pos["id"], "Stock": pos["stock"],
            "Exit Date": pd.Timestamp(dt).date(), "Exit Price ₹": round(px, 2),
            "Reason": reason, "Net P&L ₹": round(net, 2),
        })
        positions = [p for p in positions if p["id"] != pos["id"]]
        blocked_reentry.add(pos["stock"])

    for dt in dates:
        blocked_reentry = set()
        todays = {s: df.loc[dt] for s, df in usable.items() if dt in df.index}

        # CRITICAL ACCOUNTING FIX: mark all existing holdings at today's OPEN before
        # sizing any new positions. New positions are then also valued at their fill open.
        for stock, row in todays.items():
            op_mark = float(row.Open)
            if np.isfinite(op_mark) and op_mark > 0:
                last_close[stock] = op_mark

        # 1) Manage positions. Daily OHLC stop/target checks; signal/time exits at open.
        for pos in list(positions):
            stock = pos["stock"]
            if stock not in todays:
                continue
            frame = usable[stock]
            i = frame.index.get_loc(dt)
            if i <= 0:
                continue
            row, prev = todays[stock], frame.iloc[i - 1]
            op, hi, lo = float(row.Open), float(row.High), float(row.Low)
            exit_px, reason = None, None

            if op <= pos["stop"]:
                exit_px, reason = op, "STOP GAP"
            elif op >= pos["target"]:
                exit_px, reason = op, "TARGET GAP"
            elif bool(prev.SELL):
                exit_px, reason = op, "TREND EXIT — NEXT OPEN"
            elif lo <= pos["stop"]:
                exit_px, reason = pos["stop"], "ATR / TRAILING STOP"
            elif hi >= pos["target"]:
                exit_px, reason = pos["target"], "R-MULTIPLE TARGET"
            elif pos["age"] >= max_hold:
                exit_px, reason = op, "MAX HOLDING PERIOD — NEXT OPEN"

            if exit_px is not None:
                close_position(pos, dt, exit_px, reason)
                continue

            # Count the completed holding session; entry session starts at age=1.
            pos["age"] += 1
            close_now, atr_now = float(row.Close), float(row.ATR)
            if np.isfinite(close_now) and close_now >= pos["entry"] + pos["initial_risk"] and np.isfinite(atr_now):
                new_stop = close_now - trail_atr * atr_now
                if np.isfinite(new_stop):
                    pos["stop"] = max(pos["stop"], new_stop)

        # 2) Yesterday's BUY signal is filled at today's open.
        for stock in sorted(todays):
            if stock in blocked_reentry:
                continue
            frame = usable[stock]
            i = frame.index.get_loc(dt)
            if i <= 0:
                continue
            prev, row = frame.iloc[i - 1], todays[stock]
            if not bool(prev.BUY):
                continue

            existing = any(p["stock"] == stock for p in positions)
            eq = marked_equity()
            op, atr = float(row.Open), float(prev.ATR)
            stop_distance = stop_atr * atr
            status, qty, reason = "REJECTED", 0, ""

            if existing:
                reason = "ONE POSITION PER STOCK — ALREADY OPEN"
            elif len(positions) >= max_positions:
                reason = "MAX PORTFOLIO POSITIONS"
            elif not np.isfinite(op) or op <= 0 or not np.isfinite(stop_distance) or stop_distance <= 0:
                reason = "INVALID OPEN / ATR"
            else:
                stock_remaining = max(0.0, eq * stock_cap_pct / 100 - exposure(stock))
                portfolio_remaining = max(0.0, eq * portfolio_cap_pct / 100 - exposure())
                risk_remaining = max(0.0, eq * total_risk_pct / 100 - open_risk())
                risk_budget = min(eq * risk_pct / 100, risk_remaining)
                allocation_cap = min(eq * pos_cap_pct / 100, stock_remaining, portfolio_remaining)
                per_share_cost = op * (1 + fee_rate)
                qty = min(
                    int(risk_budget / stop_distance),
                    int(allocation_cap / per_share_cost),
                    int(max(0.0, cash) / per_share_cost),
                )
                if qty <= 0:
                    reason = "ZERO SIZE — RISK / EXPOSURE / CASH LIMIT"
                else:
                    status, reason = "EXECUTED", "ALL ENTRY FILTERS PASSED"
                    entry_fee = qty * op * fee_rate
                    cash -= qty * op + entry_fee
                    stop = op - stop_distance
                    target = op + target_r * stop_distance
                    pid = f"P{next_id:05d}"
                    next_id += 1
                    positions.append({
                        "id": pid, "stock": stock, "qty": qty, "entry": op,
                        "entry_fee": entry_fee, "entry_date": dt, "stop": stop,
                        "initial_stop": stop, "target": target,
                        "initial_risk": stop_distance, "age": 1,
                    })
                    # The new position is immediately marked at its actual entry open.
                    last_close[stock] = op
                    entry_audit.append({
                        "Position ID": pid, "Stock": stock,
                        "Signal Date": pd.Timestamp(frame.index[i - 1]).date(),
                        "Entry Date": dt.date(), "Signal Close ₹": round(float(prev.Close), 2),
                        "Entry Open ₹": round(op, 2), "Quantity": qty,
                        "ATR ₹": round(atr, 2), "Stop ₹": round(stop, 2),
                        "Target ₹": round(target, 2), "Status": status, "Reason": reason,
                    })

            if status != "EXECUTED":
                entry_audit.append({
                    "Position ID": "", "Stock": stock,
                    "Signal Date": pd.Timestamp(frame.index[i - 1]).date(),
                    "Entry Date": dt.date(), "Signal Close ₹": round(float(prev.Close), 2),
                    "Entry Open ₹": round(op, 2), "Quantity": qty,
                    "ATR ₹": round(atr, 2) if np.isfinite(atr) else np.nan,
                    "Stop ₹": np.nan, "Target ₹": np.nan, "Status": status, "Reason": reason,
                })

        # 3) End-of-day marks replace open marks; equity reconciles as cash + market value.
        for stock, row in todays.items():
            last_close[stock] = float(row.Close)

        market_value = exposure()
        equity = cash + market_value
        risk_value = open_risk()
        daily.append({
            "Date": dt.date(), "Equity ₹": round(equity, 2), "Cash ₹": round(cash, 2),
            "Open Positions": len(positions), "Market Value ₹": round(market_value, 2),
            "Exposure %": round(market_value / max(equity, 1) * 100, 2),
            "Open Risk ₹": round(risk_value, 2),
            "Open Risk %": round(risk_value / max(equity, 1) * 100, 2),
            "Stock Exposure": " | ".join(
                f"{s}: ₹{exposure(s):.0f}" for s in sorted({p["stock"] for p in positions})
            ),
        })

    # Remaining positions are marked to final available close and remain unrealised.
    open_rows = []
    for p in positions:
        mark = last_close.get(p["stock"], p["entry"])
        est_exit_fee = p["qty"] * mark * fee_rate
        gross = (mark - p["entry"]) * p["qty"]
        net = gross - p["entry_fee"] - est_exit_fee
        open_rows.append({
            "Position ID": p["id"], "Stock": p["stock"], "Entry Date": p["entry_date"].date(),
            "Entry Price ₹": round(p["entry"], 2), "Quantity": p["qty"],
            "Last Close ₹": round(mark, 2), "Market Value ₹": round(mark * p["qty"], 2),
            "Gross Unrealised P&L ₹": round(gross, 2), "Entry Fee ₹": round(p["entry_fee"], 2),
            "Estimated Exit Fee ₹": round(est_exit_fee, 2), "Net Unrealised P&L ₹": round(net, 2),
            "Unrealised Return %": round(net / max(p["entry"] * p["qty"], 1) * 100, 2),
            "Current Stop ₹": round(p["stop"], 2), "Target ₹": round(p["target"], 2),
            "Holding Sessions": p["age"],
        })

    trade_df, open_df, daily_df = pd.DataFrame(trades), pd.DataFrame(open_rows), pd.DataFrame(daily)
    if daily_df.empty:
        return None

    realised = float(trade_df["Net P&L ₹"].sum()) if not trade_df.empty else 0.0
    unrealised = float(open_df["Net Unrealised P&L ₹"].sum()) if not open_df.empty else 0.0
    wins = trade_df[trade_df["Net P&L ₹"] > 0] if not trade_df.empty else pd.DataFrame()
    losses = trade_df[trade_df["Net P&L ₹"] < 0] if not trade_df.empty else pd.DataFrame()
    gp = float(wins["Net P&L ₹"].sum()) if not wins.empty else 0.0
    gl = abs(float(losses["Net P&L ₹"].sum())) if not losses.empty else 0.0
    pf = gp / gl if gl else (float("inf") if gp > 0 else 0.0)

    daily_df["Peak Equity ₹"] = daily_df["Equity ₹"].cummax()
    daily_df["Drawdown %"] = (daily_df["Equity ₹"] / daily_df["Peak Equity ₹"] - 1) * 100
    daily_df["Daily Return %"] = daily_df["Equity ₹"].pct_change().fillna(0) * 100
    final_equity = float(daily_df.iloc[-1]["Equity ₹"])
    elapsed_days = max((pd.Timestamp(dates[-1]) - pd.Timestamp(dates[0])).days, 1)
    years = elapsed_days / 365.25
    cagr = ((final_equity / capital) ** (1 / years) - 1) * 100 if final_equity > 0 and capital > 0 else np.nan
    avg_win = float(wins["Net P&L ₹"].mean()) if not wins.empty else 0.0
    avg_loss = float(losses["Net P&L ₹"].mean()) if not losses.empty else 0.0
    win_loss_ratio = avg_win / abs(avg_loss) if avg_loss < 0 else np.nan

    summary = pd.DataFrame([{
        "System": "KJ TREND PULLBACK 11.24",
        "Start": pd.Timestamp(dates[0]).date(), "End": pd.Timestamp(dates[-1]).date(),
        "Starting Capital ₹": round(capital, 2), "Final Equity ₹": round(final_equity, 2),
        "Realised P&L ₹": round(realised, 2), "Unrealised P&L ₹": round(unrealised, 2),
        "Total Return %": round((final_equity / capital - 1) * 100, 2),
        "CAGR %": round(cagr, 2) if np.isfinite(cagr) else "N/A",
        "Closed Trades": len(trade_df), "Open Positions": len(open_df),
        "Win Rate %": round(len(wins) / len(trade_df) * 100, 2) if len(trade_df) else 0.0,
        "Profit Factor": round(pf, 2) if np.isfinite(pf) else "∞",
        "Expectancy ₹/trade": round(float(trade_df["Net P&L ₹"].mean()), 2) if len(trade_df) else "N/A",
        "Average Win ₹": round(avg_win, 2), "Average Loss ₹": round(avg_loss, 2),
        "Avg Win / Avg Loss": round(win_loss_ratio, 2) if np.isfinite(win_loss_ratio) else "N/A",
        "Best Trade ₹": round(float(trade_df["Net P&L ₹"].max()), 2) if len(trade_df) else 0.0,
        "Worst Trade ₹": round(float(trade_df["Net P&L ₹"].min()), 2) if len(trade_df) else 0.0,
        "Max Drawdown %": round(float(daily_df["Drawdown %"].min()), 2),
        "Max Exposure %": round(float(daily_df["Exposure %"].max()), 2),
        "Max Open Risk %": round(float(daily_df["Open Risk %"].max()), 2),
    }])

    # Yearly table helps expose whether returns depend on one unusually good period.
    daily_year = daily_df.copy()
    daily_year["Year"] = pd.to_datetime(daily_year["Date"]).dt.year
    yearly_rows = []
    for year, group in daily_year.groupby("Year"):
        first_index = group.index[0]
        if first_index > 0:
            first_eq = float(daily_year.iloc[first_index - 1]["Equity ₹"])
        else:
            first_eq = float(capital)
        last_eq = float(group.iloc[-1]["Equity ₹"])
        yearly_rows.append({
            "Year": int(year), "Start Equity ₹": round(first_eq, 2),
            "End Equity ₹": round(last_eq, 2),
            "Year Return %": round((last_eq / first_eq - 1) * 100, 2) if first_eq else 0.0,
            "Closed Trades": int(((pd.to_datetime(trade_df["Exit Date"]).dt.year == year).sum()) if not trade_df.empty else 0),
        })
    yearly_df = pd.DataFrame(yearly_rows)

    return {
        "summary": summary, "trades": trade_df, "open": open_df,
        "entries": pd.DataFrame(entry_audit), "exits": pd.DataFrame(exit_audit),
        "daily": daily_df, "yearly": yearly_df,
    }


def zip_reports(reports):
    buff = io.BytesIO()
    with zipfile.ZipFile(buff, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, df in reports.items():
            archive.writestr(f"11_24_{name}.csv", df.to_csv(index=False).encode("utf-8-sig"))
        archive.writestr(
            "README.txt",
            "KJ AI Trader 11.24 is a daily OHLCV historical paper simulation. "
            "Signals use completed daily bars; entries and signal/time exits execute at next-session open. "
            "Stops/targets use daily OHLC with conservative stop-first handling if both are touched. "
            "Trailing stop updates after the close and is active from the next session. "
            "Open positions at test end remain unrealised. Costs are simplified estimates. "
            "No live orders and no guaranteed returns.",
        )
    buff.seek(0)
    return buff.getvalue()


st.sidebar.header("11.24 Research Settings")
st.sidebar.info("10-year daily data is downloaded; choose the historical evaluation window below.")
start = st.sidebar.date_input("Backtest start", value=date(2017, 1, 1), min_value=date(2016, 1, 1), max_value=date.today())
end = st.sidebar.date_input("Backtest end", value=date.today(), min_value=date(2016, 1, 1), max_value=date.today())
capital = st.sidebar.number_input("Starting virtual capital ₹", min_value=10000, max_value=10000000, value=100000, step=10000)
risk_pct = st.sidebar.slider("Risk per new trade %", 0.25, 1.5, 0.75, 0.25)
pos_cap = st.sidebar.slider("Max allocation per position %", 5, 30, 20, 5)
stock_cap = st.sidebar.slider("Max combined allocation per stock %", 5, 30, 20, 5)
portfolio_cap = st.sidebar.slider("Max portfolio exposure %", 20, 90, 80, 5)
total_risk = st.sidebar.slider("Max aggregate open risk %", 1.0, 5.0, 3.0, 0.5)
cost_bps = st.sidebar.number_input("Estimated transaction cost per side (BPS)", 0, 100, 10, 1)
stop_atr = st.sidebar.selectbox("Initial ATR stop", [1.5, 2.0, 2.5], index=1)
target_r = st.sidebar.selectbox("Profit target (R multiple)", [2.0, 2.5, 3.0], index=2)
trail_atr = st.sidebar.selectbox("Trailing stop ATR", [2.0, 2.5, 3.0], index=1)
max_hold = st.sidebar.selectbox("Maximum holding sessions", [20, 30, 40, 60], index=2)
max_positions = st.sidebar.slider("Maximum simultaneous portfolio positions", 1, 4, 4, 1)
run = st.sidebar.button("RUN FULL BACKTEST", type="primary", use_container_width=True)

st.markdown(
    "**Entry logic:** Close above EMA200; EMA50 above EMA200 and rising; EMA20 above EMA50; "
    "daily low tests EMA20 but closes back above it; RSI 48–68; volume ratio ≥ 0.70. "
    "One open position per stock."
)
st.markdown(
    "**Exit logic:** Gap-aware ATR stop; selected R-multiple target; trend exit at next open; "
    "trailing stop activates after +1R and updates after the close; maximum holding-session exit. "
    "If stop and target both hit in one daily candle, stop is assumed first."
)
st.warning(
    "Daily swing research only, not intraday validation. Historical simulation cannot guarantee future results. "
    "Yahoo Finance data, slippage, taxes, liquidity and corporate actions may affect results. No live orders."
)

if run:
    if start >= end:
        st.error("Start date must be earlier than end date.")
    else:
        data_map, errors = {}, {}
        progress, status = st.progress(0), st.empty()
        for n, (stock, symbol) in enumerate(STOCKS.items(), 1):
            status.write(f"Loading daily data: {stock}...")
            try:
                df = load_data(symbol)
                if df.empty:
                    errors[stock] = "No usable Yahoo Finance data returned."
                else:
                    data_map[stock] = df
            except Exception as exc:
                errors[stock] = str(exc)[:250]
            progress.progress(n / len(STOCKS))

        if not data_map:
            st.error("No stock data loaded. Please retry later.")
        else:
            status.write("Running portfolio backtest with corrected open-price accounting...")
            result = run_portfolio(
                data_map, start, end, capital, risk_pct, pos_cap, stock_cap,
                portfolio_cap, total_risk, cost_bps, stop_atr, target_r,
                trail_atr, max_hold, max_positions,
            )
            progress.progress(1.0)
            if result is None:
                st.error("No trading sessions found in selected date range.")
            else:
                reports = {
                    "summary": result["summary"], "yearly_performance": result["yearly"],
                    "closed_trades": result["trades"], "open_positions": result["open"],
                    "entry_audit": result["entries"], "exit_audit": result["exits"],
                    "daily_equity_exposure": result["daily"],
                }
                st.session_state["kj1124"] = {
                    "result": result, "reports": reports, "errors": errors,
                    "settings": {
                        "Start": str(start), "End": str(end), "Capital ₹": capital,
                        "Risk/trade %": risk_pct, "Position cap %": pos_cap,
                        "Stock cap %": stock_cap, "Portfolio cap %": portfolio_cap,
                        "Aggregate risk cap %": total_risk, "Cost BPS/side": cost_bps,
                        "Initial stop ATR": stop_atr, "Target R": target_r,
                        "Trail ATR": trail_atr, "Max holding sessions": max_hold,
                        "Max positions": max_positions,
                    },
                }
                status.success("Backtest completed.")

state = st.session_state.get("kj1124")
if state:
    st.divider()
    st.header("Backtest Results")
    st.json(state["settings"])
    result = state["result"]
    show_table("1. Performance summary", result["summary"])
    show_table("2. Year-by-year performance", result["yearly"])
    show_table("3. Closed trade ledger", result["trades"])
    show_table("4. Open positions at test end", result["open"])
    show_table("5. Entry audit — executed and rejected BUY signals", result["entries"])
    show_table("6. Exit audit — why every trade closed", result["exits"])
    show_table("7. Daily equity, exposure and open risk", result["daily"])

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=result["daily"]["Date"], y=result["daily"]["Equity ₹"], mode="lines", name="Portfolio equity"))
    fig.add_hline(y=state["settings"]["Capital ₹"], line_dash="dash", annotation_text="Starting capital")
    fig.update_layout(title="Portfolio equity curve", height=360, yaxis_title="₹")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Download reports")
    for name, df in state["reports"].items():
        st.download_button(
            f"Download {name.replace('_', ' ').title()}",
            df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"11_24_{name}.csv", mime="text/csv", use_container_width=True,
        )
    st.download_button(
        "📦 DOWNLOAD ALL REPORTS — ZIP", zip_reports(state["reports"]),
        file_name="KJ_AI_Trader_11_24_Reports.zip", mime="application/zip",
        type="primary", use_container_width=True,
    )
    for stock, message in state["errors"].items():
        st.warning(f"{stock}: {message}")
else:
    st.info("Choose a backtest period and press RUN FULL BACKTEST.")

st.divider()
st.caption(
    "KJ AI Trader 11.24 — research-only paper simulator. Daily signals use completed bars; "
    "entries and signal/time exits execute at next-session open. Stop/target checks use daily OHLC "
    "with conservative stop-first handling. This is not intraday proof and has no live-order function."
)
