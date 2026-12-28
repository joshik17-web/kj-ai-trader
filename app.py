import io
import zipfile
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="KJ AI Trader 11.29", page_icon="📊", layout="wide")
st.title("📊 KJ AI Trader 11.29")
st.caption("11.16 strategy reconstruction | Historical research & virtual simulation only")

# 11.16-recovered universe plus the later seven-stock research universe.
STOCKS = {
    "RELIANCE": "RELIANCE.NS",
    "LT": "LT.NS",
    "HDFCBANK": "HDFCBANK.NS",
    "SBIN": "SBIN.NS",
    "TCS": "TCS.NS",
    "BHARTIARTL": "BHARTIARTL.NS",
    "SUNPHARMA": "SUNPHARMA.NS",
}
PERIODS = {"1 Year": "1y", "2 Years": "2y", "5 Years": "5y", "10 Years": "10y"}
STRATEGIES = ["OLD", "NEW", "HYBRID"]
FACTOR_MODES = ["BASELINE", "BASE + VWAP", "BASE + ADX", "BASE + VWAP + ADX"]


def safe_num(x, default=0.0):
    try:
        v = float(x)
        return v if np.isfinite(v) else default
    except Exception:
        return default


def pf_value(trades):
    if trades.empty:
        return 0.0
    wins = trades.loc[trades["Net P&L ₹"] > 0, "Net P&L ₹"].sum()
    losses = abs(trades.loc[trades["Net P&L ₹"] < 0, "Net P&L ₹"].sum())
    return wins / losses if losses else (float("inf") if wins > 0 else 0.0)


def add_indicators(raw):
    d = raw.copy()
    for n in (20, 50, 200):
        d[f"EMA{n}"] = d["Close"].ewm(span=n, adjust=False).mean()

    delta = d["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False).mean().replace(0, np.nan)
    d["RSI"] = 100 - 100 / (1 + avg_gain / avg_loss)

    prev_close = d["Close"].shift(1)
    tr = pd.concat([
        d["High"] - d["Low"],
        (d["High"] - prev_close).abs(),
        (d["Low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    d["VolumeRatio"] = d["Volume"] / d["Volume"].rolling(20).mean().replace(0, np.nan)
    d["EMA50_Rising"] = d["EMA50"] > d["EMA50"].shift(5)

    # Rolling 20-session volume-weighted typical price (daily VWAP proxy).
    typical = (d["High"] + d["Low"] + d["Close"]) / 3
    vol_sum = d["Volume"].rolling(20).sum().replace(0, np.nan)
    d["VWAP20"] = (typical * d["Volume"]).rolling(20).sum() / vol_sum

    up_move = d["High"].diff()
    down_move = -d["Low"].diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=d.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=d.index)
    atr14 = tr.ewm(alpha=1 / 14, adjust=False).mean().replace(0, np.nan)
    plus_di = 100 * plus_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr14
    minus_di = 100 * minus_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr14
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    d["ADX"] = dx.ewm(alpha=1 / 14, adjust=False).mean()

    return d.replace([np.inf, -np.inf], np.nan).dropna()


@st.cache_data(ttl=3600, show_spinner=False)
def load_stock(symbol, selected_period):
    # Fetch extra warm-up history so EMA200 is available for the first
    # evaluation date. The displayed/test period is trimmed afterwards.
    fetch_period = {"1y": "2y", "2y": "3y", "5y": "6y", "10y": "max"}[selected_period]
    raw = yf.download(symbol, period=fetch_period, interval="1d",
                      auto_adjust=True, progress=False, threads=False)
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    required = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in raw.columns for c in required):
        return pd.DataFrame()
    raw = raw[required].apply(pd.to_numeric, errors="coerce").dropna()
    if len(raw) < 230:
        return pd.DataFrame()
    data = add_indicators(raw)
    cutoff = data.index.max() - pd.DateOffset(years=int(selected_period[:-1]))
    return data.loc[data.index >= cutoff].copy()


def signal_series(d, strategy, factor_mode):
    below = d["Close"] < d["EMA20"]
    two_below = below & below.shift(1).fillna(False)
    trend = (
        (d["Close"] > d["EMA200"]) &
        (d["Close"] > d["EMA50"]) &
        (d["EMA20"] > d["EMA50"]) &
        (d["EMA50"] > d["EMA200"]) &
        d["EMA50_Rising"] &
        d["RSI"].between(52, 67) &
        (d["VolumeRatio"] >= 0.9)
    )
    if strategy == "OLD":
        buy = (
            (d["Close"] > d["EMA200"]) &
            (d["EMA20"] > d["EMA50"]) &
            (d["EMA50"] > d["EMA200"]) &
            d["RSI"].between(50, 68) &
            (d["VolumeRatio"] >= 0.8)
        )
        sell = below | (d["RSI"] < 45)
    elif strategy == "NEW":
        buy = trend
        sell = two_below | (d["RSI"] < 42)
    else:
        buy = trend
        sell = (d["Close"] < d["EMA50"]) | two_below | (d["RSI"] < 40)

    if factor_mode in ("BASE + VWAP", "BASE + VWAP + ADX"):
        buy = buy & (d["Close"] > d["VWAP20"])
    if factor_mode in ("BASE + ADX", "BASE + VWAP + ADX"):
        buy = buy & (d["ADX"] >= 18)
    return buy.fillna(False), sell.fillna(False)


def backtest_stock(stock, d, strategy, factor_mode, capital, risk_pct,
                   allocation_pct, cost_bps):
    if d.empty or len(d) < 3:
        return []
    buy, sell = signal_series(d, strategy, factor_mode)
    fee = safe_num(cost_bps) / 10000.0
    cash = safe_num(capital)
    pos = None
    trades = []

    for i in range(1, len(d)):
        row = d.iloc[i]
        prev = d.iloc[i - 1]
        date = d.index[i]

        # Exit decisions use the previous completed bar; simulated fill is today's open.
        if pos is not None:
            exit_reason = None
            exit_price = None
            op = safe_num(row["Open"])
            if bool(sell.iloc[i - 1]):
                # Signal was confirmed on the previous completed bar;
                # simulate the exit at today's open.
                exit_reason = "NEXT-OPEN SIGNAL EXIT"
                exit_price = op
            else:
                if strategy == "HYBRID":
                    pos["high_close"] = max(pos["high_close"], safe_num(prev["Close"]))
                    pos["stop"] = max(pos["stop"], pos["high_close"] - 3 * safe_num(prev["ATR"]))
                lo = safe_num(row["Low"])
                hi = safe_num(row["High"])
                if op <= pos["stop"]:
                    exit_price, exit_reason = op, "STOP GAP"
                elif lo <= pos["stop"]:
                    exit_price, exit_reason = pos["stop"], "ATR STOP"
                elif strategy != "HYBRID" and op >= pos["target"]:
                    exit_price, exit_reason = op, "TARGET GAP"
                elif strategy != "HYBRID" and hi >= pos["target"]:
                    exit_price, exit_reason = pos["target"], "ATR TARGET"
            if exit_reason and exit_price is not None:
                qty = int(safe_num(pos.get("qty"), 0))
                exit_price = safe_num(exit_price, 0.0)
                entry_price = safe_num(pos.get("entry"), 0.0)
                entry_fee = safe_num(pos.get("entry_fee"), 0.0)
                exit_fee = float(qty) * float(exit_price) * float(fee)
                cash += qty * exit_price - exit_fee
                gross = (exit_price - entry_price) * qty
                net = gross - entry_fee - exit_fee
                trades.append({
                    "Stock": stock, "Strategy": strategy, "Factor Test": factor_mode,
                    "Entry Date": pos["entry_date"], "Exit Date": date,
                    "Entry Price ₹": entry_price, "Exit Price ₹": exit_price,
                    "Quantity": qty, "Gross P&L ₹": gross,
                    "Total Fees ₹": entry_fee + exit_fee,
                    "Net P&L ₹": net,
                    "Return %": net / max(entry_price * qty, 1) * 100,
                    "Exit Reason": exit_reason
                })
                pos = None

        # Entry signal is from yesterday; fill at today's open.
        if pos is None and bool(buy.iloc[i - 1]):
            op = safe_num(row["Open"])
            atr = safe_num(prev["ATR"])
            if op <= 0 or atr <= 0:
                continue
            stop_distance = (3 if strategy == "HYBRID" else 2) * atr
            risk_cash = cash * risk_pct / 100
            allocation_cash = cash * allocation_pct / 100
            qty_risk = int(risk_cash / stop_distance)
            qty_alloc = int(allocation_cash / (op * (1 + fee)))
            qty_cash = int(cash / (op * (1 + fee)))
            qty = min(qty_risk, qty_alloc, qty_cash)
            if qty <= 0:
                continue
            entry_fee = qty * op * fee
            cash -= qty * op + entry_fee
            pos = {
                "qty": qty, "entry": op, "entry_fee": entry_fee,
                "entry_date": date, "stop": op - stop_distance,
                "target": op + 2 * stop_distance,
                "high_close": op
            }

    if pos is not None:
        last_date = d.index[-1]
        last_close = safe_num(d["Close"].iloc[-1], 0.0)
        qty = int(safe_num(pos.get("qty"), 0))
        entry_price = safe_num(pos.get("entry"), 0.0)
        entry_fee = safe_num(pos.get("entry_fee"), 0.0)
        exit_fee = float(qty) * float(last_close) * float(fee)
        cash += qty * last_close - exit_fee
        gross = (last_close - entry_price) * qty
        net = gross - entry_fee - exit_fee
        trades.append({
            "Stock": stock, "Strategy": strategy, "Factor Test": factor_mode,
            "Entry Date": pos["entry_date"], "Exit Date": last_date,
            "Entry Price ₹": entry_price, "Exit Price ₹": last_close,
            "Quantity": qty, "Gross P&L ₹": gross,
            "Total Fees ₹": entry_fee + exit_fee,
            "Net P&L ₹": net,
            "Return %": net / max(entry_price * qty, 1) * 100,
            "Exit Reason": "END OF DATA"
        })
    return trades


def summarize(trades, starting_capital):
    t = pd.DataFrame(trades)
    if t.empty:
        return {
            "Trades": 0, "Wins": 0, "Losses": 0, "Win Rate %": 0.0,
            "Net P&L ₹": 0.0, "Return on Starting Capital %": 0.0,
            "Profit Factor": 0.0, "Average Win ₹": 0.0,
            "Average Loss ₹": 0.0, "Max Losing Streak": 0
        }
    pnl = t["Net P&L ₹"]
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    streak = max_streak = 0
    for value in pnl:
        if value < 0:
            streak += 1
            max_streak = max(max_streak, streak)
        else:
            streak = 0
    net = float(pnl.sum())
    return {
        "Trades": int(len(t)),
        "Wins": int((pnl > 0).sum()),
        "Losses": int((pnl < 0).sum()),
        "Win Rate %": float((pnl > 0).mean() * 100),
        "Net P&L ₹": net,
        "Return on Starting Capital %": net / starting_capital * 100 if starting_capital else 0,
        "Profit Factor": pf_value(t),
        "Average Win ₹": float(wins.mean()) if len(wins) else 0.0,
        "Average Loss ₹": float(losses.mean()) if len(losses) else 0.0,
        "Max Losing Streak": int(max_streak)
    }


def make_zip(tables):
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as z:
        for name, frame in tables.items():
            z.writestr(name, frame.to_csv(index=False).encode("utf-8"))
    mem.seek(0)
    return mem.getvalue()


with st.sidebar:
    st.header("Research Settings")
    period_label = st.selectbox("Historical test period", list(PERIODS), index=0)
    capital = st.number_input("Virtual starting capital (₹)", 10000, 10000000, 100000, 5000)
    risk_pct = st.select_slider("Virtual risk budget (%)", options=[0.5, 1.0, 1.5, 2.0], value=1.0)
    allocation_pct = st.slider("Maximum allocation per stock (%)", 5, 50, 20, 5)
    cost_bps = st.select_slider("Estimated cost (BPS per side)", options=[0, 10, 20, 30], value=10)
    strategy = st.selectbox("Strategy", STRATEGIES, index=1)
    run = st.button("RUN HISTORICAL RESEARCH", type="primary", use_container_width=True)
    st.caption("No broker link, live order placement or real-money execution.")

st.info(
    "Reconstructed from the available 11.16 source. It is not a verified copy of the missing 11.15 file. "
    "The 1-year test fetches extra warm-up history for EMA200, then measures only the selected period."
)

if run:
    all_data = {}
    errors = {}
    bar = st.progress(0)
    for i, (stock, symbol) in enumerate(STOCKS.items(), start=1):
        try:
            frame = load_stock(symbol, PERIODS[period_label])
            if frame.empty:
                errors[stock] = "Insufficient or unavailable daily data"
            else:
                all_data[stock] = frame
        except Exception as exc:
            errors[stock] = str(exc)[:160]
        bar.progress(i / len(STOCKS))

    if not all_data:
        st.error("No historical data loaded. Check the app logs or retry later.")
    else:
        per_stock_capital = capital / len(all_data)
        summary_rows, trade_rows, factor_rows = [], [], []
        progress = st.progress(0)
        total = len(STRATEGIES) * len(FACTOR_MODES)
        done = 0

        for strat in STRATEGIES:
            for factor in FACTOR_MODES:
                current = []
                for stock, frame in all_data.items():
                    current.extend(backtest_stock(
                        stock, frame, strat, factor, per_stock_capital,
                        risk_pct, allocation_pct, cost_bps
                    ))
                metrics = summarize(current, capital)
                summary_rows.append({"Strategy": strat, "Factor Test": factor, **metrics})
                for item in current:
                    trade_rows.append(item)
                done += 1
                progress.progress(done / total)

        summary_df = pd.DataFrame(summary_rows)
        trades_df = pd.DataFrame(trade_rows)
        selected = summary_df[summary_df["Strategy"] == strategy].copy()
        factor_impact = selected[[
            "Factor Test", "Trades", "Win Rate %", "Net P&L ₹",
            "Return on Starting Capital %", "Profit Factor",
            "Average Win ₹", "Average Loss ₹", "Max Losing Streak"
        ]].copy()
        baseline = safe_num(
            selected.loc[selected["Factor Test"] == "BASELINE", "Net P&L ₹"].iloc[0]
        )
        factor_impact["P&L Difference vs Baseline ₹"] = factor_impact["Net P&L ₹"] - baseline

        st.session_state["kj1129"] = {
            "settings": {
                "Version": "11.29", "Period": period_label, "Strategy": strategy,
                "Virtual Capital ₹": capital, "Risk Budget %": risk_pct,
                "Allocation Cap %": allocation_pct, "Cost BPS/side": cost_bps,
                "Stocks Loaded": ", ".join(all_data.keys())
            },
            "summary": summary_df, "factor_impact": factor_impact,
            "trades": trades_df, "errors": errors
        }

state = st.session_state.get("kj1129")
if state:
    st.divider()
    st.subheader("1. Research Settings")
    st.json(state["settings"])

    st.subheader("2. OLD vs NEW vs HYBRID — All Factor Tests")
    st.dataframe(state["summary"].round(2), use_container_width=True, hide_index=True)

    st.subheader(f"3. Factor Impact — {state['settings']['Strategy']}")
    st.caption("Compare each filter with BASELINE. Filters may reduce trades; higher win rate alone is not proof of improvement.")
    st.dataframe(state["factor_impact"].round(2), use_container_width=True, hide_index=True)

    chart = go.Figure()
    chart.add_trace(go.Bar(
        x=state["factor_impact"]["Factor Test"],
        y=state["factor_impact"]["Net P&L ₹"],
        name="Net simulated P&L"
    ))
    chart.update_layout(title="Factor Test — Net Simulated P&L", xaxis_title="Test", yaxis_title="₹", height=360)
    st.plotly_chart(chart, use_container_width=True)

    st.subheader("4. Completed Trade History")
    st.dataframe(state["trades"].round(2), use_container_width=True, hide_index=True)

    if state["errors"]:
        st.subheader("Data Warnings")
        for stock, message in state["errors"].items():
            st.warning(f"{stock}: {message}")

    tables = {
        "strategy_factor_summary.csv": state["summary"],
        "factor_impact_selected_strategy.csv": state["factor_impact"],
        "completed_trade_history.csv": state["trades"],
    }
    st.download_button(
        "📦 Download all research reports (ZIP)",
        data=make_zip(tables),
        file_name="KJ_AI_Trader_11_29_Reports.zip",
        mime="application/zip",
        type="primary",
        use_container_width=True
    )
    st.download_button(
        "Download complete trade history (CSV)",
        data=state["trades"].to_csv(index=False).encode("utf-8"),
        file_name="KJ_AI_Trader_11_29_Trade_History.csv",
        mime="text/csv",
        use_container_width=True
    )
else:
    st.info("Select settings in the sidebar and press RUN HISTORICAL RESEARCH.")

# Source-code download is available inside the app itself.
try:
    with open(__file__, "rb") as source_file:
        source_bytes = source_file.read()
    st.sidebar.download_button(
        "⬇️ Download 11.29 Python Source Code",
        data=source_bytes,
        file_name="KJ_AI_Trader_11_29_app.py",
        mime="text/x-python",
        use_container_width=True
    )
except Exception:
    st.sidebar.caption("Source download button appears after deployment.")

st.divider()
st.caption(
    "Educational historical simulation only. No broker integration or live orders. "
    "Daily signals are evaluated on the prior completed bar and filled at the next open. "
    "VWAP20 is a rolling daily volume-weighted typical-price proxy, not intraday VWAP. "
    "ADX filter threshold is a research hypothesis (18), not a proven edge. "
    "Costs are simplified BPS estimates; taxes, slippage, liquidity, data errors and "
    "execution differences are not fully modeled. Historical results do not predict future results."
)
