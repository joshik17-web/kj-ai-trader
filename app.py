import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from datetime import datetime

# KJ AI Trader 11.30 — Integrated Research & Paper Simulation
# Educational historical research only. No broker connection or live orders.

st.set_page_config(page_title="KJ AI Trader 11.30", page_icon="📊", layout="wide")
st.title("KJ AI Trader 11.30")
st.caption("Automated seven-stock research scanner • Historical paper simulation • Reliability dashboard")

STOCKS = {
    "RELIANCE": "RELIANCE.NS",
    "LT": "LT.NS",
    "HDFCBANK": "HDFCBANK.NS",
    "SBIN": "SBIN.NS",
    "TCS": "TCS.NS",
    "BHARTIARTL": "BHARTIARTL.NS",
    "SUNPHARMA": "SUNPHARMA.NS",
}

@st.cache_data(ttl=900, show_spinner=False)
def fetch_stock(symbol, period):
    raw = yf.download(
        symbol, period=period, interval="1d",
        auto_adjust=True, progress=False, threads=False
    )
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    required = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in raw.columns for c in required):
        return pd.DataFrame()
    d = raw[required].copy()
    for c in required:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["Open", "High", "Low", "Close"])
    d = d[~d.index.duplicated(keep="last")].sort_index()
    if d.empty:
        return d

    d["EMA20"] = d["Close"].ewm(span=20, adjust=False).mean()
    d["EMA50"] = d["Close"].ewm(span=50, adjust=False).mean()
    d["EMA200"] = d["Close"].ewm(span=200, adjust=False).mean()

    change = d["Close"].diff()
    gain = change.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-change.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    d["RSI"] = 100 - 100 / (1 + rs)
    d.loc[(loss == 0) & (gain > 0), "RSI"] = 100
    d.loc[(loss == 0) & (gain == 0), "RSI"] = 50

    tr = pd.concat([
        d["High"] - d["Low"],
        (d["High"] - d["Close"].shift()).abs(),
        (d["Low"] - d["Close"].shift()).abs()
    ], axis=1).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1/14, adjust=False).mean()
    d["ATR_Pct"] = d["ATR"] / d["Close"] * 100
    d["VolumeAvg20"] = d["Volume"].rolling(20).mean()
    d["VolumeRatio"] = d["Volume"] / d["VolumeAvg20"].replace(0, np.nan)
    d["EMA50_Rising"] = d["EMA50"] > d["EMA50"].shift(5)
    return d.replace([np.inf, -np.inf], np.nan)

def scanner_row(stock, d):
    r = d.iloc[-1]
    checks = {
        "Close above EMA200": bool(r["Close"] > r["EMA200"]) if pd.notna(r["EMA200"]) else False,
        "EMA50 above EMA200": bool(r["EMA50"] > r["EMA200"]) if pd.notna(r["EMA200"]) else False,
        "EMA20 above EMA50": bool(r["EMA20"] > r["EMA50"]) if pd.notna(r["EMA50"]) else False,
        "EMA50 rising": bool(r["EMA50_Rising"]) if pd.notna(r["EMA50_Rising"]) else False,
        "RSI 48–68": bool(48 <= r["RSI"] <= 68) if pd.notna(r["RSI"]) else False,
        "Volume ratio ≥ 0.70": bool(r["VolumeRatio"] >= 0.70) if pd.notna(r["VolumeRatio"]) else False,
    }
    trend = sum(checks[k] for k in list(checks)[:4])
    momentum = checks["RSI 48–68"]
    volume = checks["Volume ratio ≥ 0.70"]
    total = sum(checks.values())
    if total == 6:
        state = "All conditions aligned"
    elif trend >= 3 and momentum:
        state = "Trend mostly aligned"
    elif trend >= 2:
        state = "Mixed conditions"
    else:
        state = "Weak trend conditions"
    return {
        "Stock": stock, "Latest Data Date": d.index[-1].date(),
        "Close ₹": round(float(r["Close"]), 2),
        "Research State": state, "Trend Checks": f"{trend}/4",
        "Momentum": "Pass" if momentum else "Not met",
        "Volume": "Pass" if volume else "Not met",
        "Conditions": f"{total}/6",
        "RSI": round(float(r["RSI"]), 1) if pd.notna(r["RSI"]) else np.nan,
        "Volume Ratio": round(float(r["VolumeRatio"]), 2) if pd.notna(r["VolumeRatio"]) else np.nan,
        "ATR %": round(float(r["ATR_Pct"]), 2) if pd.notna(r["ATR_Pct"]) else np.nan,
        "Data Status": "OK",
        **checks
    }

def simulate(d, capital, allocation_pct, fee_bps):
    empty_metrics = {
        "initial": capital, "ending": capital, "pnl": 0.0, "return": 0.0,
        "trades": 0, "win_rate": np.nan, "pf": np.nan, "max_dd": 0.0,
        "realized": 0.0, "unrealized": 0.0, "open": False,
        "open_value": 0.0, "exit_fee": 0.0, "max_loss_streak": 0,
        "avg_win": np.nan, "avg_loss": np.nan, "avg_hold": np.nan
    }
    if len(d) < 210:
        return pd.DataFrame(), empty_metrics, pd.Series(dtype=float)

    fee = fee_bps / 10000
    cash, qty = float(capital), 0
    entry_price, entry_fee, entry_date, invested = np.nan, 0.0, None, 0.0
    rows = []
    curve = [(d.index[200], cash)]

    for i in range(201, len(d)):
        signal = d.iloc[i-1]
        fill = d.iloc[i]
        date = d.index[i]
        op = float(fill["Open"])
        if not np.isfinite(op) or op <= 0:
            mark = float(fill["Close"]) if pd.notna(fill["Close"]) else 0
            curve.append((date, cash + qty * mark))
            continue

        exit_signal = (
            pd.notna(signal["EMA50"]) and pd.notna(signal["EMA20"]) and
            (signal["Close"] < signal["EMA50"] or signal["EMA20"] < signal["EMA50"])
        )
        entry_signal = (
            pd.notna(signal["EMA200"]) and pd.notna(signal["EMA50"]) and
            pd.notna(signal["EMA20"]) and pd.notna(signal["RSI"]) and
            pd.notna(signal["VolumeRatio"]) and
            signal["Close"] > signal["EMA200"] and
            signal["EMA50"] > signal["EMA200"] and
            signal["EMA20"] > signal["EMA50"] and
            bool(signal["EMA50_Rising"]) and
            48 <= signal["RSI"] <= 68 and signal["VolumeRatio"] >= 0.70
        )

        if qty > 0 and exit_signal:
            gross = qty * (op - entry_price)
            exit_value = qty * op
            exit_cost = exit_value * fee
            net = gross - entry_fee - exit_cost
            cash += exit_value - exit_cost
            rows.append({
                "Entry Date": entry_date, "Exit Date": date,
                "Entry Price ₹": round(entry_price, 2),
                "Exit Price ₹": round(op, 2), "Quantity": qty,
                "Invested ₹": round(invested, 2),
                "Gross P&L ₹": round(gross, 2),
                "Entry Fee ₹": round(entry_fee, 2),
                "Exit Fee ₹": round(exit_cost, 2),
                "Net P&L ₹": round(net, 2),
                "Return %": round(net / invested * 100, 3) if invested else 0,
                "Holding Sessions": int(d.index.get_loc(date) - d.index.get_loc(entry_date)),
                "Exit Reason": "Daily close below EMA50 or EMA20 below EMA50"
            })
            qty, entry_price, entry_fee, entry_date, invested = 0, np.nan, 0.0, None, 0.0
        elif qty == 0 and entry_signal:
            budget = min(cash, capital * allocation_pct / 100)
            candidate = int(budget / (op * (1 + fee)))
            if candidate > 0:
                gross_cost = candidate * op
                cost = gross_cost * fee
                if gross_cost + cost <= cash:
                    qty = candidate
                    entry_price, entry_date = op, date
                    entry_fee, invested = cost, gross_cost + cost
                    cash -= invested

        close = float(fill["Close"]) if pd.notna(fill["Close"]) else op
        curve.append((date, cash + qty * close))

    last_close = float(d.iloc[-1]["Close"])
    ending = cash + qty * last_close
    t = pd.DataFrame(rows)
    eq = pd.Series([v for _, v in curve], index=pd.to_datetime([x for x, _ in curve]))
    eq = eq[~eq.index.duplicated(keep="last")].sort_index()
    dd = (eq / eq.cummax() - 1) * 100
    realized = float(t["Net P&L ₹"].sum()) if not t.empty else 0.0
    open_value = qty * last_close
    estimated_exit_fee = open_value * fee if qty else 0.0
    unrealized = (last_close - entry_price) * qty - entry_fee - estimated_exit_fee if qty else 0.0

    if not t.empty:
        p = t["Net P&L ₹"]
        wins, losses = p[p > 0], p[p < 0]
        gross_wins = float(wins.sum())
        gross_losses = float(abs(losses.sum()))
        pf = gross_wins / gross_losses if gross_losses else (np.inf if gross_wins else 0.0)
        streak = max_streak = 0
        for is_loss in (p < 0).tolist():
            streak = streak + 1 if is_loss else 0
            max_streak = max(max_streak, streak)
        avg_win = float(wins.mean()) if len(wins) else np.nan
        avg_loss = float(losses.mean()) if len(losses) else np.nan
        avg_hold = float(t["Holding Sessions"].mean())
        win_rate = float((p > 0).mean() * 100)
    else:
        pf, max_streak, avg_win, avg_loss, avg_hold, win_rate = 0.0, 0, np.nan, np.nan, np.nan, np.nan

    metrics = {
        "initial": capital, "ending": ending, "pnl": ending-capital,
        "return": (ending/capital-1)*100 if capital else 0,
        "trades": len(t), "win_rate": win_rate, "pf": pf,
        "max_dd": float(dd.min()) if len(dd) else 0.0,
        "realized": realized, "unrealized": unrealized, "open": qty > 0,
        "open_value": open_value, "exit_fee": estimated_exit_fee,
        "max_loss_streak": max_streak, "avg_win": avg_win,
        "avg_loss": avg_loss, "avg_hold": avg_hold
    }
    return t, metrics, eq

def data_checks(stock, d):
    if d.empty:
        return {"Stock": stock, "Rows": 0, "Status": "No data"}
    ohlc = d[["Open", "High", "Low", "Close"]]
    bad_ohlc = (
        (d["High"] < ohlc[["Open", "Close", "Low"]].max(axis=1)) |
        (d["Low"] > ohlc[["Open", "Close", "High"]].min(axis=1))
    )
    today = pd.Timestamp.now(tz="Asia/Kolkata").date()
    idx_dates = pd.Index(d.index.date)
    return {
        "Stock": stock, "Rows": len(d),
        "First Date": d.index.min().date(), "Last Date": d.index.max().date(),
        "Duplicate Dates": int(idx_dates.duplicated(keep=False).sum()),
        "Future Rows": int(sum(x > today for x in idx_dates)),
        "Invalid Prices": int((ohlc <= 0).any(axis=1).sum()),
        "OHLC Errors": int(bad_ohlc.sum()),
        "Missing Volume": int(d["Volume"].isna().sum()),
        "Status": "Review" if bad_ohlc.any() or (ohlc <= 0).any(axis=1).any() else "OK"
    }

# Controls
with st.sidebar:
    st.header("Research Controls")
    period = st.selectbox("History", ["1y", "2y", "5y", "10y"], index=3)
    capital = st.number_input("Virtual capital per stock ₹", 10000, 10000000, 100000, 10000)
    allocation = st.slider("Maximum position allocation %", 5, 100, 20, 5)
    fee_bps = st.number_input("Estimated transaction cost per side (bps)", 0, 100, 10)
    if st.button("Refresh market data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    st.caption("Data refreshes from Yahoo Finance when loaded; cached for 15 minutes.")

frames, errors = {}, {}
with st.spinner("Fetching daily market data for the seven-stock universe..."):
    for name, symbol in STOCKS.items():
        try:
            frame = fetch_stock(symbol, period)
            if frame.empty:
                errors[name] = "Data unavailable"
            else:
                frames[name] = frame
        except Exception as exc:
            errors[name] = str(exc)[:140]

if not frames:
    st.error("No stock data could be loaded. Retry later; the free data source may be temporarily unavailable.")
    st.stop()

# Scanner dashboard
st.header("1. Automated Research Scanner")
st.info("This scanner reports indicator conditions only. It does not issue personalized live trading instructions.")
scan_rows = []
for name, frame in frames.items():
    if len(frame) < 205:
        scan_rows.append({"Stock": name, "Research State": "Insufficient history", "Data Status": "Need 205+ sessions"})
    else:
        scan_rows.append(scanner_row(name, frame))
scanner = pd.DataFrame(scan_rows)
st.dataframe(scanner, use_container_width=True, hide_index=True)
st.download_button("Download scanner report CSV", scanner.to_csv(index=False).encode("utf-8-sig"),
                   "KJ_research_scanner.csv", "text/csv")

st.subheader("Condition-by-condition explanation")
for name, frame in frames.items():
    if len(frame) < 205:
        continue
    with st.expander(f"{name} — latest condition audit"):
        r = frame.iloc[-1]
        cols = st.columns(3)
        items = [
            ("Close above EMA200", r["Close"] > r["EMA200"]),
            ("EMA50 above EMA200", r["EMA50"] > r["EMA200"]),
            ("EMA20 above EMA50", r["EMA20"] > r["EMA50"]),
            ("EMA50 rising over 5 sessions", r["EMA50_Rising"]),
            ("RSI in 48–68 range", 48 <= r["RSI"] <= 68 if pd.notna(r["RSI"]) else False),
            ("Volume ratio ≥ 0.70", r["VolumeRatio"] >= 0.70 if pd.notna(r["VolumeRatio"]) else False),
        ]
        for i, (label, passed) in enumerate(items):
            cols[i % 3].write(("✅ " if bool(passed) else "— ") + label)

# Historical paper simulation
st.divider()
st.header("2. Historical Paper Portfolio")
st.warning(
    "Historical hypothetical simulation only. Each stock has a separate virtual account. "
    "Signals use completed daily data and are filled at the next session open. "
    "No broker, live orders, or future-return guarantee."
)
st.write(
    "Entry rules: Close > EMA200, EMA50 > EMA200, EMA20 > EMA50, EMA50 rising over five sessions, "
    "RSI 48–68 and Volume Ratio ≥ 0.70. Exit rules: daily close below EMA50 OR EMA20 below EMA50. "
    "Estimated transaction cost is charged on entry and exit."
)

summaries, trade_frames, curves, metrics_by_stock = [], [], {}, {}
for name, frame in frames.items():
    trades, m, curve = simulate(frame, float(capital), int(allocation), int(fee_bps))
    metrics_by_stock[name] = m
    curves[name] = curve
    summaries.append({
        "Stock": name, "Initial Capital ₹": round(m["initial"], 2),
        "Ending Equity ₹": round(m["ending"], 2), "Net P&L ₹": round(m["pnl"], 2),
        "Return %": round(m["return"], 2), "Closed Trades": m["trades"],
        "Win Rate %": round(m["win_rate"], 2) if pd.notna(m["win_rate"]) else "—",
        "Profit Factor": round(m["pf"], 2) if np.isfinite(m["pf"]) else "∞",
        "Max Drawdown %": round(m["max_dd"], 2),
        "Realized P&L ₹": round(m["realized"], 2),
        "Unrealized P&L ₹": round(m["unrealized"], 2),
        "Open Position": "Yes" if m["open"] else "No"
    })
    if not trades.empty:
        trades.insert(0, "Stock", name)
        trade_frames.append(trades)

summary = pd.DataFrame(summaries)
st.dataframe(summary, use_container_width=True, hide_index=True)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Independent Virtual Capital", f"₹{summary['Initial Capital ₹'].sum():,.0f}")
c2.metric("Combined Ending Equity", f"₹{summary['Ending Equity ₹'].sum():,.0f}")
c3.metric("Combined P&L", f"₹{summary['Net P&L ₹'].sum():,.0f}")
c4.metric("Average Stock Return", f"{summary['Return %'].mean():.2f}%")
st.caption("Seven separate accounts are being added for display; this is not one shared portfolio.")

if trade_frames:
    ledger = pd.concat(trade_frames, ignore_index=True)
else:
    ledger = pd.DataFrame(columns=["Stock", "Entry Date", "Exit Date", "Net P&L ₹", "Holding Sessions"])
st.subheader("Complete simulated trade ledger")
if ledger.empty:
    st.info("No closed trades for the selected period.")
else:
    st.dataframe(ledger, use_container_width=True, hide_index=True)
    st.download_button("Download complete paper ledger CSV", ledger.to_csv(index=False).encode("utf-8-sig"),
                       "KJ_paper_trade_ledger.csv", "text/csv")

# Integrated diagnostics
st.divider()
st.header("3. Strategy Reliability Dashboard")
diag = []
concentration = []
for name, m in metrics_by_stock.items():
    diag.append({
        "Stock": name, "Average Winner ₹": round(m["avg_win"], 2) if pd.notna(m["avg_win"]) else "—",
        "Average Loser ₹": round(m["avg_loss"], 2) if pd.notna(m["avg_loss"]) else "—",
        "Max Consecutive Losses": m["max_loss_streak"],
        "Average Holding Sessions": round(m["avg_hold"], 1) if pd.notna(m["avg_hold"]) else "—",
        "Open Position Value ₹": round(m["open_value"], 2),
        "Estimated Exit Fee ₹": round(m["exit_fee"], 2)
    })
    if not ledger.empty:
        g = ledger[ledger["Stock"] == name]
        p = pd.to_numeric(g["Net P&L ₹"], errors="coerce").dropna()
        wins = p[p > 0]
        top3 = float(wins.nlargest(3).sum())
        gross_loss = float(abs(p[p < 0].sum()))
        concentration.append({
            "Stock": name, "Closed Trade Net P&L ₹": round(float(p.sum()), 2),
            "Top 3 Winners ₹": round(top3, 2),
            "Net P&L excluding top 3 ₹": round(float(p.sum()) - top3, 2),
            "Profit Factor excluding top 3": round((float(wins.sum()) - top3) / gross_loss, 2) if gross_loss else "—"
        })

diag_df = pd.DataFrame(diag)
st.subheader("Loss control and open-position diagnostics")
st.dataframe(diag_df, use_container_width=True, hide_index=True)
st.download_button("Download reliability diagnostics CSV", diag_df.to_csv(index=False).encode("utf-8-sig"),
                   "KJ_reliability_diagnostics.csv", "text/csv")

if concentration:
    st.subheader("Profit concentration — top three winners removed")
    st.caption("This is a sensitivity check on closed trades, not a new strategy result.")
    conc_df = pd.DataFrame(concentration)
    st.dataframe(conc_df, use_container_width=True, hide_index=True)
    st.download_button("Download concentration report CSV", conc_df.to_csv(index=False).encode("utf-8-sig"),
                       "KJ_profit_concentration.csv", "text/csv")

# Equity curves
st.subheader("Historical equity curves")
fig_eq = go.Figure()
for name, curve in curves.items():
    if not curve.empty:
        fig_eq.add_trace(go.Scatter(x=curve.index, y=curve.values, mode="lines", name=name))
fig_eq.update_layout(height=430, xaxis_title="Date", yaxis_title="Virtual equity ₹", legend_title="Stock")
st.plotly_chart(fig_eq, use_container_width=True)

# Individual stock chart
st.divider()
st.header("4. Individual Stock Research")
selected = st.selectbox("Choose stock", list(frames.keys()))
d = frames[selected]
last = d.iloc[-1]
k1, k2, k3, k4 = st.columns(4)
k1.metric("Latest Close", f"₹{last['Close']:.2f}")
k2.metric("RSI", f"{last['RSI']:.1f}" if pd.notna(last["RSI"]) else "—")
k3.metric("ATR", f"₹{last['ATR']:.2f}" if pd.notna(last["ATR"]) else "—")
k4.metric("Volume Ratio", f"{last['VolumeRatio']:.2f}" if pd.notna(last["VolumeRatio"]) else "—")

price_fig = go.Figure()
price_fig.add_trace(go.Candlestick(x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"], name="Daily price"))
for col in ["EMA20", "EMA50", "EMA200"]:
    price_fig.add_trace(go.Scatter(x=d.index, y=d[col], mode="lines", name=col))
price_fig.update_layout(height=520, xaxis_rangeslider_visible=False, yaxis_title="Adjusted price ₹")
st.plotly_chart(price_fig, use_container_width=True)

# Data integrity and errors
st.divider()
st.header("5. Data Health Monitor")
health = pd.DataFrame([data_checks(name, frame) for name, frame in frames.items()])
st.dataframe(health, use_container_width=True, hide_index=True)
st.download_button("Download data health report CSV", health.to_csv(index=False).encode("utf-8-sig"),
                   "KJ_data_health.csv", "text/csv")
for name, error in errors.items():
    st.warning(f"{name}: {error}")

st.caption(
    "KJ AI Trader 11.30 | Free Yahoo Finance data is best-effort and may be delayed, revised or unavailable. "
    "Streamlit Community Cloud is not a 24/7 background server; scanning occurs when the app runs/refreshes. "
    "This educational tool does not connect to brokers or place live trades."
)
