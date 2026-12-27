import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go

st.set_page_config(page_title="KJ AI Trader 11.28", page_icon="📈", layout="wide")
st.title("KJ AI Trader 11.28")
st.caption("Seven-Stock Research Scanner | Historical Paper Simulation | Audit")

STOCKS = {
    "RELIANCE": "RELIANCE.NS",
    "LT": "LT.NS",
    "HDFCBANK": "HDFCBANK.NS",
    "SBIN": "SBIN.NS",
    "TCS": "TCS.NS",
    "BHARTIARTL": "BHARTIARTL.NS",
    "SUNPHARMA": "SUNPHARMA.NS",
}

@st.cache_data(ttl=1800)
def load_data(symbol, period):
    df = yf.download(
        symbol, period=period, interval="1d",
        auto_adjust=True, progress=False
    )
    if df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    required = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in df.columns for c in required):
        return pd.DataFrame()
    df = df[required].copy()
    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.dropna(subset=["Open", "High", "Low", "Close"], inplace=True)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return calculate_indicators(df)

def calculate_indicators(df):
    d = df.copy()
    d["EMA20"] = d["Close"].ewm(span=20, adjust=False).mean()
    d["EMA50"] = d["Close"].ewm(span=50, adjust=False).mean()
    d["EMA200"] = d["Close"].ewm(span=200, adjust=False).mean()

    delta = d["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    d["RSI"] = 100 - (100 / (1 + rs))
    d.loc[(loss == 0) & (gain > 0), "RSI"] = 100
    d.loc[(loss == 0) & (gain == 0), "RSI"] = 50

    tr = pd.concat([
        d["High"] - d["Low"],
        (d["High"] - d["Close"].shift()).abs(),
        (d["Low"] - d["Close"].shift()).abs()
    ], axis=1).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1/14, adjust=False).mean()
    d["VolumeAvg20"] = d["Volume"].rolling(20).mean()
    d["VolumeRatio"] = d["Volume"] / d["VolumeAvg20"].replace(0, np.nan)
    d["EMA50_Change"] = d["EMA50"] - d["EMA50"].shift(5)
    d["Above_EMA200"] = d["Close"] > d["EMA200"]
    d["EMA50_Above_EMA200"] = d["EMA50"] > d["EMA200"]
    d["EMA20_Above_EMA50"] = d["EMA20"] > d["EMA50"]
    return d.replace([np.inf, -np.inf], np.nan)

def run_paper_simulation(data, initial_capital, allocation_pct, fee_bps):
    """
    Educational historical simulation:
    - Signal is evaluated using completed session data.
    - Entry/exit is filled at the NEXT session open to avoid same-bar look-ahead.
    - Long-only, one position at a time for each stock.
    - Each stock is tested as an independent virtual account.
    - Open position at end is marked to last close, not force-closed.
    """
    df = data.copy()
    if len(df) < 210:
        return pd.DataFrame(), {
            "status": "Insufficient history",
            "initial_capital": initial_capital,
            "ending_equity": initial_capital,
            "net_pnl": 0.0,
            "return_pct": 0.0,
            "closed_trades": 0,
            "win_rate": np.nan,
            "profit_factor": np.nan,
            "max_drawdown_pct": 0.0,
            "open_position": False,
            "realized_pnl": 0.0,
            "unrealized_pnl": 0.0,
            "average_win": np.nan,
            "average_loss": np.nan,
            "average_holding": np.nan,
            "max_losing_streak": 0,
            "first_date": df.index[0] if len(df) else None,
            "last_date": df.index[-1] if len(df) else None,
        }, pd.Series(dtype=float)

    fee_rate = fee_bps / 10000.0
    cash = float(initial_capital)
    qty = 0
    entry_price = np.nan
    entry_date = None
    entry_fee = 0.0
    invested = 0.0
    trades = []
    # Include starting capital in the curve so drawdown has a valid baseline.
    equity_points = [(df.index[200], cash)]

    # Evaluate signal on day i-1 and execute on day i open.
    for i in range(201, len(df)):
        signal_row = df.iloc[i - 1]
        fill_row = df.iloc[i]
        fill_date = df.index[i]
        fill_open = float(fill_row["Open"])

        if not np.isfinite(fill_open) or fill_open <= 0:
            equity_points.append((fill_date, cash + (qty * float(fill_row["Close"]) if qty else 0)))
            continue

        exit_signal = (
            pd.notna(signal_row["EMA50"]) and
            pd.notna(signal_row["EMA20"]) and
            (
                signal_row["Close"] < signal_row["EMA50"] or
                signal_row["EMA20"] < signal_row["EMA50"]
            )
        )

        entry_signal = (
            pd.notna(signal_row["EMA200"]) and
            pd.notna(signal_row["EMA50"]) and
            pd.notna(signal_row["EMA20"]) and
            pd.notna(signal_row["EMA50_Change"]) and
            pd.notna(signal_row["RSI"]) and
            pd.notna(signal_row["VolumeRatio"]) and
            signal_row["Close"] > signal_row["EMA200"] and
            signal_row["EMA50"] > signal_row["EMA200"] and
            signal_row["EMA20"] > signal_row["EMA50"] and
            signal_row["EMA50_Change"] > 0 and
            48 <= signal_row["RSI"] <= 68 and
            signal_row["VolumeRatio"] >= 0.70
        )

        if qty > 0 and exit_signal:
            gross_value = qty * fill_open
            exit_fee = gross_value * fee_rate
            gross_pnl = qty * (fill_open - entry_price)
            net_pnl = gross_pnl - entry_fee - exit_fee
            cash += gross_value - exit_fee
            trades.append({
                "Entry Date": entry_date,
                "Exit Date": fill_date,
                "Entry Price ₹": round(entry_price, 2),
                "Exit Price ₹": round(fill_open, 2),
                "Quantity": int(qty),
                "Invested ₹": round(invested, 2),
                "Gross P&L ₹": round(gross_pnl, 2),
                "Entry Fee ₹": round(entry_fee, 2),
                "Exit Fee ₹": round(exit_fee, 2),
                "Net P&L ₹": round(net_pnl, 2),
                "Return %": round((net_pnl / invested) * 100, 3) if invested else 0,
                "Holding Sessions": int((df.index.get_loc(fill_date) - df.index.get_loc(entry_date))),
                "Exit Reason": "Close below EMA50 or EMA20 below EMA50",
            })
            qty = 0
            entry_price = np.nan
            entry_date = None
            entry_fee = 0.0
            invested = 0.0

        elif qty == 0 and entry_signal:
            budget = min(cash, initial_capital * allocation_pct / 100.0)
            # Quantity is calculated including the entry fee.
            qty_candidate = int(budget / (fill_open * (1 + fee_rate)))
            if qty_candidate > 0:
                gross_cost = qty_candidate * fill_open
                entry_fee_candidate = gross_cost * fee_rate
                total_cost = gross_cost + entry_fee_candidate
                if total_cost <= cash:
                    qty = qty_candidate
                    entry_price = fill_open
                    entry_date = fill_date
                    entry_fee = entry_fee_candidate
                    invested = total_cost
                    cash -= total_cost

        close_price = float(fill_row["Close"]) if pd.notna(fill_row["Close"]) else fill_open
        equity_points.append((fill_date, cash + (qty * close_price if qty else 0)))

    if len(df):
        last_date = df.index[-1]
        last_close = float(df.iloc[-1]["Close"])
        ending_equity = cash + (qty * last_close if qty else 0)
    else:
        last_date = None
        ending_equity = cash

    trades_df = pd.DataFrame(trades)
    net_pnl = ending_equity - initial_capital
    return_pct = (net_pnl / initial_capital) * 100 if initial_capital else 0

    if equity_points:
        eq = pd.Series(
            [x[1] for x in equity_points],
            index=pd.to_datetime([x[0] for x in equity_points]),
            dtype=float
        )
        eq = eq[~eq.index.duplicated(keep="last")].sort_index()
        running_peak = eq.cummax()
        drawdown = (eq / running_peak - 1) * 100
        max_dd = float(drawdown.min())
    else:
        eq = pd.Series(dtype=float)
        max_dd = 0.0

    if not trades_df.empty:
        wins = trades_df.loc[trades_df["Net P&L ₹"] > 0, "Net P&L ₹"].sum()
        losses = abs(trades_df.loc[trades_df["Net P&L ₹"] < 0, "Net P&L ₹"].sum())
        profit_factor = float(wins / losses) if losses > 0 else (float("inf") if wins > 0 else 0.0)
        win_rate = float((trades_df["Net P&L ₹"] > 0).mean() * 100)
    else:
        profit_factor = 0.0
        win_rate = np.nan

    open_position = qty > 0
    open_position_value = qty * last_close if open_position else 0.0
    estimated_exit_fee = open_position_value * fee_rate if open_position else 0.0
    open_unrealised = (last_close - entry_price) * qty - entry_fee - estimated_exit_fee if open_position else 0.0
    realized_pnl = float(trades_df["Net P&L ₹"].sum()) if not trades_df.empty else 0.0
    if not trades_df.empty:
        winning_trades = trades_df.loc[trades_df["Net P&L ₹"] > 0, "Net P&L ₹"]
        losing_trades = trades_df.loc[trades_df["Net P&L ₹"] < 0, "Net P&L ₹"]
        average_win = float(winning_trades.mean()) if len(winning_trades) else np.nan
        average_loss = float(losing_trades.mean()) if len(losing_trades) else np.nan
        average_holding = float(trades_df["Holding Sessions"].mean())
        losing_flags = (trades_df["Net P&L ₹"] < 0).tolist()
        streak = max_streak = 0
        for is_loss in losing_flags:
            streak = streak + 1 if is_loss else 0
            max_streak = max(max_streak, streak)
    else:
        average_win = average_loss = average_holding = np.nan
        max_streak = 0

    metrics = {
        "status": "OK",
        "initial_capital": float(initial_capital),
        "ending_equity": float(ending_equity),
        "net_pnl": float(net_pnl),
        "return_pct": float(return_pct),
        "closed_trades": int(len(trades_df)),
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "max_drawdown_pct": max_dd,
        "open_position": open_position,
        "open_qty": int(qty),
        "open_value": float(open_position_value),
        "open_unrealised": float(open_unrealised),
        "last_date": last_date,
        "first_date": df.index[200] if len(df) > 200 else None,
        "realized_pnl": realized_pnl,
        "unrealized_pnl": float(open_unrealised),
        "open_position_value": float(open_position_value),
        "estimated_exit_fee": float(estimated_exit_fee),
        "average_win": average_win,
        "average_loss": average_loss,
        "average_holding": average_holding,
        "max_losing_streak": int(max_streak),
    }
    return trades_df, metrics, eq

# Sidebar settings
st.sidebar.header("Research Settings")
period = st.sidebar.selectbox("Historical period", ["1y", "2y", "5y", "10y"], index=3)
selected_stock = st.sidebar.selectbox("Select stock", list(STOCKS.keys()))
if st.sidebar.button("REFRESH MARKET DATA"):
    st.cache_data.clear()

st.sidebar.divider()
st.sidebar.subheader("Paper Simulation Settings")
paper_capital = st.sidebar.number_input("Virtual capital per stock ₹", min_value=10000, max_value=10000000, value=100000, step=10000)
allocation_pct = st.sidebar.slider("Maximum allocation per position %", min_value=5, max_value=100, value=20, step=5)
fee_bps = st.sidebar.number_input("Estimated cost per side (basis points)", min_value=0, max_value=100, value=10, step=1)

@st.cache_data(ttl=1800)
def load_universe(period):
    result, errors = {}, {}
    for stock, symbol in STOCKS.items():
        try:
            frame = load_data(symbol, period)
            if not frame.empty:
                result[stock] = frame
            else:
                errors[stock] = "Data unavailable"
        except Exception as exc:
            errors[stock] = str(exc)[:150]
    return result, errors

with st.spinner("Loading historical market data for seven stocks..."):
    universe, errors = load_universe(period)

if not universe:
    st.error("Market data unavailable. Please retry later.")
    st.stop()

st.success(f"Successfully loaded {len(universe)} of {len(STOCKS)} stocks.")

# Scanner
st.header("1. Seven-Stock Research Scanner")
st.caption("Indicator alignment snapshot. It is not a live trade instruction.")
scanner_rows = []
for stock, frame in universe.items():
    if len(frame) < 205:
        scanner_rows.append({
            "Stock": stock, "Latest Date": frame.index[-1].date(),
            "Research State": "Insufficient history", "Trend Checks": "—",
            "Momentum": "—", "Volume": "—", "Conditions Met": "—",
            "Data Status": "Need 205+ sessions"
        })
        continue
    row = frame.iloc[-1]
    checks = {
        "Close > EMA200": pd.notna(row["EMA200"]) and row["Close"] > row["EMA200"],
        "EMA50 > EMA200": pd.notna(row["EMA50"]) and row["EMA50"] > row["EMA200"],
        "EMA20 > EMA50": pd.notna(row["EMA20"]) and row["EMA20"] > row["EMA50"],
        "EMA50 rising": pd.notna(row["EMA50_Change"]) and row["EMA50_Change"] > 0,
        "RSI 48–68": pd.notna(row["RSI"]) and 48 <= row["RSI"] <= 68,
        "Volume ratio ≥ 0.70": pd.notna(row["VolumeRatio"]) and row["VolumeRatio"] >= 0.70,
    }
    trend_count = sum(bool(checks[k]) for k in [
        "Close > EMA200", "EMA50 > EMA200", "EMA20 > EMA50", "EMA50 rising"
    ])
    momentum_ok = bool(checks["RSI 48–68"])
    volume_ok = bool(checks["Volume ratio ≥ 0.70"])
    total = sum(bool(v) for v in checks.values())
    if trend_count == 4 and momentum_ok and volume_ok:
        state = "All research conditions aligned"
    elif trend_count >= 3:
        state = "Trend conditions mostly aligned"
    elif trend_count >= 2:
        state = "Mixed conditions"
    else:
        state = "Trend conditions weak"
    scanner_rows.append({
        "Stock": stock, "Latest Date": frame.index[-1].date(),
        "Close ₹": round(float(row["Close"]), 2), "Research State": state,
        "Trend Checks": f"{trend_count}/4",
        "Momentum": "Pass" if momentum_ok else "Not met",
        "Volume": "Pass" if volume_ok else "Not met",
        "Conditions Met": f"{total}/6", "Data Status": "OK"
    })
scanner_df = pd.DataFrame(scanner_rows)
st.dataframe(scanner_df, use_container_width=True, hide_index=True)
st.download_button("Download Research Scanner CSV",
                   scanner_df.to_csv(index=False).encode("utf-8-sig"),
                   file_name="KJ_research_scanner.csv", mime="text/csv")
with st.expander("Scanner rule definitions"):
    st.write("Trend: Close above EMA200, EMA50 above EMA200, EMA20 above EMA50, and EMA50 rising over five sessions.")
    st.write("Momentum: RSI 48–68. Volume: current volume at least 0.70 times its 20-session average.")

# Historical paper simulation
st.divider()
st.header("2. Historical Paper Simulation")
st.warning(
    "Historical simulation only. Each stock is tested as a separate virtual account. "
    "It does not place orders or predict future returns. Results depend on data quality, "
    "the stated assumptions and the selected historical period."
)
st.markdown(
    "**Entry simulation:** all four trend conditions, RSI 48–68 and volume ratio ≥ 0.70 "
    "must be true at a completed daily close. The hypothetical entry is next session's open. "
    "**Exit simulation:** close below EMA50 OR EMA20 below EMA50 at a completed close; "
    "hypothetical exit is next session's open."
)
st.markdown(
    "**Costs:** the selected fee estimate is charged on both entry and exit. "
    "No taxes, slippage, market impact or corporate-action-specific adjustments beyond "
    "Yahoo Finance adjusted prices are modelled."
)

summary_rows = []
trade_records = []
equity_metrics = {}
equity_curves = {}
annual_records = []
for stock, frame in universe.items():
    trades, metrics, equity_curve = run_paper_simulation(
        frame, float(paper_capital), int(allocation_pct), int(fee_bps)
    )
    equity_metrics[stock] = metrics
    equity_curves[stock] = equity_curve
    summary_rows.append({
        "Stock": stock,
        "Initial Virtual Capital ₹": round(metrics["initial_capital"], 2),
        "Ending Equity ₹": round(metrics["ending_equity"], 2),
        "Net P&L ₹": round(metrics["net_pnl"], 2),
        "Return %": round(metrics["return_pct"], 2),
        "Closed Trades": metrics["closed_trades"],
        "Win Rate %": round(metrics["win_rate"], 2) if pd.notna(metrics["win_rate"]) else "—",
        "Profit Factor": round(metrics["profit_factor"], 2) if np.isfinite(metrics["profit_factor"]) else "∞",
        "Max Drawdown %": round(metrics["max_drawdown_pct"], 2),
        "Realized P&L ₹": round(metrics.get("realized_pnl", 0.0), 2),
        "Unrealized P&L ₹": round(metrics.get("unrealized_pnl", 0.0), 2),
        "Open Position": "Yes" if metrics["open_position"] else "No",
        "Status": metrics["status"],
    })
    if not equity_curve.empty:
        annual_end = equity_curve.resample("YE").last().dropna()
        prior_equity = float(paper_capital)
        for year_end, year_value in annual_end.items():
            year_return = (float(year_value) / prior_equity - 1) * 100 if prior_equity else 0.0
            annual_records.append({
                "Stock": stock, "Year": int(year_end.year),
                "Year-end Equity ₹": round(float(year_value), 2),
                "Annual Return %": round(year_return, 2)
            })
            prior_equity = float(year_value)
    if not trades.empty:
        trades.insert(0, "Stock", stock)
        trade_records.append(trades)

summary_df = pd.DataFrame(summary_rows)
st.subheader("Per-stock results")
st.caption(f"Each stock has its own independent virtual account of ₹{paper_capital:,.0f}; do not add the seven account returns as if they were one shared portfolio.")
st.dataframe(summary_df, use_container_width=True, hide_index=True)

total_initial = summary_df["Initial Virtual Capital ₹"].sum() if not summary_df.empty else 0
total_ending = summary_df["Ending Equity ₹"].sum() if not summary_df.empty else 0
total_net = total_ending - total_initial
avg_return = summary_df["Return %"].mean() if not summary_df.empty else 0
m1, m2, m3, m4 = st.columns(4)
m1.metric("Combined Independent Capital", f"₹{total_initial:,.0f}")
m2.metric("Combined Ending Equity", f"₹{total_ending:,.0f}")
m3.metric("Combined Net P&L", f"₹{total_net:,.0f}")
m4.metric("Average Stock Return", f"{avg_return:.2f}%")

if trade_records:
    all_trades = pd.concat(trade_records, ignore_index=True)
else:
    all_trades = pd.DataFrame(columns=[
        "Stock", "Entry Date", "Exit Date", "Entry Price ₹", "Exit Price ₹",
        "Quantity", "Invested ₹", "Gross P&L ₹", "Entry Fee ₹", "Exit Fee ₹",
        "Net P&L ₹", "Return %", "Holding Sessions", "Exit Reason"
    ])

st.subheader("Simulated transaction ledger")
if all_trades.empty:
    st.info("No completed simulated trades were generated for this period and rule set. This is a valid test result, not a software error.")
else:
    st.dataframe(all_trades, use_container_width=True, hide_index=True)
    st.download_button(
        "Download Paper Trade Ledger CSV",
        all_trades.to_csv(index=False).encode("utf-8-sig"),
        file_name="KJ_paper_trade_ledger.csv",
        mime="text/csv"
    )

# Detailed diagnostics and calendar-year performance
st.divider()
st.header("3. Performance Diagnostics")
diagnostic_rows = []
for stock, metrics in equity_metrics.items():
    diagnostic_rows.append({
        "Stock": stock,
        "Testing Start": metrics.get("first_date").date() if metrics.get("first_date") is not None else "—",
        "Testing End": metrics.get("last_date").date() if metrics.get("last_date") is not None else "—",
        "Average Winning Trade ₹": round(metrics.get("average_win"), 2) if pd.notna(metrics.get("average_win", np.nan)) else "—",
        "Average Losing Trade ₹": round(metrics.get("average_loss"), 2) if pd.notna(metrics.get("average_loss", np.nan)) else "—",
        "Average Holding Sessions": round(metrics.get("average_holding"), 1) if pd.notna(metrics.get("average_holding", np.nan)) else "—",
        "Maximum Consecutive Losing Trades": metrics.get("max_losing_streak", 0),
        "Open Position Value ₹": round(metrics.get("open_position_value", 0.0), 2),
        "Estimated Exit Fee ₹": round(metrics.get("estimated_exit_fee", 0.0), 2),
    })
diagnostic_df = pd.DataFrame(diagnostic_rows)
st.subheader("Trade and open-position diagnostics")
st.dataframe(diagnostic_df, use_container_width=True, hide_index=True)
st.download_button(
    "Download Performance Diagnostics CSV",
    diagnostic_df.to_csv(index=False).encode("utf-8-sig"),
    file_name="KJ_11_28_performance_diagnostics.csv",
    mime="text/csv"
)

annual_df = pd.DataFrame(annual_records)
st.subheader("Calendar-year performance")
if annual_df.empty:
    st.info("Annual performance is unavailable for the selected data range.")
else:
    st.caption("Each calendar-year return is measured from the previous year-end equity; the first year starts from the virtual starting capital.")
    st.dataframe(annual_df, use_container_width=True, hide_index=True)
    st.download_button(
        "Download Annual Performance CSV",
        annual_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="KJ_11_28_annual_performance.csv",
        mime="text/csv"
    )

st.download_button(
    "Download Paper Simulation Summary CSV",
    summary_df.to_csv(index=False).encode("utf-8-sig"),
    file_name="KJ_paper_simulation_summary.csv",
    mime="text/csv"
)

# Selected stock charts and audit
st.divider()
st.header("4. Individual Stock Analysis")
data = universe.get(selected_stock)
if data is None:
    st.warning("Selected stock data unavailable.")
    st.stop()
last = data.iloc[-1]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Latest Close", f"₹{last['Close']:.2f}")
c2.metric("RSI", f"{last['RSI']:.2f}" if pd.notna(last["RSI"]) else "N/A")
c3.metric("ATR", f"₹{last['ATR']:.2f}" if pd.notna(last["ATR"]) else "N/A")
c4.metric("Volume Ratio", f"{last['VolumeRatio']:.2f}" if pd.notna(last["VolumeRatio"]) else "N/A")

fig = go.Figure()
fig.add_trace(go.Candlestick(
    x=data.index, open=data["Open"], high=data["High"],
    low=data["Low"], close=data["Close"], name="Daily Price"
))
for col in ["EMA20", "EMA50", "EMA200"]:
    fig.add_trace(go.Scatter(x=data.index, y=data[col], mode="lines", name=col))
fig.update_layout(height=520, xaxis_rangeslider_visible=False, yaxis_title="Price ₹")
st.plotly_chart(fig, use_container_width=True)

rsi_fig = go.Figure()
rsi_fig.add_trace(go.Scatter(x=data.index, y=data["RSI"], name="RSI"))
rsi_fig.add_hline(y=70, line_dash="dash")
rsi_fig.add_hline(y=30, line_dash="dash")
rsi_fig.update_layout(height=260)
st.plotly_chart(rsi_fig, use_container_width=True)

st.header("5. Current Indicator Condition Audit")
conditions = {
    "Close above EMA200": bool(last["Above_EMA200"]) if pd.notna(last["Above_EMA200"]) else False,
    "EMA50 above EMA200": bool(last["EMA50_Above_EMA200"]) if pd.notna(last["EMA50_Above_EMA200"]) else False,
    "EMA20 above EMA50": bool(last["EMA20_Above_EMA50"]) if pd.notna(last["EMA20_Above_EMA50"]) else False,
    "EMA50 rising over 5 sessions": bool(last["EMA50_Change"] > 0) if pd.notna(last["EMA50_Change"]) else False,
    "RSI between 48 and 68": bool(48 <= last["RSI"] <= 68) if pd.notna(last["RSI"]) else False,
    "Volume ratio above 0.70": bool(last["VolumeRatio"] >= 0.70) if pd.notna(last["VolumeRatio"]) else False,
}
audit = pd.DataFrame([
    {"Condition": name, "Result": "TRUE" if value else "FALSE"}
    for name, value in conditions.items()
])
st.dataframe(audit, use_container_width=True, hide_index=True)

st.header("6. Historical Indicator Audit")
audit_columns = [
    "Open", "High", "Low", "Close", "Volume", "EMA20", "EMA50",
    "EMA200", "RSI", "ATR", "VolumeRatio", "Above_EMA200",
    "EMA50_Above_EMA200", "EMA20_Above_EMA50", "EMA50_Change"
]
audit_history = data[audit_columns].copy()
audit_history.index.name = "Date"
st.dataframe(audit_history.tail(100), use_container_width=True)

st.header("7. Data Quality")
quality = []
for stock, frame in universe.items():
    quality.append({
        "Stock": stock, "Rows": len(frame),
        "First Date": frame.index.min().date(),
        "Last Date": frame.index.max().date(),
        "Missing Close": int(frame["Close"].isna().sum()),
        "Missing Volume": int(frame["Volume"].isna().sum()),
    })
st.dataframe(pd.DataFrame(quality), use_container_width=True, hide_index=True)

st.header("8. Download Research Data")
st.download_button(
    "Download Selected Stock Audit CSV",
    audit_history.to_csv().encode("utf-8-sig"),
    file_name=f"{selected_stock}_research_audit.csv",
    mime="text/csv", use_container_width=True
)
st.download_button(
    "Download Universe Overview CSV",
    scanner_df.to_csv(index=False).encode("utf-8-sig"),
    file_name="KJ_11_28_scanner_overview.csv",
    mime="text/csv", use_container_width=True
)

for stock, error in errors.items():
    st.warning(f"{stock}: {error}")

st.divider()
st.caption(
    "KJ AI Trader 11.28 | Educational historical simulation only. "
    "No broker connection, no live orders and no personalized trading recommendations."
)
