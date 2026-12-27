import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from datetime import date, timedelta

st.set_page_config(page_title="KJ AI Trader 12.0", page_icon="📊", layout="wide")

# KJ AI Trader 12.0
# Historical market research + shared-capital paper simulation.
# No broker connection and no live order execution.

STOCKS = {
    "RELIANCE.NS": "RELIANCE",
    "LT.NS": "LT",
    "HDFCBANK.NS": "HDFCBANK",
    "SBIN.NS": "SBIN",
    "TCS.NS": "TCS",
    "BHARTIARTL.NS": "BHARTIARTL",
    "SUNPHARMA.NS": "SUNPHARMA",
}

st.title("KJ AI Trader 12.0")
st.caption("Historical Indian-stock research | Seven-stock universe | Shared-capital paper simulation")

with st.sidebar:
    st.header("Portfolio settings")
    history = st.selectbox("Historical data range", ["2y", "5y", "10y"], index=2)
    capital = st.number_input("Total shared virtual capital (₹)", 10000, 10000000, 100000, 10000)
    risk_pct = st.slider("Maximum portfolio risk budget per new trade (%)", 0.25, 2.0, 1.0, 0.25)
    allocation_pct = st.slider("Maximum capital allocation per stock (%)", 5, 40, 20, 5)
    max_positions = st.slider("Maximum simultaneous positions", 1, 7, 5)
    costs_bps = st.number_input("Estimated transaction cost (bps per side)", 0.0, 100.0, 10.0, 1.0)
    refresh = st.button("Refresh Yahoo Finance data", use_container_width=True)
    st.caption("Free Yahoo Finance data is best-effort; availability, adjustments and completeness are not guaranteed.")

@st.cache_data(ttl=900, show_spinner=False)
def fetch_all(period, refresh_token):
    result = {}
    for ticker, name in STOCKS.items():
        try:
            df = yf.download(ticker, period=period, interval="1d", auto_adjust=True,
                             progress=False, threads=False)
            if df is None or df.empty:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df.columns = [str(c).title() for c in df.columns]
            needed = ["Open", "High", "Low", "Close", "Volume"]
            if not set(needed).issubset(df.columns):
                continue
            df = df[needed].copy()
            for col in needed:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            idx = pd.to_datetime(df.index)
            if getattr(idx, "tz", None) is not None:
                idx = idx.tz_localize(None)
            df.index = idx.normalize()
            df = df[~df.index.duplicated(keep="last")].sort_index()
            df = df.dropna(subset=["Open", "High", "Low", "Close"])
            df = df[(df["Open"] > 0) & (df["High"] > 0) & (df["Low"] > 0) & (df["Close"] > 0)]
            df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
            df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
            df["EMA200"] = df["Close"].ewm(span=200, adjust=False).mean()
            change = df["Close"].diff()
            avg_gain = change.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
            avg_loss = (-change.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
            rs = avg_gain / avg_loss.replace(0, np.nan)
            df["RSI"] = 100 - (100 / (1 + rs))
            prev_close = df["Close"].shift(1)
            tr = pd.concat([
                df["High"] - df["Low"],
                (df["High"] - prev_close).abs(),
                (df["Low"] - prev_close).abs()
            ], axis=1).max(axis=1)
            df["ATR"] = tr.ewm(alpha=1/14, adjust=False).mean()
            df["VolumeAvg20"] = df["Volume"].rolling(20).mean()
            df["VolumeRatio"] = df["Volume"] / df["VolumeAvg20"].replace(0, np.nan)
            df["EMA50_Rising"] = df["EMA50"] > df["EMA50"].shift(5)
            # Entry signal is evaluated on the previous completed session.
            df["EntrySignal"] = (
                (df["Close"] > df["EMA200"]) &
                (df["EMA50"] > df["EMA200"]) &
                (df["EMA20"] > df["EMA50"]) &
                df["EMA50_Rising"] &
                df["RSI"].between(48, 68) &
                (df["VolumeRatio"] >= 0.70)
            )
            # Exit signal is also evaluated on the previous completed session.
            df["TrendExit"] = (df["Close"] < df["EMA50"]) | (df["EMA20"] < df["EMA50"])
            result[ticker] = df
        except Exception:
            continue
    return result

if refresh:
    st.cache_data.clear()

with st.spinner("Loading daily historical data for all seven stocks..."):
    data = fetch_all(history, str(date.today()) if refresh else "standard")

if not data:
    st.error("Yahoo Finance data could not be loaded. Try Refresh later.")
    st.stop()

# -------------------- Scanner --------------------
st.subheader("1. Current data and indicator scanner")
scanner_rows = []
for ticker, name in STOCKS.items():
    if ticker not in data:
        scanner_rows.append({"Stock": name, "Data status": "Unavailable"})
        continue
    valid = data[ticker].dropna(subset=["EMA200", "ATR", "RSI"])
    if valid.empty:
        scanner_rows.append({"Stock": name, "Data status": "Insufficient history"})
        continue
    r = valid.iloc[-1]
    checks = [
        r["Close"] > r["EMA200"],
        r["EMA50"] > r["EMA200"],
        r["EMA20"] > r["EMA50"],
        bool(r["EMA50_Rising"]),
        48 <= r["RSI"] <= 68,
        pd.notna(r["VolumeRatio"]) and r["VolumeRatio"] >= 0.70,
    ]
    score = int(sum(bool(x) for x in checks) / 6 * 100)
    state = "All research filters aligned" if score == 100 else (
        "Mostly aligned" if score >= 67 else ("Mixed" if score >= 34 else "Weak")
    )
    scanner_rows.append({
        "Stock": name,
        "Last data date": valid.index[-1].strftime("%d-%b-%Y"),
        "Close (₹)": round(float(r["Close"]), 2),
        "EMA20": round(float(r["EMA20"]), 2),
        "EMA50": round(float(r["EMA50"]), 2),
        "EMA200": round(float(r["EMA200"]), 2),
        "RSI": round(float(r["RSI"]), 1),
        "ATR": round(float(r["ATR"]), 2),
        "Volume ratio": round(float(r["VolumeRatio"]), 2) if pd.notna(r["VolumeRatio"]) else np.nan,
        "Filters passed": f"{sum(bool(x) for x in checks)}/6",
        "Research state": state,
    })
st.dataframe(pd.DataFrame(scanner_rows), use_container_width=True, hide_index=True)
st.caption("This scanner reports indicator alignment, not a live buy/sell recommendation.")

# -------------------- Reference price levels --------------------
st.subheader("2. Price-level research calculator")
st.caption("Reference close is the latest available historical close. Levels are formula-based examples, not executable orders.")
level_rows = []
for ticker, name in STOCKS.items():
    if ticker not in data:
        continue
    valid = data[ticker].dropna(subset=["ATR"])
    if valid.empty:
        continue
    r = valid.iloc[-1]
    ref = float(r["Close"])
    atr = float(r["ATR"])
    stop = ref - 2 * atr
    one_r = ref - stop
    level_rows.append({
        "Stock": name,
        "Reference close (₹)": round(ref, 2),
        "Illustrative stop level (₹)": round(stop, 2),
        "Illustrative target 1 (2R) (₹)": round(ref + 2 * one_r, 2),
        "Illustrative target 2 (3R) (₹)": round(ref + 3 * one_r, 2),
        "ATR (₹)": round(atr, 2),
    })
st.dataframe(pd.DataFrame(level_rows), use_container_width=True, hide_index=True)

# -------------------- Shared portfolio backtest --------------------
def simulate_portfolio(data_map, initial_cash, risk_percent, allocation_percent,
                       max_open_positions, fee_bps, start_day, end_day):
    cash = float(initial_cash)
    positions = {}
    trades = []
    equity_records = []
    fee_rate = fee_bps / 10000.0
    all_dates = sorted(set().union(*[set(df.index) for df in data_map.values()]))
    all_dates = [d for d in all_dates if start_day <= d.date() <= end_day]

    for day in all_dates:
        # 1) Manage open positions using today's actual OHLC.
        for ticker in list(positions.keys()):
            df = data_map[ticker]
            if day not in df.index:
                continue
            bar = df.loc[day]
            pos = positions[ticker]
            exit_price, exit_reason = None, None

            # Gap-through stop is filled at today's open.
            if float(bar["Open"]) <= pos["stop"]:
                exit_price, exit_reason = float(bar["Open"]), "Stop gap"
            # Conservative assumption if stop and target are both touched intraday:
            # stop is considered first because daily candles do not show intraday sequence.
            elif float(bar["Low"]) <= pos["stop"]:
                exit_price, exit_reason = pos["stop"], "Stop-loss"
            elif float(bar["Open"]) >= pos["target2"]:
                exit_price, exit_reason = float(bar["Open"]), "Target 2 gap"
            elif float(bar["High"]) >= pos["target2"]:
                exit_price, exit_reason = pos["target2"], "Target 2"
            else:
                loc = df.index.get_loc(day)
                if isinstance(loc, (int, np.integer)) and loc > 0:
                    prior = df.iloc[loc - 1]
                    if bool(prior["TrendExit"]):
                        exit_price, exit_reason = float(bar["Open"]), "Trend exit"

            if exit_price is not None:
                qty = pos["qty"]
                gross = (exit_price - pos["entry"]) * qty
                exit_fee = exit_price * qty * fee_rate
                total_cost = pos["entry_fee"] + exit_fee
                net = gross - total_cost
                cash += exit_price * qty - exit_fee
                trades.append({
                    "Stock": STOCKS[ticker],
                    "Entry date": pos["entry_date"],
                    "Exit date": day.date(),
                    "Entry price (₹)": round(pos["entry"], 2),
                    "Stop-loss (₹)": round(pos["stop"], 2),
                    "Target 1 (₹)": round(pos["target1"], 2),
                    "Target 2 (₹)": round(pos["target2"], 2),
                    "Sell/exit price (₹)": round(exit_price, 2),
                    "Quantity": qty,
                    "Gross P&L (₹)": round(gross, 2),
                    "Total costs (₹)": round(total_cost, 2),
                    "Net P&L (₹)": round(net, 2),
                    "Exit reason": exit_reason,
                    "Holding days": (day.date() - pos["entry_date"]).days,
                })
                del positions[ticker]

        # 2) New entries: previous completed day's signal, today's actual open fill.
        for ticker, df in data_map.items():
            if ticker in positions or len(positions) >= max_open_positions or day not in df.index:
                continue
            loc = df.index.get_loc(day)
            if not isinstance(loc, (int, np.integer)) or loc < 1:
                continue
            prior = df.iloc[loc - 1]
            today = df.iloc[loc]
            if not bool(prior["EntrySignal"]) or pd.isna(prior["ATR"]) or float(prior["ATR"]) <= 0:
                continue
            entry = float(today["Open"])
            if not np.isfinite(entry) or entry <= 0:
                continue
            stop = entry - 2.0 * float(prior["ATR"])
            if stop <= 0 or stop >= entry:
                continue
            risk_per_share = entry - stop
            risk_cash = cash * risk_percent / 100.0
            risk_qty = int(risk_cash / risk_per_share)
            allocation_cash = initial_cash * allocation_percent / 100.0
            allocation_qty = int(allocation_cash / entry)
            affordable_qty = int(cash / (entry * (1 + fee_rate)))
            qty = min(risk_qty, allocation_qty, affordable_qty)
            if qty <= 0:
                continue
            buy_value = entry * qty
            entry_fee = buy_value * fee_rate
            if buy_value + entry_fee > cash:
                continue
            cash -= buy_value + entry_fee
            positions[ticker] = {
                "entry": entry, "stop": stop,
                "target1": entry + 2 * risk_per_share,
                "target2": entry + 3 * risk_per_share,
                "qty": qty, "entry_date": day.date(), "entry_fee": entry_fee,
            }

        # 3) Daily mark-to-market equity for the entire shared portfolio.
        market_value = 0.0
        for ticker, pos in positions.items():
            df = data_map[ticker]
            if day in df.index:
                market_value += float(df.loc[day]["Close"]) * pos["qty"]
            else:
                market_value += pos["entry"] * pos["qty"]
        equity_records.append({
            "Date": day, "Cash (₹)": cash,
            "Open positions value (₹)": market_value,
            "Portfolio equity (₹)": cash + market_value,
        })

    # Close remaining open positions at final available close in selected period.
    if all_dates:
        final_day = all_dates[-1]
        for ticker in list(positions.keys()):
            df = data_map[ticker]
            available = df.loc[df.index <= final_day]
            if available.empty:
                continue
            last = available.iloc[-1]
            exit_price = float(last["Close"])
            pos = positions[ticker]
            qty = pos["qty"]
            gross = (exit_price - pos["entry"]) * qty
            exit_fee = exit_price * qty * fee_rate
            total_cost = pos["entry_fee"] + exit_fee
            net = gross - total_cost
            cash += exit_price * qty - exit_fee
            trades.append({
                "Stock": STOCKS[ticker], "Entry date": pos["entry_date"],
                "Exit date": available.index[-1].date(),
                "Entry price (₹)": round(pos["entry"], 2),
                "Stop-loss (₹)": round(pos["stop"], 2),
                "Target 1 (₹)": round(pos["target1"], 2),
                "Target 2 (₹)": round(pos["target2"], 2),
                "Sell/exit price (₹)": round(exit_price, 2),
                "Quantity": qty, "Gross P&L (₹)": round(gross, 2),
                "Total costs (₹)": round(total_cost, 2),
                "Net P&L (₹)": round(net, 2),
                "Exit reason": "End of test window",
                "Holding days": (available.index[-1].date() - pos["entry_date"]).days,
            })
            del positions[ticker]

    return pd.DataFrame(trades), pd.DataFrame(equity_records)

st.subheader("3. Historical portfolio test")
st.write("Choose the period to test. For calendar-year 2026 analysis, select 1-Jan-2026 through 31-Dec-2026 (or the latest available date).")
col_a, col_b = st.columns(2)
with col_a:
    start_day = st.date_input("Test start date", value=date(2026, 1, 1), min_value=date(2000, 1, 1), max_value=date.today())
with col_b:
    end_day = st.date_input("Test end date", value=date.today(), min_value=date(2000, 1, 1), max_value=date.today())

if start_day > end_day:
    st.error("Start date must be on or before end date.")
    st.stop()

if st.button("RUN VERSION 12.0 HISTORICAL TEST", type="primary", use_container_width=True):
    with st.spinner("Running shared-capital historical simulation..."):
        trades, equity = simulate_portfolio(
            data, capital, risk_pct, allocation_pct, max_positions,
            costs_bps, start_day, end_day
        )
    st.session_state["v12_trades"] = trades
    st.session_state["v12_equity"] = equity
    st.session_state["v12_test_settings"] = {
        "capital": capital, "risk": risk_pct, "allocation": allocation_pct,
        "max_positions": max_positions, "costs_bps": costs_bps,
        "start": str(start_day), "end": str(end_day), "history": history
    }

if "v12_trades" in st.session_state and "v12_equity" in st.session_state:
    trades = st.session_state["v12_trades"].copy()
    equity = st.session_state["v12_equity"].copy()
    settings = st.session_state.get("v12_test_settings", {})
    st.subheader("4. Results")
    if equity.empty:
        st.warning("No market sessions found in the selected test period. Check the date range and downloaded history.")
    else:
        final_equity = float(equity.iloc[-1]["Portfolio equity (₹)"])
        net_total = final_equity - float(settings.get("capital", capital))
        wins = int((trades["Net P&L (₹)"] > 0).sum()) if not trades.empty else 0
        losses = int((trades["Net P&L (₹)"] < 0).sum()) if not trades.empty else 0
        win_rate = wins / len(trades) * 100 if len(trades) else 0.0
        peaks = equity["Portfolio equity (₹)"].cummax()
        drawdown = (equity["Portfolio equity (₹)"] / peaks - 1) * 100
        max_dd = float(drawdown.min()) if len(drawdown) else 0.0
        gross_profit = float(trades.loc[trades["Net P&L (₹)"] > 0, "Net P&L (₹)"].sum()) if not trades.empty else 0.0
        gross_loss = abs(float(trades.loc[trades["Net P&L (₹)"] < 0, "Net P&L (₹)"].sum())) if not trades.empty else 0.0
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else (float("inf") if gross_profit > 0 else 0.0)
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Closed trades", f"{len(trades)}")
        m2.metric("Net P&L", f"₹{net_total:,.0f}")
        m3.metric("Final equity", f"₹{final_equity:,.0f}")
        m4.metric("Win rate", f"{win_rate:.1f}%")
        m5.metric("Max drawdown", f"{max_dd:.2f}%")
        st.write(f"**Profitable trades:** {wins}  |  **Loss-making trades:** {losses}  |  **Profit factor:** {profit_factor:.2f}")

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=equity["Date"], y=equity["Portfolio equity (₹)"], mode="lines", name="Portfolio equity"))
        fig.add_hline(y=float(settings.get("capital", capital)), line_dash="dash", annotation_text="Starting capital")
        fig.update_layout(height=360, xaxis_title="Date", yaxis_title="Portfolio value (₹)", margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig, use_container_width=True)

        if not trades.empty:
            trades["Exit date"] = pd.to_datetime(trades["Exit date"])
            trades["Entry date"] = pd.to_datetime(trades["Entry date"])
            trades["Month"] = trades["Exit date"].dt.to_period("M").astype(str)
            monthly = trades.groupby("Month").agg(
                Trades=("Net P&L (₹)", "count"),
                Profitable=("Net P&L (₹)", lambda x: int((x > 0).sum())),
                Loss_making=("Net P&L (₹)", lambda x: int((x < 0).sum())),
                Gross_profit=("Net P&L (₹)", lambda x: float(x[x > 0].sum())),
                Gross_loss=("Net P&L (₹)", lambda x: float(x[x < 0].sum())),
                Net_PnL=("Net P&L (₹)", "sum"),
            ).reset_index()
            monthly = monthly.rename(columns={
                "Month": "Month", "Loss_making": "Loss-making",
                "Gross_profit": "Winning P&L (₹)", "Gross_loss": "Losing P&L (₹)",
                "Net_PnL": "Net P&L (₹)"
            })
            st.subheader("5. Month-wise performance")
            st.dataframe(monthly.round(2), use_container_width=True, hide_index=True)

            st.subheader("6. Stock-wise performance")
            by_stock = trades.groupby("Stock").agg(
                Trades=("Net P&L (₹)", "count"),
                Wins=("Net P&L (₹)", lambda x: int((x > 0).sum())),
                Losses=("Net P&L (₹)", lambda x: int((x < 0).sum())),
                Net_PnL=("Net P&L (₹)", "sum"),
            ).reset_index().rename(columns={"Net_PnL": "Net P&L (₹)"})
            st.dataframe(by_stock.round(2), use_container_width=True, hide_index=True)

            st.subheader("7. Complete trade ledger")
            st.dataframe(trades.sort_values("Entry date", ascending=False), use_container_width=True, hide_index=True)
            st.download_button(
                "Download trade ledger CSV",
                trades.to_csv(index=False).encode("utf-8"),
                file_name="KJ_AI_Trader_12_0_trade_ledger.csv",
                mime="text/csv"
            )
            st.download_button(
                "Download monthly report CSV",
                monthly.to_csv(index=False).encode("utf-8"),
                file_name="KJ_AI_Trader_12_0_monthly_report.csv",
                mime="text/csv"
            )
        else:
            st.info("No completed trades were generated in this test window with the selected rules.")

        st.download_button(
            "Download daily portfolio equity CSV",
            equity.to_csv(index=False).encode("utf-8"),
            file_name="KJ_AI_Trader_12_0_equity_curve.csv",
            mime="text/csv"
        )

st.subheader("8. Selected stock chart")
selected = st.selectbox("Choose stock", list(STOCKS.keys()), format_func=lambda x: STOCKS[x])
if selected in data:
    chart_df = data[selected].tail(250)
    fig2 = go.Figure()
    fig2.add_trace(go.Candlestick(
        x=chart_df.index, open=chart_df["Open"], high=chart_df["High"],
        low=chart_df["Low"], close=chart_df["Close"], name="Daily price"
    ))
    for col in ["EMA20", "EMA50", "EMA200"]:
        fig2.add_trace(go.Scatter(x=chart_df.index, y=chart_df[col], mode="lines", name=col))
    fig2.update_layout(height=520, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig2, use_container_width=True)

st.subheader("9. Data and simulation rules")
st.markdown("""
- Historical OHLCV is fetched from Yahoo Finance with automatic price adjustment.
- Indicator conditions are calculated using daily candles.
- A signal from a completed candle is acted on only at the next session's Open in the simulation.
- Stop distance is set to 2 × ATR from the simulated entry; Target 1 is 2R and Target 2 is 3R.
- Target 2 or the stop closes the simulated position; Target 1 is displayed as a reference level, not a partial exit in this version.
- One shared cash balance is used across all seven stocks. Risk, per-stock allocation and maximum position count are enforced.
- Fees are estimated on both entry and exit. Taxes, slippage, market impact and actual broker charges may differ.
- If a daily candle touches both stop and target, stop-first is assumed conservatively because daily OHLC cannot reveal the intraday sequence.
- This is a historical research simulator, not a guarantee of future performance. Historical results can be misleading and data can be incomplete.
""")
st.info("Version 12.0 is for research and paper simulation only. It does not connect to a broker or place real orders. Streamlit Community Cloud is not a guaranteed 24/7 background service.")
