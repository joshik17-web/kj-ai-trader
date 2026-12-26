
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go

st.set_page_config(page_title="KJ AI Trader 11.5", page_icon="📈", layout="wide")
st.title("📈 KJ AI Trader 11.5")
st.caption("7-Stock Historical Backtesting | OLD vs NEW vs CONSISTENCY vs HYBRID | Educational use only")

STOCKS = {
    "RELIANCE": "RELIANCE.NS", "LT": "LT.NS", "HDFC BANK": "HDFCBANK.NS",
    "SBI": "SBIN.NS", "TCS": "TCS.NS", "BHARTI AIRTEL": "BHARTIARTL.NS",
    "SUN PHARMA": "SUNPHARMA.NS"
}
PERIODS = {"1 Year": "1y", "2 Years": "2y", "5 Years": "5y", "10 Years": "10y"}
STRATEGIES = ["OLD", "NEW", "CONSISTENCY", "HYBRID"]

st.sidebar.header("⚙️ Backtest Settings")
period_name = st.sidebar.selectbox("Historical Period", list(PERIODS), index=3)
capital = st.sidebar.number_input("Starting Capital (₹)", 10000, 10000000, 100000, 10000)
risk_pct = st.sidebar.slider("Risk Per Trade (%)", 0.25, 3.0, 1.0, 0.25)
allocation_pct = st.sidebar.slider("Maximum Capital Allocation (%)", 5, 100, 20, 5)
cost_bps = st.sidebar.number_input("Transaction Cost Per Side (BPS)", 0, 100, 10, 1)
run_button = st.sidebar.button("🚀 RUN 7-STOCK BACKTEST", type="primary", use_container_width=True)
st.sidebar.caption("Historical simulation only. No live trading or order execution.")

def calculate_indicators(df):
    df = df.copy()
    for span in (20, 50, 200):
        df[f"EMA{span}"] = df["Close"].ewm(span=span, adjust=False).mean()
    delta = df["Close"].diff()
    gain, loss = delta.clip(lower=0), -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI"] = 100 - 100 / (1 + rs)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - df["Close"].shift()).abs(),
        (df["Low"] - df["Close"].shift()).abs()
    ], axis=1).max(axis=1)
    df["ATR"] = tr.ewm(alpha=1/14, adjust=False).mean()
    df["VolumeAvg"] = df["Volume"].rolling(20).mean()
    df["VolumeRatio"] = df["Volume"] / df["VolumeAvg"].replace(0, np.nan)

    # Directional movement: preserve raw values before applying mutually exclusive filters.
    up_move = df["High"].diff()
    down_move = -df["Low"].diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    plus_di = 100 * plus_dm.ewm(alpha=1/14, adjust=False).mean() / df["ATR"].replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(alpha=1/14, adjust=False).mean() / df["ATR"].replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    df["ADX"] = dx.ewm(alpha=1/14, adjust=False).mean()
    df["EMA50_Rising"] = df["EMA50"] > df["EMA50"].shift(5)
    df["ADX_Rising"] = df["ADX"] >= df["ADX"].shift(3)
    return df.replace([np.inf, -np.inf], np.nan).dropna()

@st.cache_data(ttl=3600)
def download_stock_data(symbol, period):
    df = yf.download(symbol, period=period, interval="1d", auto_adjust=True, progress=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        if "Close" in df.columns.get_level_values(0):
            df.columns = df.columns.get_level_values(0)
        else:
            df.columns = df.columns.get_level_values(1)
    required = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in df.columns for c in required):
        return pd.DataFrame()
    df = df[required].copy()
    for c in required:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna()
    if len(df) < 220:
        return pd.DataFrame()
    return calculate_indicators(df)

def get_signals(df, strategy):
    # NEW entry rules are shared by NEW and HYBRID.
    new_buy = (
        (df["Close"] > df["EMA200"]) & (df["Close"] > df["EMA50"]) &
        (df["EMA20"] > df["EMA50"]) & (df["EMA50"] > df["EMA200"]) &
        df["EMA50_Rising"] & df["RSI"].between(52, 67) &
        (df["VolumeRatio"] >= 0.9) & (df["ADX"] >= 18)
    )
    below20 = df["Close"] < df["EMA20"]
    two_below = below20 & below20.shift(1).fillna(False)
    consistency_exit = (
        (df["Close"] < df["EMA50"]) | two_below | (df["RSI"] < 40)
    )
    if strategy == "OLD":
        buy = (
            (df["Close"] > df["EMA200"]) & (df["EMA20"] > df["EMA50"]) &
            (df["EMA50"] > df["EMA200"]) & df["RSI"].between(50, 68) &
            (df["VolumeRatio"] >= 0.8)
        )
        exit_signal = (df["Close"] < df["EMA20"]) | (df["RSI"] < 45)
    elif strategy in ("NEW", "HYBRID"):
        buy = new_buy
        if strategy == "NEW":
            exit_signal = two_below | (df["RSI"] < 42)
        else:
            exit_signal = consistency_exit
    else:
        buy = (
            (df["Close"] > df["EMA200"]) & (df["Close"] > df["EMA50"]) &
            (df["EMA20"] > df["EMA50"]) & (df["EMA50"] > df["EMA200"]) &
            df["EMA50_Rising"] & df["RSI"].between(53, 68) &
            (df["VolumeRatio"] >= 0.9) & (df["ADX"] >= 20) & df["ADX_Rising"]
        )
        exit_signal = consistency_exit
    return buy.fillna(False), exit_signal.fillna(False)

def run_backtest(df, strategy, starting_capital, risk, allocation, bps):
    if df.empty or len(df) < 2:
        return None
    buy_signal, exit_signal = get_signals(df, strategy)
    cash = float(starting_capital)
    qty = 0
    entry_price = entry_fee = stop_price = target_price = highest_close = 0.0
    entry_date = None
    fee_rate = bps / 10000
    trades, equity_rows = [], []
    trailing_strategy = strategy in ("CONSISTENCY", "HYBRID")

    for i in range(1, len(df)):
        date, row = df.index[i], df.iloc[i]
        op, hi, lo, close, atr = map(float, [row["Open"], row["High"], row["Low"], row["Close"], row["ATR"]])
        previous_buy = bool(buy_signal.iloc[i - 1])
        current_exit = bool(exit_signal.iloc[i])
        closed_today = False

        if qty > 0:
            if trailing_strategy and i > 1:
                prev_close = float(df["Close"].iloc[i - 1])
                prev_atr = float(df["ATR"].iloc[i - 1])
                highest_close = max(highest_close, prev_close)
                stop_price = max(stop_price, highest_close - 3 * prev_atr)

            exit_price, reason = None, None
            if lo <= stop_price:
                exit_price, reason = min(op, stop_price), "STOP / TRAILING STOP"
            elif not trailing_strategy and hi >= target_price:
                exit_price, reason = max(op, target_price), "TARGET"
            elif current_exit:
                exit_price, reason = close, "SIGNAL EXIT"

            if exit_price is not None:
                gross_value = qty * exit_price
                exit_fee = gross_value * fee_rate
                cash += gross_value - exit_fee
                gross_pnl = (exit_price - entry_price) * qty
                net_pnl = gross_pnl - entry_fee - exit_fee
                trades.append({
                    "Entry Date": entry_date, "Exit Date": date,
                    "Entry Price": round(entry_price, 2), "Exit Price": round(exit_price, 2),
                    "Quantity": qty, "Gross P&L": round(gross_pnl, 2),
                    "Net P&L": round(net_pnl, 2),
                    "Return %": round(net_pnl / max(entry_price * qty, 1) * 100, 2),
                    "Exit Reason": reason
                })
                qty = 0
                entry_price = entry_fee = stop_price = target_price = highest_close = 0.0
                entry_date = None
                closed_today = True

        # Prevent same-day exit and re-entry.
        if qty == 0 and not closed_today and previous_buy and atr > 0:
            entry = op
            stop_distance = (3 if trailing_strategy else 2) * atr
            risk_amount = cash * risk / 100
            risk_qty = int(risk_amount / stop_distance) if stop_distance > 0 else 0
            allocation_amount = cash * allocation / 100
            allocation_qty = int(allocation_amount / (entry * (1 + fee_rate))) if entry > 0 else 0
            new_qty = min(risk_qty, allocation_qty)
            if new_qty > 0:
                purchase_value = new_qty * entry
                buy_fee = purchase_value * fee_rate
                if purchase_value + buy_fee <= cash:
                    cash -= purchase_value + buy_fee
                    qty, entry_price, entry_fee, entry_date = new_qty, entry, buy_fee, date
                    stop_price = entry - stop_distance
                    target_price = entry + 2 * stop_distance if not trailing_strategy else 0.0
                    highest_close = entry

        market_value = qty * close
        equity_rows.append({"Date": date, "Equity": cash + market_value - market_value * fee_rate})

    if qty > 0:
        last_date, last_close = df.index[-1], float(df["Close"].iloc[-1])
        gross_value = qty * last_close
        exit_fee = gross_value * fee_rate
        cash += gross_value - exit_fee
        gross_pnl = (last_close - entry_price) * qty
        net_pnl = gross_pnl - entry_fee - exit_fee
        trades.append({
            "Entry Date": entry_date, "Exit Date": last_date,
            "Entry Price": round(entry_price, 2), "Exit Price": round(last_close, 2),
            "Quantity": qty, "Gross P&L": round(gross_pnl, 2),
            "Net P&L": round(net_pnl, 2),
            "Return %": round(net_pnl / max(entry_price * qty, 1) * 100, 2),
            "Exit Reason": "END OF DATA"
        })
        if equity_rows:
            equity_rows[-1]["Equity"] = cash

    equity = pd.DataFrame(equity_rows)
    if equity.empty:
        return None
    equity["Date"] = pd.to_datetime(equity["Date"])
    equity = equity.set_index("Date")
    trade_df = pd.DataFrame(trades)
    final_equity = float(cash)
    strategy_return = (final_equity / starting_capital - 1) * 100
    if not trade_df.empty:
        wins = trade_df[trade_df["Net P&L"] > 0]
        losses = trade_df[trade_df["Net P&L"] < 0]
        win_rate = len(wins) / len(trade_df) * 100
        gp, gl = wins["Net P&L"].sum(), abs(losses["Net P&L"].sum())
        pf = gp / gl if gl > 0 else (float("inf") if gp > 0 else 0)
        avg_trade = trade_df["Net P&L"].mean()
    else:
        win_rate = pf = avg_trade = 0
    dd = (equity["Equity"] / equity["Equity"].cummax() - 1) * 100
    yearly_equity = equity["Equity"].resample("YE").last()
    yearly_returns = yearly_equity.pct_change() * 100
    if len(yearly_returns):
        yearly_returns.iloc[0] = (yearly_equity.iloc[0] / starting_capital - 1) * 100
    yearly = pd.DataFrame({"Year": yearly_returns.index.year, "Return %": yearly_returns.values}).dropna()
    buy_hold = (float(df["Close"].iloc[-1]) / float(df["Close"].iloc[0]) - 1) * 100
    return {
        "final_capital": final_equity, "strategy_return": strategy_return,
        "buy_hold_return": buy_hold, "trades": len(trade_df), "win_rate": win_rate,
        "profit_factor": pf, "max_drawdown": float(dd.min()), "average_trade": avg_trade,
        "positive_years": int((yearly["Return %"] > 0).sum()), "total_years": len(yearly),
        "yearly": yearly, "equity": equity, "drawdown": dd, "trade_history": trade_df
    }

if run_button:
    st.session_state["kj115_results"] = {}
    st.session_state["kj115_errors"] = {}
    st.session_state["kj115_period"] = period_name
    progress, status = st.progress(0), st.empty()
    results, errors = {}, {}
    for number, (stock, symbol) in enumerate(STOCKS.items(), start=1):
        status.write(f"Downloading and testing {stock}...")
        try:
            data = download_stock_data(symbol, PERIODS[period_name])
            if data.empty:
                errors[stock] = "Insufficient or unavailable historical data"
            else:
                results[stock] = {
                    "data": data,
                    "strategies": {
                        s: run_backtest(data, s, capital, risk_pct, allocation_pct, cost_bps)
                        for s in STRATEGIES
                    }
                }
        except Exception as exc:
            errors[stock] = str(exc)
        progress.progress(number / len(STOCKS))
    st.session_state["kj115_results"] = results
    st.session_state["kj115_errors"] = errors
    status.success("Historical backtesting completed.")

results = st.session_state.get("kj115_results", {})
errors = st.session_state.get("kj115_errors", {})
if not results:
    st.info("Set the historical period and settings, then tap RUN 7-STOCK BACKTEST.")
else:
    st.divider()
    st.header("📊 Multi-Stock Performance Dashboard")
    rows = []
    for stock, item in results.items():
        for strategy in STRATEGIES:
            r = item["strategies"].get(strategy)
            if r is None:
                continue
            rows.append({
                "Stock": stock, "Strategy": strategy,
                "Return %": round(r["strategy_return"], 2),
                "Buy & Hold %": round(r["buy_hold_return"], 2),
                "Trades": r["trades"], "Win Rate %": round(r["win_rate"], 2),
                "Profit Factor": round(r["profit_factor"], 2) if np.isfinite(r["profit_factor"]) else "∞",
                "Max Drawdown %": round(r["max_drawdown"], 2),
                "Positive Years": f'{r["positive_years"]}/{r["total_years"]}'
            })
    summary = pd.DataFrame(rows)
    st.dataframe(summary, use_container_width=True, hide_index=True)
    summary_csv = summary.to_csv(index=False).encode("utf-8-sig")
    st.download_button("📥 Download Summary CSV", summary_csv, "kj_trader_11_5_summary.csv", "text/csv")

    st.subheader("📈 Strategy Average Returns")
    avg = summary.groupby("Strategy")["Return %"].mean().reindex(STRATEGIES)
    cols = st.columns(4)
    for col, strategy in zip(cols, STRATEGIES):
        col.metric(f"{strategy} Average", f"{avg.get(strategy, 0):.2f}%")
    fig = go.Figure(go.Bar(x=avg.index, y=avg.values, text=[f"{v:.2f}%" for v in avg.values], textposition="outside"))
    fig.update_layout(title="Average Return Comparison", yaxis_title="Return (%)", height=400)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("✅ Positive Return Stocks")
    for strategy in STRATEGIES:
        subset = summary[summary["Strategy"] == strategy]
        positive = int((subset["Return %"] > 0).sum())
        st.write(f"**{strategy}:** {positive} / {len(subset)} stocks positive")

    st.divider()
    st.header("📅 Year-wise Consistency Analysis")
    yearly_rows = []
    for stock, item in results.items():
        for strategy in STRATEGIES:
            r = item["strategies"].get(strategy)
            if r is not None and not r["yearly"].empty:
                for _, yr in r["yearly"].iterrows():
                    yearly_rows.append({"Stock": stock, "Strategy": strategy, "Year": int(yr["Year"]), "Return %": round(float(yr["Return %"]), 2)})
    yearly_all = pd.DataFrame(yearly_rows)
    if not yearly_all.empty:
        selected_year_strategy = st.selectbox("Select Strategy for Year-wise Analysis", STRATEGIES, index=3, key="kj115_year_strategy")
        yearly_view = yearly_all[yearly_all["Strategy"] == selected_year_strategy]
        st.dataframe(yearly_view, use_container_width=True, hide_index=True)
        yearly_avg = yearly_view.groupby("Year")["Return %"].mean().reset_index()
        fig_year = go.Figure(go.Bar(x=yearly_avg["Year"].astype(str), y=yearly_avg["Return %"], text=[f"{v:.2f}%" for v in yearly_avg["Return %"]], textposition="outside"))
        fig_year.update_layout(title=f"{selected_year_strategy} Average Yearly Returns", yaxis_title="Return (%)", height=400)
        st.plotly_chart(fig_year, use_container_width=True)

    st.divider()
    st.header("🔍 Individual Stock Analysis")
    selected_stock = st.selectbox("Select Stock", list(results), key="kj115_stock")
    selected_strategy = st.selectbox("Select Strategy", STRATEGIES, index=3, key="kj115_strategy")
    r = results[selected_stock]["strategies"].get(selected_strategy)
    if r is not None:
        st.subheader(f"{selected_stock} - {selected_strategy}")
        metric_cols = st.columns(4)
        metric_cols[0].metric("Strategy Return", f'{r["strategy_return"]:.2f}%')
        metric_cols[1].metric("Buy & Hold Return", f'{r["buy_hold_return"]:.2f}%')
        metric_cols[2].metric("Profit Factor", f'{r["profit_factor"]:.2f}' if np.isfinite(r["profit_factor"]) else "∞")
        metric_cols[3].metric("Maximum Drawdown", f'{r["max_drawdown"]:.2f}%')
        metric_cols2 = st.columns(4)
        metric_cols2[0].metric("Total Trades", r["trades"])
        metric_cols2[1].metric("Win Rate", f'{r["win_rate"]:.2f}%')
        metric_cols2[2].metric("Positive Years", f'{r["positive_years"]}/{r["total_years"]}')
        metric_cols2[3].metric("Average Trade P&L", f'₹{r["average_trade"]:,.2f}')
        st.subheader("📈 Equity Curve")
        equity_fig = go.Figure(go.Scatter(x=r["equity"].index, y=r["equity"]["Equity"], mode="lines", name="Strategy Equity"))
        equity_fig.add_hline(y=capital, line_dash="dash", annotation_text="Starting Capital")
        equity_fig.update_layout(yaxis_title="Capital (₹)", height=400)
        st.plotly_chart(equity_fig, use_container_width=True)
        st.subheader("📉 Drawdown")
        dd_fig = go.Figure(go.Scatter(x=r["drawdown"].index, y=r["drawdown"].values, mode="lines", fill="tozeroy", name="Drawdown"))
        dd_fig.update_layout(yaxis_title="Drawdown (%)", height=300)
        st.plotly_chart(dd_fig, use_container_width=True)
        st.subheader("📋 Trade History")
        history = r["trade_history"]
        if not history.empty:
            st.dataframe(history, use_container_width=True, hide_index=True)
            trade_csv = history.to_csv(index=False).encode("utf-8-sig")
            st.download_button("📥 Download Trade History CSV", trade_csv, f"{selected_stock}_{selected_strategy}_trades.csv", "text/csv")
        else:
            st.info("No completed trades for this stock and strategy.")

if errors:
    st.divider()
    st.subheader("⚠️ Stocks with Data / Backtest Errors")
    for stock, message in errors.items():
        st.warning(f"{stock}: {message}")

st.divider()
st.caption("KJ AI Trader 11.5 | Historical paper-backtesting only. Backtested results do not predict future performance.")
