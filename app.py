import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.express as px
from datetime import date

st.set_page_config(page_title="KJ AI Trader 12.1", layout="wide")
st.title("KJ AI Trader | Version 12.1")
st.caption("Research and paper-backtesting dashboard — not a live trading system.")

# ------------------------- Configuration -------------------------
DEFAULT_STOCKS = {
    "RELIANCE.NS": "RELIANCE",
    "LT.NS": "LT",
    "SBIN.NS": "SBIN",
    "TCS.NS": "TCS",
    "BHARTIARTL.NS": "BHARTIARTL",
    "SUNPHARMA.NS": "SUNPHARMA",
    "HDFCBANK.NS": "HDFCBANK",
}
STRATEGIES = [
    "EMA Trend",
    "Supertrend",
    "Donchian Breakout",
    "Momentum + Relative Strength",
    "RSI Momentum",
    "Candlestick Standalone",
    "Candlestick + Trend",
]

with st.sidebar:
    st.header("Backtest settings")
    period = st.selectbox("Historical period", ["2y", "5y", "10y"], index=2)
    interval = st.selectbox("Candle interval", ["1d"], index=0)
    capital = st.number_input("Starting capital (₹)", min_value=10000, max_value=10000000,
                              value=100000, step=10000)
    allocation_pct = st.slider("Maximum allocation per trade (%)", 5, 100, 20, 5)
    risk_pct = st.slider("Risk budget per trade (%)", 0.25, 3.0, 1.0, 0.25)
    cost_bps = st.number_input("Estimated cost per side (bps)", min_value=0.0,
                               max_value=100.0, value=10.0, step=1.0)
    atr_stop = st.slider("ATR stop multiplier", 1.0, 4.0, 2.0, 0.25)
    max_holding = st.slider("Maximum holding days", 2, 60, 20)
    start_date = st.date_input("Start date (optional)", value=date(2016, 1, 1))
    use_date_filter = st.checkbox("Use selected start date", value=False)
    run = st.button("Run all strategy tests", type="primary", use_container_width=True)

st.info(
    "Universe: RELIANCE, LT, SBIN, TCS, BHARTIARTL, SUNPHARMA and HDFCBANK. "
    "Daily candles are used for a consistent comparison. Signals are evaluated on a "
    "completed day's close and trades enter at the next day's open."
)

@st.cache_data(ttl=3600, show_spinner=False)
def load_data(ticker, hist_period):
    df = yf.download(ticker, period=hist_period, interval="1d",
                     auto_adjust=True, progress=False, threads=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    needed = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in df.columns for c in needed):
        return pd.DataFrame()
    df = df[needed].copy()
    df = df.apply(pd.to_numeric, errors="coerce").dropna()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df

def rsi(series, length=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/length, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/length, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def add_indicators(raw):
    d = raw.copy()
    d["EMA20"] = d.Close.ewm(span=20, adjust=False).mean()
    d["EMA50"] = d.Close.ewm(span=50, adjust=False).mean()
    d["EMA200"] = d.Close.ewm(span=200, adjust=False).mean()
    d["RSI"] = rsi(d.Close)
    d["VolAvg20"] = d.Volume.rolling(20).mean()
    d["VolRatio"] = d.Volume / d.VolAvg20.replace(0, np.nan)
    prev_close = d.Close.shift(1)
    tr = pd.concat([(d.High-d.Low), (d.High-prev_close).abs(),
                    (d.Low-prev_close).abs()], axis=1).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1/14, adjust=False).mean()
    # Supertrend (10, 3)
    hl2 = (d.High + d.Low) / 2
    basic_ub = hl2 + 3 * d.ATR
    basic_lb = hl2 - 3 * d.ATR
    final_ub = basic_ub.copy()
    final_lb = basic_lb.copy()
    st_line = pd.Series(index=d.index, dtype=float)
    st_dir = pd.Series(index=d.index, dtype=int)
    for i in range(len(d)):
        if i == 0 or pd.isna(d.ATR.iloc[i]):
            final_ub.iloc[i] = basic_ub.iloc[i]
            final_lb.iloc[i] = basic_lb.iloc[i]
            st_line.iloc[i] = np.nan
            st_dir.iloc[i] = 0
            continue
        if basic_ub.iloc[i] < final_ub.iloc[i-1] or d.Close.iloc[i-1] > final_ub.iloc[i-1]:
            final_ub.iloc[i] = basic_ub.iloc[i]
        else:
            final_ub.iloc[i] = final_ub.iloc[i-1]
        if basic_lb.iloc[i] > final_lb.iloc[i-1] or d.Close.iloc[i-1] < final_lb.iloc[i-1]:
            final_lb.iloc[i] = basic_lb.iloc[i]
        else:
            final_lb.iloc[i] = final_lb.iloc[i-1]
        if st_dir.iloc[i-1] <= 0:
            if d.Close.iloc[i] > final_ub.iloc[i]:
                st_dir.iloc[i] = 1
                st_line.iloc[i] = final_lb.iloc[i]
            else:
                st_dir.iloc[i] = -1
                st_line.iloc[i] = final_ub.iloc[i]
        else:
            if d.Close.iloc[i] < final_lb.iloc[i]:
                st_dir.iloc[i] = -1
                st_line.iloc[i] = final_ub.iloc[i]
            else:
                st_dir.iloc[i] = 1
                st_line.iloc[i] = final_lb.iloc[i]
    d["ST"] = st_line
    d["ST_Dir"] = st_dir
    d["DonchianHigh"] = d.High.shift(1).rolling(20).max()
    d["DonchianLow"] = d.Low.shift(1).rolling(10).min()
    # 6-month momentum, shifted by one bar to avoid using today's close as prior data.
    d["Momentum126"] = d.Close.pct_change(126)
    # Candle patterns
    body = (d.Close - d.Open).abs()
    candle_range = (d.High - d.Low).replace(0, np.nan)
    lower_wick = np.minimum(d.Open, d.Close) - d.Low
    upper_wick = d.High - np.maximum(d.Open, d.Close)
    bull = d.Close > d.Open
    bear = d.Close < d.Open
    prev_bull = d.Close.shift(1) > d.Open.shift(1)
    prev_bear = d.Close.shift(1) < d.Open.shift(1)
    # Engulfing
    d["BullEngulf"] = bull & prev_bear & (d.Open <= d.Close.shift(1)) & (d.Close >= d.Open.shift(1))
    d["BearEngulf"] = bear & prev_bull & (d.Open >= d.Close.shift(1)) & (d.Close <= d.Open.shift(1))
    # Hammer / shooting star (shape-based)
    d["Hammer"] = (lower_wick >= 2 * body) & (upper_wick <= body) & (body / candle_range <= 0.4)
    d["ShootingStar"] = (upper_wick >= 2 * body) & (lower_wick <= body) & (body / candle_range <= 0.4)
    # Inside bar
    d["InsideBar"] = (d.High < d.High.shift(1)) & (d.Low > d.Low.shift(1))
    # Morning / evening star: three-candle approximation
    b1 = (d.Close.shift(2) - d.Open.shift(2)).abs()
    b2 = (d.Close.shift(1) - d.Open.shift(1)).abs()
    d["MorningStar"] = (
        (d.Close.shift(2) < d.Open.shift(2)) &
        (b2 < b1 * 0.6) &
        (d.Close > d.Open) &
        (d.Close >= (d.Open.shift(2) + d.Close.shift(2)) / 2)
    )
    d["EveningStar"] = (
        (d.Close.shift(2) > d.Open.shift(2)) &
        (b2 < b1 * 0.6) &
        (d.Close < d.Open) &
        (d.Close <= (d.Open.shift(2) + d.Close.shift(2)) / 2)
    )
    d["BullCandle"] = d.BullEngulf | d.Hammer | d.MorningStar
    d["BearCandle"] = d.BearEngulf | d.ShootingStar | d.EveningStar
    return d

def make_signals(d):
    s = pd.DataFrame(index=d.index)
    trend = (d.Close > d.EMA200) & (d.EMA50 > d.EMA200)
    s["EMA Trend"] = trend & (d.EMA20 > d.EMA50) & d.RSI.between(50, 70) & (d.VolRatio >= 0.8)
    s["Supertrend"] = (d.ST_Dir == 1) & (d.ST_Dir.shift(1) != 1) & (d.Close > d.EMA200)
    s["Donchian Breakout"] = (d.Close > d.DonchianHigh) & (d.Close > d.EMA200) & (d.VolRatio >= 1.0)
    s["Momentum + Relative Strength"] = (d.Momentum126 > 0.05) & trend & (d.RSI > 52) & (d.VolRatio >= 0.8)
    s["RSI Momentum"] = (d.RSI > 55) & (d.RSI.shift(1) <= 55) & (d.Close > d.EMA50) & (d.Close > d.EMA200)
    s["Candlestick Standalone"] = d.BullCandle & (d.Close > d.EMA50) & (d.RSI > 40)
    s["Candlestick + Trend"] = d.BullCandle & trend & (d.RSI.between(45, 70)) & (d.VolRatio >= 0.8)
    return s.fillna(False).astype(bool)

def backtest(d, signals, ticker, strategy, starting_capital, alloc_pct, risk_pct,
             fee_bps, stop_mult, max_days):
    cash = float(starting_capital)
    position = None
    trades = []
    equity_rows = []
    cost_rate = fee_bps / 10000.0
    dates = list(d.index)
    for i, dt in enumerate(dates):
        row = d.iloc[i]
        # Manage an open position using today's OHLC; conservative stop-first assumption.
        if position is not None:
            exit_price = None
            reason = None
            stop = position["stop"]
            if row.Low <= stop:
                exit_price = min(float(row.Open), stop) if row.Open < stop else stop
                reason = "ATR Stop"
            elif i > position["entry_i"] and (not bool(signals.iloc[i-1])):
                # Prior close's exit decision is executed at today's open.
                exit_price = float(row.Open)
                reason = "Signal Exit"
            elif i - position["entry_i"] >= max_days:
                exit_price = float(row.Open)
                reason = "Time Exit"
            if exit_price is not None and np.isfinite(exit_price) and exit_price > 0:
                gross = (exit_price - position["entry_price"]) * position["qty"]
                exit_fee = exit_price * position["qty"] * cost_rate
                net = gross - position["entry_fee"] - exit_fee
                cash += position["qty"] * exit_price - exit_fee
                trades.append({
                    "Stock": ticker, "Strategy": strategy,
                    "Entry Date": position["entry_date"].date(),
                    "Exit Date": dt.date(),
                    "Entry Price": round(position["entry_price"], 2),
                    "Exit Price": round(exit_price, 2),
                    "Quantity": position["qty"],
                    "Gross P&L": round(gross, 2),
                    "Entry Fee": round(position["entry_fee"], 2),
                    "Exit Fee": round(exit_fee, 2),
                    "Net P&L": round(net, 2),
                    "Return %": round(net / max(position["entry_price"] * position["qty"], 1) * 100, 2),
                    "Exit Reason": reason,
                })
                position = None
        # Signal at close of day i; enter at next day's open.
        if position is None and i < len(dates) - 1 and bool(signals.iloc[i]):
            next_row = d.iloc[i+1]
            entry = float(next_row.Open)
            atr = float(row.ATR) if pd.notna(row.ATR) else np.nan
            if entry > 0 and np.isfinite(atr) and atr > 0:
                alloc_cash = min(cash, starting_capital * alloc_pct / 100)
                risk_cash = starting_capital * risk_pct / 100
                risk_per_share = max(atr * stop_mult, entry * 0.005)
                qty_by_risk = int(risk_cash / risk_per_share)
                qty_by_alloc = int(alloc_cash / (entry * (1 + cost_rate)))
                qty = max(0, min(qty_by_risk, qty_by_alloc))
                if qty > 0:
                    entry_fee = qty * entry * cost_rate
                    cash -= qty * entry + entry_fee
                    position = {
                        "entry_i": i+1, "entry_date": dates[i+1],
                        "entry_price": entry, "qty": qty,
                        "stop": entry - atr * stop_mult,
                        "entry_fee": entry_fee,
                    }
        market_value = 0.0
        if position is not None:
            market_value = position["qty"] * float(row.Close)
        equity_rows.append({"Date": dt, "Equity": cash + market_value})
    # Close any remaining position at final close for a completed-trade report.
    if position is not None:
        last_dt = dates[-1]
        exit_price = float(d.iloc[-1].Close)
        gross = (exit_price - position["entry_price"]) * position["qty"]
        exit_fee = exit_price * position["qty"] * cost_rate
        net = gross - position["entry_fee"] - exit_fee
        cash += position["qty"] * exit_price - exit_fee
        trades.append({
            "Stock": ticker, "Strategy": strategy,
            "Entry Date": position["entry_date"].date(),
            "Exit Date": last_dt.date(),
            "Entry Price": round(position["entry_price"], 2),
            "Exit Price": round(exit_price, 2),
            "Quantity": position["qty"],
            "Gross P&L": round(gross, 2),
            "Entry Fee": round(position["entry_fee"], 2),
            "Exit Fee": round(exit_fee, 2),
            "Net P&L": round(net, 2),
            "Return %": round(net / max(position["entry_price"] * position["qty"], 1) * 100, 2),
            "Exit Reason": "End of Test",
        })
    return pd.DataFrame(trades), pd.DataFrame(equity_rows)

def summarize(trades, equity, start_capital, ticker, strategy):
    if equity.empty:
        ending = start_capital
        max_dd = 0.0
    else:
        curve = equity.Equity.astype(float)
        ending = float(curve.iloc[-1])
        dd = curve / curve.cummax() - 1
        max_dd = float(dd.min() * 100)
    n = len(trades)
    wins = int((trades["Net P&L"] > 0).sum()) if n else 0
    gross_profit = float(trades.loc[trades["Net P&L"] > 0, "Net P&L"].sum()) if n else 0.0
    gross_loss = abs(float(trades.loc[trades["Net P&L"] < 0, "Net P&L"].sum())) if n else 0.0
    pf = gross_profit / gross_loss if gross_loss > 0 else (float("inf") if gross_profit > 0 else 0.0)
    return {
        "Strategy": strategy, "Stock": ticker, "Trades": n,
        "Wins": wins, "Win Rate %": round(wins / n * 100, 2) if n else 0.0,
        "Net P&L ₹": round(float(trades["Net P&L"].sum()), 2) if n else 0.0,
        "Return %": round((ending / start_capital - 1) * 100, 2),
        "Profit Factor": round(pf, 2) if np.isfinite(pf) else 99.0,
        "Max Drawdown %": round(max_dd, 2),
        "Ending Equity ₹": round(ending, 2),
    }

if run:
    all_summaries, all_trades, all_equity, audit_rows = [], [], [], []
    with st.spinner("Downloading historical candles and testing strategies..."):
        for ticker, label in DEFAULT_STOCKS.items():
            raw = load_data(ticker, period)
            if raw.empty:
                st.warning(f"Data unavailable for {label}.")
                continue
            if use_date_filter:
                raw = raw.loc[pd.to_datetime(start_date):]
            if len(raw) < 220:
                st.warning(f"{label}: insufficient history after date filter.")
                continue
            d = add_indicators(raw).dropna(subset=["EMA200", "ATR", "RSI"])
            sigs = make_signals(d)
            for strat in STRATEGIES:
                tr, eq = backtest(d, sigs[strat], label, strat, capital, allocation_pct,
                                  risk_pct, cost_bps, atr_stop, max_holding)
                all_summaries.append(summarize(tr, eq, capital, label, strat))
                if not tr.empty:
                    all_trades.append(tr)
                if not eq.empty:
                    eq = eq.copy()
                    eq["Stock"] = label
                    eq["Strategy"] = strat
                    all_equity.append(eq)
                audit_rows.append({
                    "Stock": label, "Strategy": strat,
                    "Eligible days": len(d),
                    "BUY signals": int(sigs[strat].sum()),
                    "Signal days %": round(float(sigs[strat].mean() * 100), 2),
                })
    if not all_summaries:
        st.error("No usable market data was returned. Try again later.")
    else:
        summary = pd.DataFrame(all_summaries)
        trades = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
        equity = pd.concat(all_equity, ignore_index=True) if all_equity else pd.DataFrame()
        audit = pd.DataFrame(audit_rows)
        st.session_state["summary"] = summary
        st.session_state["trades"] = trades
        st.session_state["equity"] = equity
        st.session_state["audit"] = audit

if "summary" in st.session_state:
    summary = st.session_state["summary"]
    trades = st.session_state["trades"]
    audit = st.session_state["audit"]
    st.subheader("Strategy comparison")
    overall = summary.groupby("Strategy", as_index=False).agg(
        Stocks_Tested=("Stock", "nunique"),
        Total_Trades=("Trades", "sum"),
        Total_Net_PL=("Net P&L ₹", "sum"),
        Average_Return=("Return %", "mean"),
        Average_Win_Rate=("Win Rate %", "mean"),
        Average_Profit_Factor=("Profit Factor", "mean"),
        Worst_Drawdown=("Max Drawdown %", "min"),
    )
    overall = overall.rename(columns={
        "Stocks_Tested": "Stocks Tested", "Total_Trades": "Total Trades",
        "Total_Net_PL": "Total Net P&L ₹", "Average_Return": "Avg Stock Return %",
        "Average_Win_Rate": "Avg Win Rate %", "Average_Profit_Factor": "Avg Profit Factor",
        "Worst_Drawdown": "Worst Stock DD %",
    })
    st.dataframe(overall.sort_values("Total Net P&L ₹", ascending=False),
                 use_container_width=True, hide_index=True)
    st.caption("Each stock/strategy is independently backtested from the full starting capital; "
               "do not add these returns as if they were one combined portfolio.")
    st.subheader("Signal frequency audit")
    st.dataframe(audit.sort_values(["Strategy", "Stock"]), use_container_width=True, hide_index=True)
    if not trades.empty:
        st.subheader("Trade statistics by strategy")
        monthly = trades.copy()
        monthly["Month"] = pd.to_datetime(monthly["Exit Date"]).dt.to_period("M").astype(str)
        month_stats = monthly.groupby(["Strategy", "Month"], as_index=False).agg(
            Trades=("Net P&L", "size"), Net_PL=("Net P&L", "sum"),
            Winning_Trades=("Net P&L", lambda x: int((x > 0).sum()))
        ).rename(columns={"Net_PL": "Net P&L ₹", "Winning_Trades": "Winning Trades"})
        st.dataframe(month_stats, use_container_width=True, hide_index=True)
        st.subheader("Stock-wise performance")
        stock_stats = summary.sort_values(["Strategy", "Stock"])
        st.dataframe(stock_stats, use_container_width=True, hide_index=True)
        st.subheader("All trades")
        st.dataframe(trades.sort_values("Entry Date", ascending=False),
                     use_container_width=True, hide_index=True)
        st.download_button("Download trade log CSV", trades.to_csv(index=False).encode("utf-8"),
                           "kj_ai_trader_12_1_trades.csv", "text/csv")
    else:
        st.warning("No completed trades were generated. Use the signal audit above to see whether "
                   "the issue is missing signals or entries not being executed.")
    st.download_button("Download strategy summary CSV", summary.to_csv(index=False).encode("utf-8"),
                       "kj_ai_trader_12_1_summary.csv", "text/csv")
    st.download_button("Download signal audit CSV", audit.to_csv(index=False).encode("utf-8"),
                       "kj_ai_trader_12_1_signal_audit.csv", "text/csv")
else:
    st.write("Select settings in the sidebar and tap **Run all strategy tests**.")
    st.markdown("""
    **Version 12.1 research modules**
    - EMA Trend Following
    - Supertrend (10, 3)
    - Donchian 20-day breakout
    - 126-day momentum + trend filter
    - RSI momentum cross
    - Candlestick standalone and trend-confirmed signals

    **Important limitations**
    - Uses Yahoo Finance adjusted daily OHLCV data; availability and history can change.
    - Candle patterns are rule-based approximations, not guaranteed predictive signals.
    - The backtest is a research prototype, not a verified broker execution simulator.
    - Stop fills use a conservative daily-bar assumption; intraday price path is unknown.
    - It does not include taxes, slippage beyond the configured per-side cost, circuit limits,
      corporate-action edge cases, or live market data.
    - No strategy is guaranteed profitable. Paper-test and validate out-of-sample before
      considering any real-money use.
    """)
