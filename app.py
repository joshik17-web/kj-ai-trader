import io
import time
import zipfile
from datetime import date

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf
import requests

st.set_page_config(page_title="KJ AI Trader 11.32 | Portfolio Fibonacci", page_icon="📐", layout="wide")
st.title("📐 KJ AI Trader 11.32 — Fibonacci Portfolio Research")
st.caption("Historical portfolio simulation | Nifty LargeMidcap 250 | No live orders")

UNIVERSE_URLS = [
    "https://nsearchives.nseindia.com/content/indices/ind_niftylargemidcap250list.csv",
    "https://www.niftyindices.com/IndexConstituent/ind_niftylargemidcap250_list.csv",
]
PIVOT = 5
FIB = 0.786


def fetch_universe():
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0 Safari/537.36",
        "Accept": "text/csv,*/*",
        "Referer": "https://www.niftyindices.com/",
    }
    errors = []
    for url in UNIVERSE_URLS:
        try:
            response = requests.get(url, headers=headers, timeout=25)
            response.raise_for_status()
            frame = pd.read_csv(io.StringIO(response.text))
            symbol_col = next((c for c in frame.columns if str(c).strip().lower() == "symbol"), None)
            if symbol_col is None:
                raise ValueError("CSV mein Symbol column nahi mila.")
            symbols = frame[symbol_col].astype(str).str.strip().replace({"": np.nan, "nan": np.nan}).dropna().drop_duplicates().tolist()
            if len(symbols) < 200:
                raise ValueError(f"Constituent list incomplete: {len(symbols)} symbols.")
            return symbols, url
        except Exception as exc:
            errors.append(f"{url}: {str(exc)[:150]}")
    raise RuntimeError("Nifty LargeMidcap 250 list download nahi hui. " + " | ".join(errors))


def normalize_download(raw, ticker):
    if raw is None or raw.empty:
        return pd.DataFrame()
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        if ticker in df.columns.get_level_values(-1):
            df = df.xs(ticker, axis=1, level=-1, drop_level=True)
        elif ticker in df.columns.get_level_values(0):
            df = df[ticker]
        else:
            return pd.DataFrame()
    needed = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in df.columns for c in needed):
        return pd.DataFrame()
    df = df[needed].copy()
    for col in needed:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df = df[(df["Close"] > 0) & (df["Volume"] >= 0)]
    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    df.index = idx
    return df[~df.index.duplicated(keep="last")].sort_index()


@st.cache_data(ttl=3600, show_spinner=False)
def download_market_data(symbols, period="2y"):
    result, errors = {}, {}
    tickers = [f"{s}.NS" for s in symbols]
    for start in range(0, len(tickers), 25):
        chunk = tickers[start:start + 25]
        try:
            raw = yf.download(tickers=chunk, period=period, interval="1d", auto_adjust=True,
                              group_by="ticker", progress=False, threads=True, timeout=30)
            for symbol, ticker in zip(symbols[start:start + 25], chunk):
                try:
                    df = normalize_download(raw, ticker)
                    if len(df) >= 230:
                        result[symbol] = df
                    else:
                        errors[symbol] = f"Insufficient daily history ({len(df)} rows)."
                except Exception as exc:
                    errors[symbol] = str(exc)[:150]
        except Exception as exc:
            for symbol in symbols[start:start + 25]:
                errors[symbol] = f"Yahoo batch error: {str(exc)[:120]}"
        time.sleep(0.15)
    return result, errors


def pivot_flags(df, width=PIVOT):
    highs, lows = df["High"], df["Low"]
    n = len(df)
    ph, pl = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    for i in range(width, n - width):
        hw = highs.iloc[i-width:i+width+1]
        lw = lows.iloc[i-width:i+width+1]
        ph[i] = highs.iloc[i] == hw.max() and int((hw == highs.iloc[i]).sum()) == 1
        pl[i] = lows.iloc[i] == lw.min() and int((lw == lows.iloc[i]).sum()) == 1
    return ph, pl


def generate_entry_candidates(symbol, source, start_ts, end_ts, min_turnover_cr):
    """Create one candidate per confirmed swing setup; no portfolio sizing here."""
    df = source.copy()
    df["Turnover"] = df["Close"] * df["Volume"]
    df["AvgTurnover20"] = df["Turnover"].rolling(20, min_periods=20).mean()
    ph, pl = pivot_flags(df, PIVOT)
    last_low, last_high = None, None
    setup_used = False
    candidates = []

    for i in range(len(df)):
        confirmed_idx = i - PIVOT
        if confirmed_idx >= PIVOT and ph[confirmed_idx]:
            if last_low is not None and confirmed_idx > last_low["idx"]:
                last_high = {"idx": confirmed_idx, "price": float(df["High"].iloc[confirmed_idx])}
                setup_used = False
        if confirmed_idx >= PIVOT and pl[confirmed_idx]:
            last_low = {"idx": confirmed_idx, "price": float(df["Low"].iloc[confirmed_idx])}
            if last_high is not None and last_high["idx"] <= confirmed_idx:
                last_high = None
                setup_used = False

        dt = df.index[i]
        if dt < start_ts or dt > end_ts or last_low is None or last_high is None or setup_used:
            continue
        lo, hi = last_low["price"], last_high["price"]
        if hi <= lo:
            continue
        fib_level = hi - (hi - lo) * FIB
        row = df.iloc[i]
        avg_turnover = row["AvgTurnover20"]
        if pd.isna(avg_turnover) or avg_turnover < min_turnover_cr * 1e7:
            continue
        touched = float(row["Low"]) <= fib_level and float(row["Close"]) < hi
        if touched:
            entry_price = min(float(row["Open"]), fib_level) if float(row["Open"]) < fib_level else fib_level
            candidates.append({
                "Date": dt, "Stock": symbol, "Entry Price": float(entry_price),
                "Target": float(hi), "Swing Low": float(lo), "Swing High": float(hi),
                "Fibonacci 78.6%": float(fib_level),
                "Average Turnover ₹Cr": float(avg_turnover / 1e7),
            })
            setup_used = True
    return candidates


def run_portfolio_simulation(data_map, start_date, end_date, initial_capital, allocation, max_positions, min_turnover_cr):
    start_ts, end_ts = pd.Timestamp(start_date), pd.Timestamp(end_date)
    candidates, errors = [], {}
    for symbol, df in data_map.items():
        try:
            candidates.extend(generate_entry_candidates(symbol, df, start_ts, end_ts, min_turnover_cr))
        except Exception as exc:
            errors[symbol] = f"Signal calculation: {str(exc)[:150]}"

    candidates.sort(key=lambda x: (x["Date"], -x["Average Turnover ₹Cr"], x["Stock"]))
    candidate_by_date = {}
    for item in candidates:
        candidate_by_date.setdefault(item["Date"], []).append(item)

    all_dates = sorted(set(d for df in data_map.values() for d in df.index if start_ts <= d <= end_ts))
    cash = float(initial_capital)
    holdings = {}
    completed = []
    skipped = []
    equity_curve = []
    entry_count = 0
    for dt in all_dates:
        # New entries are processed before today's exits; exit proceeds become available next session.
        todays = candidate_by_date.get(dt, [])
        for signal in todays:
            symbol = signal["Stock"]
            if symbol in holdings:
                skipped.append({**signal, "Reason": "Same stock already held"})
                continue
            if len(holdings) >= max_positions:
                skipped.append({**signal, "Reason": "Maximum simultaneous positions reached"})
                continue
            budget = min(float(allocation), cash)
            shares = int(budget // signal["Entry Price"])
            if shares < 1:
                skipped.append({**signal, "Reason": "Insufficient cash for one whole share"})
                continue
            invested = shares * signal["Entry Price"]
            cash -= invested
            holdings[symbol] = {
                **signal, "Shares": shares, "Invested Amount": invested,
                "Entry Date": dt, "Entry Index": dt,
            }
            entry_count += 1

        # Existing positions can hit target only after their entry session.
        for symbol in list(holdings.keys()):
            pos = holdings[symbol]
            df = data_map[symbol]
            if dt <= pos["Entry Date"] or dt not in df.index:
                continue
            high = float(df.loc[dt, "High"])
            if high >= pos["Target"]:
                exit_price = float(pos["Target"])
                proceeds = pos["Shares"] * exit_price
                pnl = proceeds - pos["Invested Amount"]
                cash += proceeds
                completed.append({
                    "Stock": symbol, "Entry Date": pos["Entry Date"].date().isoformat(),
                    "Entry Price": round(pos["Entry Price"], 2), "Shares": pos["Shares"],
                    "Invested Amount": round(pos["Invested Amount"], 2),
                    "Exit Date": dt.date().isoformat(), "Exit Price": round(exit_price, 2),
                    "Exit Value": round(proceeds, 2), "Target": round(pos["Target"], 2),
                    "Swing Low": round(pos["Swing Low"], 2), "Swing High": round(pos["Swing High"], 2),
                    "Fibonacci 78.6%": round(pos["Fibonacci 78.6%"], 2),
                    "Average Turnover ₹Cr": round(pos["Average Turnover ₹Cr"], 2),
                    "Booked P&L": round(pnl, 2),
                    "Booked P&L %": round(pnl / pos["Invested Amount"] * 100, 2),
                    "Status": "TARGET EXIT",
                })
                del holdings[symbol]

        market_value = 0.0
        unrealized = 0.0
        for symbol, pos in holdings.items():
            df = data_map[symbol]
            available = df.loc[df.index <= dt]
            if available.empty:
                continue
            close = float(available["Close"].iloc[-1])
            market_value += pos["Shares"] * close
            unrealized += pos["Shares"] * close - pos["Invested Amount"]
        equity_curve.append({
            "Date": dt, "Cash Balance": cash, "Open Positions": len(holdings),
            "Open Market Value": market_value, "Unrealized P&L": unrealized,
            "Portfolio Equity": cash + market_value,
        })

    open_rows = []
    for symbol, pos in holdings.items():
        df = data_map[symbol]
        available = df.loc[df.index <= end_ts]
        if available.empty:
            continue
        last_date = available.index[-1]
        last_close = float(available["Close"].iloc[-1])
        market_value = pos["Shares"] * last_close
        running = market_value - pos["Invested Amount"]
        open_rows.append({
            "Stock": symbol, "Entry Date": pos["Entry Date"].date().isoformat(),
            "Entry Price": round(pos["Entry Price"], 2), "Shares": pos["Shares"],
            "Invested Amount": round(pos["Invested Amount"], 2),
            "Last Date": last_date.date().isoformat(), "Last Close": round(last_close, 2),
            "Current Market Value": round(market_value, 2), "Target": round(pos["Target"], 2),
            "Running P&L": round(running, 2),
            "Running P&L %": round(running / pos["Invested Amount"] * 100, 2),
            "Average Turnover ₹Cr": round(pos["Average Turnover ₹Cr"], 2),
        })

    completed_df = pd.DataFrame(completed)
    open_df = pd.DataFrame(open_rows)
    skipped_df = pd.DataFrame(skipped)
    equity_df = pd.DataFrame(equity_curve)
    cash_end = cash
    open_value = float(open_df["Current Market Value"].sum()) if not open_df.empty else 0.0
    open_cost = float(open_df["Invested Amount"].sum()) if not open_df.empty else 0.0
    realized = float(completed_df["Booked P&L"].sum()) if not completed_df.empty else 0.0
    unrealized = float(open_df["Running P&L"].sum()) if not open_df.empty else 0.0
    final_equity = cash_end + open_value
    total_pnl = final_equity - initial_capital
    summary = pd.DataFrame([{
        "Start Date": str(start_date), "End Date": str(end_date),
        "Initial Capital": round(initial_capital, 2),
        "Per Stock Allocation Cap": round(allocation, 2),
        "Maximum Simultaneous Positions": max_positions,
        "Entry Count": entry_count,
        "Booked Target Exits": len(completed_df),
        "Year-End Open Positions": len(open_df),
        "Skipped Signals": len(skipped_df),
        "Cash Balance at Year End": round(cash_end, 2),
        "Open Positions Cost": round(open_cost, 2),
        "Open Positions Market Value": round(open_value, 2),
        "Booked P&L": round(realized, 2),
        "Open Running P&L": round(unrealized, 2),
        "Total Portfolio P&L": round(total_pnl, 2),
        "Final Portfolio Balance": round(final_equity, 2),
        "Portfolio Return %": round(total_pnl / initial_capital * 100, 2),
        "Liquidity Filter ₹Cr/day": min_turnover_cr,
        "Fibonacci Level": "78.6%", "Target": "Prior confirmed swing high", "Stop Loss": "None",
    }])
    return summary, completed_df, open_df, skipped_df, equity_df, errors


def make_zip(summary, completed, open_df, skipped, equity, errors, settings):
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as z:
        sheets = [
            ("portfolio_summary.csv", summary), ("booked_exits.csv", completed),
            ("year_end_open_positions.csv", open_df), ("skipped_signals.csv", skipped),
            ("daily_equity_curve.csv", equity),
            ("data_warnings.csv", pd.DataFrame([{"Stock": k, "Warning": v} for k, v in errors.items()])),
        ]
        for name, frame in sheets:
            z.writestr(name, frame.to_csv(index=False).encode("utf-8-sig"))
        z.writestr("settings.txt", settings)
        z.writestr("README.txt", (
            "Portfolio accounting: initial cash + realized P&L + unrealized P&L = final equity. "
            "Each position buys whole shares only, up to the per-stock allocation cap. "
            "Maximum simultaneous holdings are capped. Unused cash remains cash. "
            "Exit proceeds from a target hit are available to new entries from the next session. "
            "No stop-loss, brokerage, taxes, slippage, or market impact are included. "
            "Current index constituents cause survivorship bias. Daily OHLC cannot resolve intraday order. "
            "Historical simulation only; not an investment recommendation or guarantee."
        ))
    mem.seek(0)
    return mem.getvalue()


st.sidebar.header("Portfolio Settings")
period_choice = st.sidebar.selectbox("Research window", ["1 Year", "2 Years"], index=0)
initial_capital = st.sidebar.number_input("Initial balance (₹)", min_value=25000, max_value=10000000, value=250000, step=25000)
allocation = st.sidebar.number_input("Maximum allocation per stock (₹)", min_value=5000, max_value=initial_capital, value=25000, step=5000)
max_positions = st.sidebar.number_input("Maximum simultaneous stocks", min_value=1, max_value=50, value=10, step=1)
min_turnover_cr = st.sidebar.number_input("Minimum 20-day average traded value (₹ crore/day)", min_value=1.0, max_value=100.0, value=5.0, step=1.0)
run = st.sidebar.button("RUN ₹2.5 LAKH PORTFOLIO RESEARCH", type="primary", use_container_width=True)
st.sidebar.caption("78.6% retracement | Prior swing high target | No stop-loss")

st.info(
    "Portfolio rules: ₹2,50,000 starting cash, up to ₹25,000 per stock, maximum 10 simultaneous holdings. "
    "Whole shares only; unused cash stays in the account. Open positions are valued at the latest available close."
)

if run:
    with st.spinner("Loading current Nifty LargeMidcap 250 constituents..."):
        try:
            symbols, universe_source = fetch_universe()
        except Exception as exc:
            st.error(str(exc))
            st.stop()
    st.write(f"Universe loaded: **{len(symbols)} stocks**")
    st.caption(f"Constituent source: {universe_source}")

    progress = st.progress(0)
    status = st.empty()
    data_map, download_errors = download_market_data(tuple(symbols), "2y")
    if not data_map:
        st.error("Yahoo Finance se usable daily data nahi mila. Baad mein retry karein.")
        st.stop()

    end_date = max(df.index.max() for df in data_map.values()).date()
    days = 365 if period_choice == "1 Year" else 730
    start_date = (pd.Timestamp(end_date) - pd.Timedelta(days=days)).date()
    progress.progress(0.2)
    status.write("Calculating portfolio entries, exits and cash accounting...")
    summary, completed, open_df, skipped, equity, sim_errors = run_portfolio_simulation(
        data_map, start_date, end_date, float(initial_capital), float(allocation),
        int(max_positions), float(min_turnover_cr)
    )
    errors = {**download_errors, **sim_errors}
    progress.progress(1.0)
    status.write("Portfolio research completed.")

    s = summary.iloc[0]
    st.success("Portfolio simulation completed.")
    metrics = st.columns(5)
    metrics[0].metric("Final balance", f"₹{s['Final Portfolio Balance']:,.0f}")
    metrics[1].metric("Total P&L", f"₹{s['Total Portfolio P&L']:,.0f}")
    metrics[2].metric("Booked P&L", f"₹{s['Booked P&L']:,.0f}")
    metrics[3].metric("Open running P&L", f"₹{s['Open Running P&L']:,.0f}")
    metrics[4].metric("Open positions", f"{int(s['Year-End Open Positions'])}")

    st.subheader("Year-end portfolio balance")
    st.dataframe(summary, use_container_width=True, hide_index=True)
    st.caption("Final balance = closing cash + market value of all open positions. Booked and open P&L are reported separately.")

    if not open_df.empty:
        st.subheader("Year-end open positions")
        st.dataframe(open_df.sort_values("Running P&L"), use_container_width=True, hide_index=True)
    else:
        st.info("Year-end par koi open position nahi thi.")

    if not completed.empty:
        st.subheader("Booked target exits")
        st.dataframe(completed.sort_values("Exit Date"), use_container_width=True, hide_index=True)
    if not skipped.empty:
        st.subheader("Skipped entry signals")
        st.dataframe(skipped, use_container_width=True, hide_index=True)
    if not equity.empty:
        st.subheader("Portfolio equity curve")
        chart = equity.copy()
        chart["Date"] = pd.to_datetime(chart["Date"])
        st.plotly_chart(px.line(chart, x="Date", y="Portfolio Equity", title="Daily total portfolio value"), use_container_width=True)

    if errors:
        with st.expander(f"Data warnings ({len(errors)})"):
            st.dataframe(pd.DataFrame([{"Stock": k, "Warning": v} for k, v in errors.items()]), use_container_width=True, hide_index=True)

    settings = (
        f"Window: {period_choice}\nStart: {start_date}\nEnd: {end_date}\nUniverse: Current Nifty LargeMidcap 250 constituents\n"
        f"Initial capital: ₹{initial_capital}\nAllocation cap per stock: ₹{allocation}\nMax simultaneous holdings: {max_positions}\n"
        f"Shares: whole shares only; floor(allocation / entry price)\nLiquidity: 20-day average traded value >= ₹{min_turnover_cr} crore/day\n"
        f"Pivot confirmation: {PIVOT} sessions each side\nRetracement: {FIB}\nTarget: prior confirmed swing high\nStop loss: None\n"
        "Exit proceeds become available next session. No brokerage, taxes, slippage or market impact."
    )
    st.download_button(
        "DOWNLOAD COMPLETE PORTFOLIO REPORT ZIP",
        data=make_zip(summary, completed, open_df, skipped, equity, errors, settings),
        file_name="KJ_AI_Trader_11_32_Portfolio_Report.zip",
        mime="application/zip", type="primary", use_container_width=True,
    )
else:
    st.warning("Sidebar mein settings confirm karke RUN button dabayein.")

st.divider()
st.caption(
    "Important: This is a historical simulation, not a live scanner or investment recommendation. "
    "The universe uses today's index constituents, creating survivorship bias. Yahoo Finance data may be incomplete. "
    "No stop-loss means losses can remain open and become large. Brokerage, taxes, slippage, corporate actions and market impact are not fully modelled. "
    "A daily candle cannot determine the exact order of intraday events. Results are not guaranteed to repeat."
)
