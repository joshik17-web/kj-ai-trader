import io
import time
import zipfile
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf
import requests

st.set_page_config(page_title="KJ AI Trader 11.31 | Fibonacci Research", page_icon="📐", layout="wide")
st.title("📐 KJ AI Trader 11.31 — Fibonacci Positional Research")
st.caption("Historical educational simulation only | Nifty LargeMidcap 250 | No live orders")

UNIVERSE_URLS = [
    "https://nsearchives.nseindia.com/content/indices/ind_niftylargemidcap250list.csv",
    "https://www.niftyindices.com/IndexConstituent/ind_niftylargemidcap250_list.csv",
]
LOOKBACK_DAYS = 430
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
            response = requests.get(url, headers=headers, timeout=20)
            response.raise_for_status()
            frame = pd.read_csv(io.StringIO(response.text))
            symbol_col = next((c for c in frame.columns if str(c).strip().lower() == "symbol"), None)
            if symbol_col is None:
                raise ValueError("CSV mein Symbol column nahi mila.")
            symbols = (
                frame[symbol_col].astype(str).str.strip()
                .replace({"": np.nan, "nan": np.nan})
                .dropna().drop_duplicates().tolist()
            )
            if len(symbols) < 200:
                raise ValueError(f"Constituent list incomplete: {len(symbols)} symbols.")
            return symbols, url
        except Exception as exc:
            errors.append(f"{url}: {str(exc)[:160]}")
    raise RuntimeError("NSE index constituent list download nahi hui. " + " | ".join(errors))


def normalize_download(raw, ticker):
    if raw is None or raw.empty:
        return pd.DataFrame()
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        # yfinance may return either (Price, Ticker) or (Ticker, Price).
        if ticker in df.columns.get_level_values(-1):
            df = df.xs(ticker, axis=1, level=-1, drop_level=True)
        elif ticker in df.columns.get_level_values(0):
            df = df[ticker]
        else:
            df.columns = df.columns.get_level_values(0)
    needed = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in df.columns for c in needed):
        return pd.DataFrame()
    df = df[needed].copy()
    for c in needed:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df = df[(df["Close"] > 0) & (df["Volume"] >= 0)]
    df.index = pd.to_datetime(df.index).tz_localize(None) if getattr(df.index, "tz", None) else pd.to_datetime(df.index)
    return df[~df.index.duplicated(keep="last")].sort_index()


@st.cache_data(ttl=3600, show_spinner=False)
def download_market_data(symbols, period="2y"):
    result = {}
    errors = {}
    tickers = [f"{s}.NS" for s in symbols]
    # Chunked downloads reduce the chance of Yahoo request failures.
    for start in range(0, len(tickers), 25):
        chunk = tickers[start:start + 25]
        try:
            raw = yf.download(
                tickers=chunk,
                period=period,
                interval="1d",
                auto_adjust=True,
                group_by="ticker",
                progress=False,
                threads=True,
                timeout=25,
            )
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


def pivot_flags(df, width=5):
    # A pivot at date t is not usable until width later sessions have closed.
    high = df["High"]
    low = df["Low"]
    n = len(df)
    ph = np.zeros(n, dtype=bool)
    pl = np.zeros(n, dtype=bool)
    for i in range(width, n - width):
        hwin = high.iloc[i-width:i+width+1]
        lwin = low.iloc[i-width:i+width+1]
        ph[i] = (high.iloc[i] == hwin.max()) and (int((hwin == high.iloc[i]).sum()) == 1)
        pl[i] = (low.iloc[i] == lwin.min()) and (int((lwin == low.iloc[i]).sum()) == 1)
    return ph, pl


def simulate_symbol(symbol, source, start_date, end_date, min_turnover_cr):
    df = source.copy()
    df["Turnover"] = df["Close"] * df["Volume"]
    df["AvgTurnover20"] = df["Turnover"].rolling(20, min_periods=20).mean()
    ph, pl = pivot_flags(df, PIVOT)

    last_pivot_low = None
    last_pivot_high = None
    position = None
    trades = []
    daily_rows = []
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)

    for i in range(len(df)):
        # A pivot from PIVOT bars ago is confirmed only today.
        confirmed_idx = i - PIVOT
        if confirmed_idx >= PIVOT and ph[confirmed_idx]:
            if last_pivot_low is not None and confirmed_idx > last_pivot_low["idx"]:
                last_pivot_high = {
                    "idx": confirmed_idx,
                    "date": df.index[confirmed_idx],
                    "price": float(df["High"].iloc[confirmed_idx]),
                }
        if confirmed_idx >= PIVOT and pl[confirmed_idx]:
            last_pivot_low = {
                "idx": confirmed_idx,
                "date": df.index[confirmed_idx],
                "price": float(df["Low"].iloc[confirmed_idx]),
            }
            if last_pivot_high is not None and last_pivot_high["idx"] <= confirmed_idx:
                last_pivot_high = None

        date = df.index[i]
        row = df.iloc[i]
        if date < start_ts or date > end_ts:
            continue

        # Existing position: target is checked only from the session after entry.
        if position is not None and i > position["entry_idx"]:
            if float(row["High"]) >= position["target"]:
                exit_price = position["target"]
                pnl = exit_price - position["entry_price"]
                trades.append({
                    "Stock": symbol,
                    "Entry Date": position["entry_date"].date().isoformat(),
                    "Entry Price": round(position["entry_price"], 2),
                    "Exit Date": date.date().isoformat(),
                    "Exit Price": round(exit_price, 2),
                    "Target (Prior Swing High)": round(position["target"], 2),
                    "Swing Low": round(position["swing_low"], 2),
                    "Swing High": round(position["swing_high"], 2),
                    "Fibonacci 78.6%": round(position["fib_level"], 2),
                    "Average Turnover ₹Cr": round(position["avg_turnover_cr"], 2),
                    "P&L per share": round(pnl, 2),
                    "P&L %": round((pnl / position["entry_price"]) * 100, 2),
                    "Status": "TARGET EXIT",
                })
                position = None

        # Entry can only be opened after a confirmed low -> high swing pair.
        if position is None and last_pivot_low and last_pivot_high:
            low_price = last_pivot_low["price"]
            high_price = last_pivot_high["price"]
            swing_range = high_price - low_price
            if swing_range > 0 and high_price > low_price:
                fib_level = high_price - (swing_range * FIB)
                avg_turnover = row["AvgTurnover20"]
                liquid = pd.notna(avg_turnover) and avg_turnover >= min_turnover_cr * 1e7
                # Only a downward touch is eligible. Entry is at the level,
                # except a gap below the level is filled at the worse opening price.
                touched = float(row["Low"]) <= fib_level and float(row["Close"]) < high_price
                if liquid and touched and date >= start_ts:
                    entry_price = min(float(row["Open"]), fib_level) if float(row["Open"]) < fib_level else fib_level
                    # Do not permit a same-session target exit; daily OHLC cannot reveal event order.
                    position = {
                        "entry_idx": i,
                        "entry_date": date,
                        "entry_price": entry_price,
                        "target": high_price,
                        "swing_low": low_price,
                        "swing_high": high_price,
                        "fib_level": fib_level,
                        "avg_turnover_cr": avg_turnover / 1e7,
                    }
                    trades.append({
                        "Stock": symbol,
                        "Entry Date": date.date().isoformat(),
                        "Entry Price": round(entry_price, 2),
                        "Exit Date": "",
                        "Exit Price": np.nan,
                        "Target (Prior Swing High)": round(high_price, 2),
                        "Swing Low": round(low_price, 2),
                        "Swing High": round(high_price, 2),
                        "Fibonacci 78.6%": round(fib_level, 2),
                        "Average Turnover ₹Cr": round(avg_turnover / 1e7, 2),
                        "P&L per share": np.nan,
                        "P&L %": np.nan,
                        "Status": "OPEN",
                    })

        if position is not None:
            running = float(row["Close"]) - position["entry_price"]
            daily_rows.append({
                "Date": date,
                "Stock": symbol,
                "Close": float(row["Close"]),
                "Entry Price": position["entry_price"],
                "Target": position["target"],
                "Running P&L per share": running,
                "Running P&L %": running / position["entry_price"] * 100,
            })

    open_position = None
    if position is not None:
        last_date = df.index[-1]
        last_close = float(df["Close"].iloc[-1])
        running = last_close - position["entry_price"]
        open_position = {
            "Stock": symbol,
            "Entry Date": position["entry_date"].date().isoformat(),
            "Entry Price": round(position["entry_price"], 2),
            "Last Date": last_date.date().isoformat(),
            "Last Close": round(last_close, 2),
            "Target": round(position["target"], 2),
            "Running P&L per share": round(running, 2),
            "Running P&L %": round(running / position["entry_price"] * 100, 2),
            "Average Turnover ₹Cr": round(position["avg_turnover_cr"], 2),
        }

    trade_df = pd.DataFrame(trades)
    if not trade_df.empty:
        trade_df = trade_df[(trade_df["Entry Date"] >= start_ts.date().isoformat()) &
                            (trade_df["Entry Date"] <= end_ts.date().isoformat())].copy()
    return trade_df, open_position


def make_zip(summary, entries, open_df, errors, settings):
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as z:
        for name, frame in [
            ("summary.csv", summary),
            ("all_entries_and_exits.csv", entries),
            ("open_positions.csv", open_df),
            ("data_warnings.csv", pd.DataFrame([{"Stock": k, "Warning": v} for k, v in errors.items()])),
        ]:
            z.writestr(name, frame.to_csv(index=False).encode("utf-8-sig"))
        z.writestr("settings.txt", settings)
        z.writestr("README.txt",
                   "KJ AI Trader 11.31 Fibonacci positional historical simulation. "
                   "No stop-loss is applied by design in this experiment. "
                   "Open P&L is marked to the last available close. "
                   "Current constituents create survivorship bias for historical universe tests. "
                   "Yahoo Finance data, adjusted prices, liquidity and execution may be incomplete. "
                   "Not a live signal or investment recommendation.")
    mem.seek(0)
    return mem.getvalue()


st.sidebar.header("Research Settings")
period_days = st.sidebar.selectbox("Research window", [("1 Year", 365), ("2 Years", 730)], index=0, format_func=lambda x: x[0])
min_turnover_cr = st.sidebar.number_input("Minimum 20-day average traded value (₹ crore/day)", min_value=1.0, max_value=100.0, value=5.0, step=1.0)
run = st.sidebar.button("RUN FIBONACCI 250-STOCK RESEARCH", type="primary", use_container_width=True)
st.sidebar.caption("78.6% retracement | Prior swing high target | No stop-loss in this isolated historical experiment")

st.info(
    "Model definition: 5-session confirmed pivot low followed by a confirmed pivot high; "
    "entry on a later 78.6% pullback touch; target is that prior swing high. "
    "Minimum liquidity uses 20-session average traded value (Close × Volume)."
)

if run:
    with st.spinner("Downloading current Nifty LargeMidcap 250 constituents..."):
        try:
            symbols, universe_source = fetch_universe()
        except Exception as exc:
            st.error(str(exc))
            st.stop()

    st.write(f"Universe loaded: **{len(symbols)} stocks**")
    st.caption(f"Constituent source: {universe_source}")

    progress = st.progress(0)
    status = st.empty()
    data_map, errors = download_market_data(tuple(symbols), "2y")
    if not data_map:
        st.error("Yahoo Finance se usable price data nahi mila. Thodi der baad retry karein.")
        st.stop()

    end_date = max(df.index.max() for df in data_map.values()).date()
    start_date = (pd.Timestamp(end_date) - pd.Timedelta(days=period_days[1])).date()
    all_entries = []
    open_positions = []
    processed = 0
    total = len(data_map)

    for stock, frame in data_map.items():
        try:
            entries, open_pos = simulate_symbol(stock, frame, start_date, end_date, min_turnover_cr)
            if not entries.empty:
                all_entries.append(entries)
            if open_pos:
                open_positions.append(open_pos)
        except Exception as exc:
            errors[stock] = f"Simulation error: {str(exc)[:160]}"
        processed += 1
        progress.progress(processed / max(total, 1))
        status.write(f"Analysing {stock} ({processed}/{total})")

    entries_df = pd.concat(all_entries, ignore_index=True) if all_entries else pd.DataFrame()
    open_df = pd.DataFrame(open_positions)
    if not entries_df.empty:
        completed = entries_df[entries_df["Status"] == "TARGET EXIT"].copy()
        open_entries = entries_df[entries_df["Status"] == "OPEN"].copy()
        entry_events = len(entries_df)
        unique_bought = entries_df["Stock"].nunique()
        exit_count = len(completed)
    else:
        completed = pd.DataFrame()
        open_entries = pd.DataFrame()
        entry_events = unique_bought = exit_count = 0

    # Per-share P&L is not a portfolio return. Equal ₹1 notional per stock is
    # used only for a comparable, explicitly labelled normalized illustration.
    if not open_df.empty:
        open_df["Illustrative ₹10,000 Position P&L"] = (
            open_df["Running P&L %"] / 100 * 10000
        ).round(2)
        open_running = float(open_df["Illustrative ₹10,000 Position P&L"].sum())
    else:
        open_running = 0.0

    if not completed.empty:
        completed["Illustrative ₹10,000 Position P&L"] = (
            completed["P&L %"] / 100 * 10000
        ).round(2)
        realized_illustrative = float(completed["Illustrative ₹10,000 Position P&L"].sum())
    else:
        realized_illustrative = 0.0

    summary = pd.DataFrame([{
        "Research Window": period_days[0],
        "Constituents in Universe": len(symbols),
        "Stocks with usable data": len(data_map),
        "Entry Events": entry_events,
        "Unique Stocks Bought": unique_bought,
        "Target Exits": exit_count,
        "Still Open Positions": len(open_df),
        "Realized P&L (₹10k normalized per trade)": round(realized_illustrative, 2),
        "Open Running P&L (₹10k normalized per position)": round(open_running, 2),
        "Combined Illustrative P&L": round(realized_illustrative + open_running, 2),
        "Liquidity Filter (₹Cr/day)": min_turnover_cr,
        "Fibonacci Level": "78.6%",
        "Stop Loss": "None",
    }])

    st.success("Fibonacci positional research completed.")
    cols = st.columns(5)
    cols[0].metric("Entry events", f"{entry_events:,}")
    cols[1].metric("Unique stocks bought", f"{unique_bought:,}")
    cols[2].metric("Target exits", f"{exit_count:,}")
    cols[3].metric("Open positions", f"{len(open_df):,}")
    cols[4].metric("Open running P&L*", f"₹{open_running:,.0f}")

    st.subheader("Research summary")
    st.dataframe(summary, use_container_width=True, hide_index=True)
    st.caption("*Open P&L shown as a normalized illustration: ₹10,000 notional per open position. It is not an account-level portfolio return.")

    if not open_df.empty:
        st.subheader("Currently open positions — marked to latest close")
        st.dataframe(open_df.sort_values("Running P&L %"), use_container_width=True, hide_index=True)
    else:
        st.info("Research window ke end par koi open position nahi mili.")

    if not entries_df.empty:
        st.subheader("All entry and exit events")
        st.dataframe(entries_df.sort_values(["Entry Date", "Stock"]), use_container_width=True, hide_index=True)
        st.subheader("Entry / exit status")
        status_counts = entries_df["Status"].value_counts().rename_axis("Status").reset_index(name="Count")
        st.plotly_chart(px.bar(status_counts, x="Status", y="Count", text="Count"), use_container_width=True)

    if errors:
        with st.expander(f"Data warnings ({len(errors)})"):
            st.dataframe(pd.DataFrame([{"Stock": k, "Warning": v} for k, v in errors.items()]),
                         use_container_width=True, hide_index=True)

    settings_text = (
        f"Window: {period_days[0]}\nEnd date: {end_date}\nStart date: {start_date}\n"
        f"Universe: Nifty LargeMidcap 250 current constituents\nPivot confirmation: {PIVOT} sessions each side\n"
        f"Retracement: {FIB}\nTarget: previous confirmed swing high\n"
        f"Minimum average traded value: ₹{min_turnover_cr} crore/day\nStop-loss: None\n"
        "Open P&L normalization: ₹10,000 notional per open position"
    )
    st.download_button(
        "DOWNLOAD COMPLETE FIBONACCI REPORT ZIP",
        data=make_zip(summary, entries_df, open_df, errors, settings_text),
        file_name="KJ_AI_Trader_11_31_Fibonacci_Research.zip",
        mime="application/zip",
        type="primary",
        use_container_width=True,
    )
    st.session_state["fib1131"] = {
        "summary": summary, "entries": entries_df, "open": open_df,
        "errors": errors, "settings": settings_text,
    }
else:
    st.warning("Research start karne ke liye sidebar mein RUN button dabayein.")

st.divider()
st.caption(
    "Important limitations: this uses today's index constituents, so historical survivorship bias remains. "
    "Yahoo Finance adjusted daily OHLCV is free but may be missing, delayed or inconsistent. "
    "A daily candle cannot reveal the exact intraday sequence of touches; target checks begin the day after entry. "
    "No stop-loss means losses can remain open and can become very large. "
    "This is an educational historical simulation, not a live scanner, investment recommendation or guarantee."
)
