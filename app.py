import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go

st.set_page_config(page_title="KJ AI Trader 11.27", page_icon="📈", layout="wide")
st.title("📈 KJ AI Trader 11.27 – Advanced Market Intelligence")
st.caption("Seven-stock historical research scanner | Multi-factor diagnostics | Paper research only")

STOCKS = {
    "RELIANCE": "RELIANCE.NS",
    "LT": "LT.NS",
    "HDFCBANK": "HDFCBANK.NS",
    "SBIN": "SBIN.NS",
    "TCS": "TCS.NS",
    "BHARTIARTL": "BHARTIARTL.NS",
    "SUNPHARMA": "SUNPHARMA.NS",
}
BENCHMARK = "^NSEI"
PERIODS = ["1y", "2y", "5y", "10y"]


@st.cache_data(ttl=1800, show_spinner=False)
def download_ohlcv(symbol, period):
    try:
        d = yf.download(symbol, period=period, interval="1d",
                        auto_adjust=True, progress=False, threads=False)
        if d is None or d.empty:
            return pd.DataFrame()
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        cols = ["Open", "High", "Low", "Close", "Volume"]
        if not all(c in d.columns for c in cols):
            return pd.DataFrame()
        d = d[cols].copy()
        for c in cols:
            d[c] = pd.to_numeric(d[c], errors="coerce")
        d = d.dropna(subset=["Open", "High", "Low", "Close"])
        d = d[~d.index.duplicated(keep="last")].sort_index()
        return d
    except Exception:
        return pd.DataFrame()


def calculate_indicators(raw, benchmark=None):
    d = raw.copy()
    close, high, low, volume = d["Close"], d["High"], d["Low"], d["Volume"]

    # Trend and momentum
    for n in (20, 50, 200):
        d[f"EMA{n}"] = close.ewm(span=n, adjust=False).mean()
    delta = close.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    avg_up = up.ewm(alpha=1/14, adjust=False).mean()
    avg_down = down.ewm(alpha=1/14, adjust=False).mean()
    rs = avg_up / avg_down.replace(0, np.nan)
    d["RSI"] = 100 - 100 / (1 + rs)
    d.loc[(avg_down == 0) & (avg_up > 0), "RSI"] = 100
    d.loc[(avg_down == 0) & (avg_up == 0), "RSI"] = 50

    # ATR and volatility regime
    prev_close = close.shift(1)
    tr = pd.concat([(high-low), (high-prev_close).abs(),
                    (low-prev_close).abs()], axis=1).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1/14, adjust=False).mean()
    d["ATR_Pct"] = 100 * d["ATR"] / close.replace(0, np.nan)
    d["ATR_Pct_Median20"] = d["ATR_Pct"].rolling(20).median()
    d["Volatility_Expansion"] = d["ATR_Pct"] > d["ATR_Pct_Median20"] * 1.15

    # Relative volume
    d["VolumeAvg20"] = volume.rolling(20).mean()
    d["RVOL"] = volume / d["VolumeAvg20"].replace(0, np.nan)
    d["Volume_Surge"] = d["RVOL"] >= 1.5

    # Bollinger squeeze / expansion
    mid = close.rolling(20).mean()
    std = close.rolling(20).std()
    d["BB_Upper"] = mid + 2 * std
    d["BB_Lower"] = mid - 2 * std
    d["BB_Width"] = 100 * (d["BB_Upper"] - d["BB_Lower"]) / mid.replace(0, np.nan)
    d["BB_Squeeze"] = d["BB_Width"] <= d["BB_Width"].rolling(100).quantile(0.20)
    d["BB_Expansion"] = d["BB_Width"] > d["BB_Width"].shift(1)

    # ADX (Wilder-style smoothed directional movement)
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0),
                        index=d.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0),
                         index=d.index)
    atr14 = tr.ewm(alpha=1/14, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1/14, adjust=False).mean() / atr14.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(alpha=1/14, adjust=False).mean() / atr14.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    d["ADX"] = dx.ewm(alpha=1/14, adjust=False).mean()
    d["Plus_DI"] = plus_di
    d["Minus_DI"] = minus_di

    # Choppiness Index
    sum_tr = tr.rolling(14).sum()
    hh = high.rolling(14).max()
    ll = low.rolling(14).min()
    span = (hh - ll).replace(0, np.nan)
    d["Choppiness"] = 100 * np.log10(sum_tr / span) / np.log10(14)

    # Rolling VWAP proxy (20-session volume-weighted typical price)
    typical = (high + low + close) / 3
    pv = typical * volume
    d["VWAP20"] = pv.rolling(20).sum() / volume.rolling(20).sum().replace(0, np.nan)
    d["Above_VWAP20"] = close > d["VWAP20"]

    # Volume-by-price proxy: rolling 20-session volume-weighted average close.
    # It is a proxy, not a true exchange volume-profile POC.
    d["VolumePrice_Mean20"] = (close * volume).rolling(20).sum() / volume.rolling(20).sum().replace(0, np.nan)
    d["Above_VolumePrice_Mean"] = close > d["VolumePrice_Mean20"]

    # Breakout and opening-range proxy on daily OHLCV:
    # prior 20-session high/low breakout, not an intraday opening range.
    d["Prior20_High"] = high.shift(1).rolling(20).max()
    d["Prior20_Low"] = low.shift(1).rolling(20).min()
    d["Breakout_20D"] = close > d["Prior20_High"]
    d["Breakdown_20D"] = close < d["Prior20_Low"]

    # Relative strength vs NIFTY, aligned by date
    if benchmark is not None and not benchmark.empty:
        b = benchmark["Close"].reindex(d.index).ffill()
        stock_ret = close / close.shift(20) - 1
        nifty_ret = b / b.shift(20) - 1
        d["RS_vs_NIFTY_20D"] = 100 * (stock_ret - nifty_ret)
    else:
        d["RS_vs_NIFTY_20D"] = np.nan

    d["EMA50_Rising"] = d["EMA50"] > d["EMA50"].shift(5)
    d["Trend_Bullish"] = (close > d["EMA200"]) & (d["EMA50"] > d["EMA200"])
    d["Momentum_Bullish"] = (d["RSI"] >= 50) & (d["RSI"] <= 72)
    d["Directional_Bullish"] = d["Plus_DI"] > d["Minus_DI"]
    return d.replace([np.inf, -np.inf], np.nan)


def safe_bool(value):
    return bool(value) if pd.notna(value) else False


def score_latest(row):
    # Diagnostic score, not a probability or a promised win rate.
    factors = {
        "Trend structure": safe_bool(row.get("Trend_Bullish")),
        "EMA50 rising": safe_bool(row.get("EMA50_Rising")),
        "Momentum zone": safe_bool(row.get("Momentum_Bullish")),
        "Relative strength": pd.notna(row.get("RS_vs_NIFTY_20D")) and row["RS_vs_NIFTY_20D"] > 0,
        "Relative volume": pd.notna(row.get("RVOL")) and row["RVOL"] >= 1.2,
        "VWAP alignment": safe_bool(row.get("Above_VWAP20")),
        "Directional strength": pd.notna(row.get("ADX")) and row["ADX"] >= 20 and safe_bool(row.get("Directional_Bullish")),
        "Volatility expansion": safe_bool(row.get("Volatility_Expansion")),
        "20D breakout": safe_bool(row.get("Breakout_20D")),
    }
    weights = {
        "Trend structure": 15, "EMA50 rising": 8, "Momentum zone": 10,
        "Relative strength": 15, "Relative volume": 12, "VWAP alignment": 10,
        "Directional strength": 10, "Volatility expansion": 8, "20D breakout": 12
    }
    score = sum(weights[k] for k, v in factors.items() if v)
    return score, factors


def fmt(x, digits=2):
    return "N/A" if pd.isna(x) else f"{x:.{digits}f}"


# Sidebar
st.sidebar.header("Research Settings")
period = st.sidebar.selectbox("Historical period", PERIODS, index=3)
selected_stock = st.sidebar.selectbox("Select stock", list(STOCKS.keys()))
if st.sidebar.button("REFRESH MARKET DATA"):
    st.cache_data.clear()

with st.spinner("Loading seven stocks and NIFTY benchmark..."):
    benchmark_raw = download_ohlcv(BENCHMARK, period)
    universe, errors = {}, {}
    for stock, symbol in STOCKS.items():
        frame = download_ohlcv(symbol, period)
        if frame.empty:
            errors[stock] = "Yahoo Finance data unavailable"
        else:
            universe[stock] = calculate_indicators(frame, benchmark_raw)

if not universe:
    st.error("No market data loaded. Retry later.")
    st.stop()

st.success(f"Loaded {len(universe)} of {len(STOCKS)} stocks.")

# 1. Multi-factor scanner
st.header("1. Advanced Multi-Factor Scanner")
st.caption("Scores summarize historical indicator alignment. They are not trade instructions, forecasts, or win probabilities.")
scanner_rows = []
factor_rows = []
for stock, data in universe.items():
    if len(data) < 220:
        scanner_rows.append({"Stock": stock, "Research Score": np.nan,
                             "Research State": "Insufficient history"})
        continue
    last = data.iloc[-1]
    score, factors = score_latest(last)
    if score >= 75:
        state = "Many factors aligned"
    elif score >= 55:
        state = "Moderate alignment"
    elif score >= 35:
        state = "Mixed"
    else:
        state = "Limited alignment"
    scanner_rows.append({
        "Stock": stock, "Date": data.index[-1].date(),
        "Close ₹": round(float(last["Close"]), 2),
        "Research Score / 100": score, "Research State": state,
        "RSI": fmt(last["RSI"]), "RVOL": fmt(last["RVOL"]),
        "ADX": fmt(last["ADX"]), "ATR %": fmt(last["ATR_Pct"]),
        "BB Width": fmt(last["BB_Width"]),
        "RS vs NIFTY (20D) %": fmt(last["RS_vs_NIFTY_20D"]),
        "20D Breakout": "Yes" if factors["20D breakout"] else "No"
    })
    factor_rows.extend([{"Stock": stock, "Factor": k, "Aligned": "Yes" if v else "No"}
                        for k, v in factors.items()])

scanner_df = pd.DataFrame(scanner_rows).sort_values(
    "Research Score / 100" if "Research Score / 100" in scanner_rows[0] else "Stock",
    ascending=False, na_position="last"
)
st.dataframe(scanner_df, use_container_width=True, hide_index=True)
st.download_button("Download Multi-Factor Scanner CSV",
                   scanner_df.to_csv(index=False).encode("utf-8-sig"),
                   "KJ_11_27_multifactor_scanner.csv", "text/csv")

# 2. Factor matrix
st.header("2. Factor Alignment Matrix")
factor_df = pd.DataFrame(factor_rows)
if not factor_df.empty:
    pivot = factor_df.pivot(index="Stock", columns="Factor", values="Aligned")
    st.dataframe(pivot, use_container_width=True)

# 3. Selected stock diagnostics
st.header("3. Individual Stock Intelligence")
data = universe.get(selected_stock)
if data is None:
    st.warning("Selected stock data unavailable.")
    st.stop()
last = data.iloc[-1]
score, factors = score_latest(last)

a, b, c, dcol = st.columns(4)
a.metric("Research Score", f"{score}/100")
b.metric("RSI", fmt(last["RSI"]))
c.metric("Relative Volume", fmt(last["RVOL"], 2))
dcol.metric("ADX", fmt(last["ADX"]))

price_fig = go.Figure()
price_fig.add_trace(go.Candlestick(x=data.index, open=data["Open"], high=data["High"],
                                   low=data["Low"], close=data["Close"], name="Price"))
for col in ["EMA20", "EMA50", "EMA200", "VWAP20"]:
    price_fig.add_trace(go.Scatter(x=data.index, y=data[col], name=col, mode="lines"))
price_fig.update_layout(height=560, xaxis_rangeslider_visible=False, yaxis_title="₹")
st.plotly_chart(price_fig, use_container_width=True)

vol_fig = go.Figure()
vol_fig.add_trace(go.Bar(x=data.index, y=data["Volume"], name="Volume"))
vol_fig.add_trace(go.Scatter(x=data.index, y=data["VolumeAvg20"], name="20D average volume"))
vol_fig.update_layout(height=300)
st.plotly_chart(vol_fig, use_container_width=True)

# 4. Volatility / squeeze / trend regime
st.header("4. Volatility and Market Regime")
regime = []
for stock, frame in universe.items():
    r = frame.iloc[-1]
    if safe_bool(r.get("BB_Squeeze")):
        vol_state = "Squeeze"
    elif safe_bool(r.get("Volatility_Expansion")):
        vol_state = "Expansion"
    else:
        vol_state = "Normal"
    if pd.notna(r.get("ADX")) and r["ADX"] >= 25 and pd.notna(r.get("Choppiness")) and r["Choppiness"] < 55:
        market_state = "Directional trend"
    elif pd.notna(r.get("Choppiness")) and r["Choppiness"] >= 61.8:
        market_state = "Choppy / range-like"
    else:
        market_state = "Transition / unclear"
    regime.append({
        "Stock": stock, "Volatility State": vol_state,
        "Market Regime": market_state,
        "ATR %": fmt(r.get("ATR_Pct")),
        "BB Width": fmt(r.get("BB_Width")),
        "ADX": fmt(r.get("ADX")),
        "Choppiness": fmt(r.get("Choppiness"))
    })
st.dataframe(pd.DataFrame(regime), use_container_width=True, hide_index=True)

# 5. Detailed factor values
st.header("5. Selected Stock Factor Audit")
audit_cols = [
    "Open", "High", "Low", "Close", "Volume", "EMA20", "EMA50", "EMA200",
    "RSI", "ATR", "ATR_Pct", "RVOL", "BB_Width", "BB_Squeeze",
    "BB_Expansion", "ADX", "Plus_DI", "Minus_DI", "Choppiness",
    "VWAP20", "VolumePrice_Mean20", "RS_vs_NIFTY_20D",
    "Prior20_High", "Prior20_Low", "Breakout_20D", "Breakdown_20D"
]
audit = data[[c for c in audit_cols if c in data.columns]].copy()
audit.index.name = "Date"
st.dataframe(audit.tail(120), use_container_width=True)
st.download_button("Download Selected Stock Factor Audit",
                   audit.to_csv().encode("utf-8-sig"),
                   f"KJ_11_27_{selected_stock}_factor_audit.csv", "text/csv")

# 6. Data quality and limitations
st.header("6. Data Quality and Method Notes")
quality = []
for stock, frame in universe.items():
    quality.append({
        "Stock": stock, "Rows": len(frame),
        "First Date": frame.index.min().date(),
        "Last Date": frame.index.max().date(),
        "Missing Volume": int(frame["Volume"].isna().sum()),
        "Missing ATR": int(frame["ATR"].isna().sum())
    })
st.dataframe(pd.DataFrame(quality), use_container_width=True, hide_index=True)

with st.expander("Important calculation limitations"):
    st.write("Volume Profile is represented by a rolling 20-session volume-weighted close proxy. It is not a true exchange volume-at-price profile or POC.")
    st.write("VWAP20 is a rolling 20-session volume-weighted typical-price proxy, not intraday session VWAP.")
    st.write("The 20-day breakout uses daily closes against the prior 20-session high/low. It is not an opening-range breakout.")
    st.write("Options PCR and Max Pain are intentionally not fabricated. Yahoo Finance does not provide a dependable historical Indian options-chain dataset through this application.")
    st.write("Daily candles cannot reliably reveal intraday volume delta, bid/ask aggression, or liquidity sweeps.")
    st.write("The research score is a weighted checklist, not a probability of profit. Historical alignment does not establish future performance.")

for stock, error in errors.items():
    st.warning(f"{stock}: {error}")

st.caption("KJ AI Trader 11.27 | Historical research and paper-analysis only | No broker connection or live order placement.")
