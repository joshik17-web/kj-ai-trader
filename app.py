import io
import zipfile
from datetime import datetime
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf

# ============================================================
# KJ AI TRADER 11.30
# Historical research and virtual simulation only.
# ============================================================

st.set_page_config(page_title="KJ AI Trader 11.30", page_icon="📊", layout="wide")
st.title("📊 KJ AI Trader 11.30")
st.caption("Historical research & virtual simulation only | No broker orders")

VERSION = "11.30"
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


# --------------------------- Utilities ---------------------------

def safe_num(value, default=0.0):
    """Convert scalar-like input to a finite float without raising."""
    try:
        if value is None:
            return float(default)
        if isinstance(value, (pd.Series, pd.DataFrame, np.ndarray, list, tuple)):
            arr = np.asarray(value).reshape(-1)
            if len(arr) != 1:
                return float(default)
            value = arr[0]
        result = float(value)
        return result if np.isfinite(result) else float(default)
    except (TypeError, ValueError, OverflowError):
        return float(default)


def safe_int(value, default=0):
    try:
        return int(round(safe_num(value, default)))
    except Exception:
        return int(default)


def money(value):
    return f"₹{safe_num(value):,.2f}"


def profit_factor(trades):
    if trades is None or len(trades) == 0:
        return 0.0
    pnl = pd.to_numeric(trades.get("Net PnL", pd.Series(dtype=float)), errors="coerce").fillna(0)
    gains = float(pnl[pnl > 0].sum())
    losses = abs(float(pnl[pnl < 0].sum()))
    if losses == 0:
        return float("inf") if gains > 0 else 0.0
    return gains / losses


def max_losing_streak(trades):
    if trades is None or trades.empty:
        return 0
    t = trades.copy()
    if "Exit Date" in t.columns:
        t["Exit Date"] = pd.to_datetime(t["Exit Date"], errors="coerce")
        t = t.sort_values(["Exit Date", "Stock"], na_position="last")
    pnl = pd.to_numeric(t.get("Net PnL", pd.Series(dtype=float)), errors="coerce").fillna(0)
    current = best = 0
    for value in pnl:
        if value < 0:
            current += 1
            best = max(best, current)
        elif value > 0:
            current = 0
    return best


def max_drawdown_from_trade_pnl(trades, starting_capital):
    if trades is None or trades.empty:
        return 0.0
    t = trades.copy()
    t["Exit Date"] = pd.to_datetime(t["Exit Date"], errors="coerce")
    t = t.sort_values(["Exit Date", "Stock"], na_position="last")
    pnl = pd.to_numeric(t["Net PnL"], errors="coerce").fillna(0)
    equity = float(starting_capital) + pnl.cumsum()
    peak = equity.cummax().clip(lower=1e-9)
    dd = (equity / peak) - 1.0
    return float(dd.min() * 100.0) if len(dd) else 0.0


def summarize(trades, starting_capital):
    if trades is None or trades.empty:
        return {
            "Trades": 0, "Wins": 0, "Losses": 0, "Win Rate %": 0.0,
            "Net PnL": 0.0, "Return %": 0.0, "Profit Factor": 0.0,
            "Avg Win": 0.0, "Avg Loss": 0.0, "Max Losing Streak": 0,
            "Trade-sequence Max DD %": 0.0,
        }
    t = trades.copy()
    pnl = pd.to_numeric(t["Net PnL"], errors="coerce").fillna(0)
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    total = float(pnl.sum())
    pf = profit_factor(t)
    return {
        "Trades": int(len(t)),
        "Wins": int((pnl > 0).sum()),
        "Losses": int((pnl < 0).sum()),
        "Win Rate %": float((pnl > 0).mean() * 100),
        "Net PnL": total,
        "Return %": (total / starting_capital * 100) if starting_capital else 0.0,
        "Profit Factor": pf,
        "Avg Win": float(wins.mean()) if len(wins) else 0.0,
        "Avg Loss": float(losses.mean()) if len(losses) else 0.0,
        "Max Losing Streak": max_losing_streak(t),
        "Trade-sequence Max DD %": max_drawdown_from_trade_pnl(t, starting_capital),
    }


# --------------------------- Indicators ---------------------------

def add_indicators(raw):
    d = raw.copy()
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    d = d[(d["Close"] > 0) & (d["Volume"] >= 0)].copy()

    d["EMA20"] = d["Close"].ewm(span=20, adjust=False).mean()
    d["EMA50"] = d["Close"].ewm(span=50, adjust=False).mean()
    d["EMA200"] = d["Close"].ewm(span=200, adjust=False).mean()

    delta = d["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    d["RSI"] = 100 - (100 / (1 + rs))
    # A zero average loss means RSI is 100, not missing.
    d.loc[(avg_loss == 0) & avg_gain.notna(), "RSI"] = 100.0
    d.loc[(avg_gain == 0) & (avg_loss > 0), "RSI"] = 0.0

    prev_close = d["Close"].shift(1)
    tr = pd.concat([
        d["High"] - d["Low"],
        (d["High"] - prev_close).abs(),
        (d["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()

    vol_mean = d["Volume"].rolling(20, min_periods=10).mean()
    d["VolumeRatio"] = d["Volume"] / vol_mean.replace(0, np.nan)
    d["EMA50_Rising"] = d["EMA50"] > d["EMA50"].shift(5)

    typical = (d["High"] + d["Low"] + d["Close"]) / 3
    rolling_vol = d["Volume"].rolling(20, min_periods=10).sum()
    d["VWAP20"] = (typical * d["Volume"]).rolling(20, min_periods=10).sum() / rolling_vol.replace(0, np.nan)

    up_move = d["High"].diff()
    down_move = -d["Low"].diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=d.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=d.index)
    atr_for_di = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean().replace(0, np.nan)
    plus_di = 100 * plus_dm.ewm(alpha=1/14, adjust=False, min_periods=14).mean() / atr_for_di
    minus_di = 100 * minus_dm.ewm(alpha=1/14, adjust=False, min_periods=14).mean() / atr_for_di
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    d["ADX"] = dx.ewm(alpha=1/14, adjust=False, min_periods=14).mean()

    d = d.replace([np.inf, -np.inf], np.nan)
    required = ["EMA20", "EMA50", "EMA200", "RSI", "ATR", "VolumeRatio", "VWAP20", "ADX"]
    return d.dropna(subset=required).copy()


@st.cache_data(ttl=3600, show_spinner=False)
def load_stock(symbol, selected_period):
    period_map = {"1y": "2y", "2y": "3y", "5y": "6y", "10y": "max"}
    fetch_period = period_map.get(selected_period, "max")
    raw = yf.download(
        symbol, period=fetch_period, interval="1d",
        auto_adjust=True, progress=False, threads=False
    )
    if raw is None or raw.empty:
        raise ValueError("Yahoo Finance returned no data.")
    if isinstance(raw.columns, pd.MultiIndex):
        # yfinance may return (Price, Ticker) or (Ticker, Price).
        if "Close" in raw.columns.get_level_values(0):
            raw.columns = raw.columns.get_level_values(0)
        else:
            raw.columns = raw.columns.get_level_values(-1)
    raw.columns = [str(c).title() for c in raw.columns]
    needed = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in needed if c not in raw.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    raw = raw[needed].copy()
    raw.index = pd.to_datetime(raw.index)
    if getattr(raw.index, "tz", None) is not None:
        raw.index = raw.index.tz_localize(None)
    raw = raw[~raw.index.duplicated(keep="last")].sort_index()
    if len(raw) < 230:
        raise ValueError(f"Insufficient history: only {len(raw)} daily rows.")
    d = add_indicators(raw)
    years = {"1y": 1, "2y": 2, "5y": 5, "10y": 10}.get(selected_period, 1)
    cutoff = d.index.max() - pd.DateOffset(years=years)
    d = d[d.index >= cutoff].copy()
    if len(d) < 30:
        raise ValueError("Not enough indicator-ready rows in selected period.")
    return d


# --------------------------- Signal logic ---------------------------

def signal_series(d, strategy, factor_mode):
    close = d["Close"]
    below20 = close < d["EMA20"]
    two_below20 = below20 & below20.shift(1).fillna(False)

    trend_buy = (
        (close > d["EMA200"]) &
        (close > d["EMA50"]) &
        (d["EMA20"] > d["EMA50"]) &
        (d["EMA50"] > d["EMA200"]) &
        d["EMA50_Rising"] &
        d["RSI"].between(52, 67) &
        (d["VolumeRatio"] >= 0.9)
    )

    if strategy == "OLD":
        buy = (
            (close > d["EMA200"]) &
            (d["EMA20"] > d["EMA50"]) &
            (d["EMA50"] > d["EMA200"]) &
            d["RSI"].between(50, 68) &
            (d["VolumeRatio"] >= 0.8)
        )
        sell = below20 | (d["RSI"] < 45)
    elif strategy == "NEW":
        buy = trend_buy
        sell = two_below20 | (d["RSI"] < 42)
    else:  # HYBRID
        buy = trend_buy
        sell = (close < d["EMA50"]) | two_below20 | (d["RSI"] < 40)

    if "VWAP" in factor_mode:
        buy = buy & (close > d["VWAP20"])
    if "ADX" in factor_mode:
        buy = buy & (d["ADX"] >= 18)

    return buy.fillna(False), sell.fillna(False)


# --------------------------- Backtest engine ---------------------------

def backtest_stock(stock, d, strategy, factor_mode, capital,
                   risk_pct, allocation_pct, cost_bps):
    capital = max(0.0, safe_num(capital))
    risk_pct = max(0.0, safe_num(risk_pct))
    allocation_pct = max(0.0, safe_num(allocation_pct))
    fee_rate = max(0.0, safe_num(cost_bps)) / 10000.0

    buy_sig, sell_sig = signal_series(d, strategy, factor_mode)
    cash = capital
    position = None
    trades = []

    for i in range(1, len(d)):
        prev = d.iloc[i - 1]
        bar = d.iloc[i]
        date = d.index[i]
        exit_price = None
        exit_reason = None

        if position is not None:
            qty = safe_num(position.get("qty"))
            entry_price = safe_num(position.get("entry_price"))
            stop_price = safe_num(position.get("stop"))
            target_price = safe_num(position.get("target"))
            prev_sell = bool(sell_sig.iloc[i - 1])

            # Stop/target gap checks take precedence over signal exits.
            if safe_num(bar["Open"]) <= stop_price:
                exit_price, exit_reason = safe_num(bar["Open"]), "STOP GAP"
            elif strategy != "HYBRID" and safe_num(bar["Open"]) >= target_price:
                exit_price, exit_reason = safe_num(bar["Open"]), "TARGET GAP"
            elif safe_num(bar["Low"]) <= stop_price:
                exit_price, exit_reason = stop_price, "STOP"
            elif strategy != "HYBRID" and safe_num(bar["High"]) >= target_price:
                exit_price, exit_reason = target_price, "TARGET"
            elif prev_sell:
                exit_price, exit_reason = safe_num(bar["Open"]), "SIGNAL EXIT"
            elif strategy == "HYBRID":
                prev_close = safe_num(prev["Close"])
                prev_atr = safe_num(prev["ATR"])
                candidate = prev_close - (3.0 * prev_atr)
                position["stop"] = max(stop_price, candidate)

            if exit_price is not None and qty > 0:
                exit_price = max(0.0, safe_num(exit_price))
                gross_pnl = (exit_price - entry_price) * qty
                entry_fee = safe_num(position.get("entry_fee"))
                exit_fee = qty * exit_price * fee_rate
                net_pnl = gross_pnl - entry_fee - exit_fee
                cash += qty * exit_price - exit_fee
                trades.append({
                    "Stock": stock,
                    "Strategy": strategy,
                    "Factor": factor_mode,
                    "Entry Date": position["entry_date"],
                    "Exit Date": date,
                    "Entry Price": entry_price,
                    "Exit Price": exit_price,
                    "Quantity": qty,
                    "Gross PnL": gross_pnl,
                    "Entry Fee": entry_fee,
                    "Exit Fee": exit_fee,
                    "Net PnL": net_pnl,
                    "Exit Reason": exit_reason,
                    "Status": "Closed",
                })
                position = None

        if position is None and bool(buy_sig.iloc[i - 1]):
            entry_price = safe_num(bar["Open"])
            atr = safe_num(prev["ATR"])
            if entry_price > 0 and atr > 0 and cash > 0:
                stop_distance = (3.0 if strategy == "HYBRID" else 2.0) * atr
                stop_price = max(0.01, entry_price - stop_distance)
                risk_amount = capital * (risk_pct / 100.0)
                max_risk_qty = int(risk_amount / stop_distance) if stop_distance > 0 else 0
                allocation_cash = capital * (allocation_pct / 100.0)
                max_alloc_qty = int(allocation_cash / entry_price) if entry_price > 0 else 0
                affordable_qty = int(cash / (entry_price * (1 + fee_rate))) if entry_price > 0 else 0
                qty = max(0, min(max_risk_qty, max_alloc_qty, affordable_qty))
                if qty > 0:
                    entry_notional = qty * entry_price
                    entry_fee = entry_notional * fee_rate
                    cash -= entry_notional + entry_fee
                    position = {
                        "entry_date": date,
                        "entry_price": entry_price,
                        "qty": qty,
                        "entry_fee": entry_fee,
                        "stop": stop_price,
                        "target": entry_price + (2.0 * stop_distance),
                    }

    # Mark remaining open position to market; do not disguise it as a closed trade.
    open_position = None
    if position is not None and len(d):
        last_date = d.index[-1]
        last_close = safe_num(d.iloc[-1]["Close"])
        qty = safe_num(position["qty"])
        entry_price = safe_num(position["entry_price"])
        entry_fee = safe_num(position["entry_fee"])
        estimated_exit_fee = qty * last_close * fee_rate
        unrealized_gross = (last_close - entry_price) * qty
        unrealized_net = unrealized_gross - entry_fee - estimated_exit_fee
        open_position = {
            "Stock": stock,
            "Strategy": strategy,
            "Factor": factor_mode,
            "Entry Date": position["entry_date"],
            "Mark Date": last_date,
            "Entry Price": entry_price,
            "Mark Price": last_close,
            "Quantity": qty,
            "Unrealized Gross PnL": unrealized_gross,
            "Estimated Entry Fee": entry_fee,
            "Estimated Exit Fee": estimated_exit_fee,
            "Unrealized Net PnL": unrealized_net,
            "Status": "OPEN - MARK TO MARKET",
        }

    return pd.DataFrame(trades), open_position


# --------------------------- Report builders ---------------------------

def build_zip(tables):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, frame in tables.items():
            if isinstance(frame, pd.DataFrame):
                zf.writestr(f"{name}.csv", frame.to_csv(index=False).encode("utf-8-sig"))
    buffer.seek(0)
    return buffer.getvalue()


# --------------------------- Sidebar ---------------------------

with st.sidebar:
    st.header("Research Settings")
    period_label = st.selectbox("Historical period", list(PERIODS.keys()), index=0)
    period = PERIODS[period_label]
    starting_capital = st.number_input("Virtual starting capital (₹)", min_value=10000, max_value=10000000, value=100000, step=10000)
    risk_pct = st.select_slider("Risk budget per trade (%)", options=[0.5, 1.0, 1.5, 2.0], value=1.0)
    allocation_pct = st.slider("Maximum allocation per stock (%)", min_value=5, max_value=50, value=20, step=5)
    cost_bps = st.select_slider("Estimated cost (bps per side)", options=[0, 5, 10, 20, 30], value=10)
    selected_strategy = st.selectbox("Strategy for factor comparison", STRATEGIES, index=1)
    run = st.button("RUN FULL RESEARCH", type="primary", use_container_width=True)
    st.caption("Daily candles. Signals use the previous completed session; simulated entries/exits use the next session open, except stop/target triggers.")


if run:
    all_data = {}
    errors = {}
    progress = st.progress(0)
    status = st.empty()
    for n, (stock, symbol) in enumerate(STOCKS.items(), start=1):
        status.write(f"Loading {stock}...")
        try:
            all_data[stock] = load_stock(symbol, period)
        except Exception as exc:
            errors[stock] = f"{type(exc).__name__}: {str(exc)[:250]}"
        progress.progress(n / len(STOCKS))
    status.empty()
    progress.empty()

    if not all_data:
        st.error("No stock data could be loaded. Check network access or Yahoo Finance availability.")
        for stock, error in errors.items():
            st.write(f"**{stock}:** {error}")
    else:
        per_stock_capital = float(starting_capital) / len(STOCKS)
        summary_rows = []
        trade_frames = []
        open_rows = []
        factor_rows = []

        for strategy in STRATEGIES:
            for factor in FACTOR_MODES:
                group_trades = []
                group_open = []
                for stock, frame in all_data.items():
                    trades, open_pos = backtest_stock(
                        stock, frame, strategy, factor, per_stock_capital,
                        risk_pct, allocation_pct, cost_bps
                    )
                    if not trades.empty:
                        group_trades.append(trades)
                    if open_pos:
                        group_open.append(open_pos)
                combined = pd.concat(group_trades, ignore_index=True) if group_trades else pd.DataFrame()
                open_df = pd.DataFrame(group_open)
                stats = summarize(combined, starting_capital)
                summary_rows.append({"Strategy": strategy, "Factor": factor, **stats})
                if strategy == selected_strategy:
                    factor_rows.append({"Factor": factor, **stats})
                if strategy == selected_strategy and factor == "BASELINE":
                    pass
                trade_frames.append(combined.assign(Strategy=strategy, Factor=factor) if not combined.empty else combined)
                if not open_df.empty:
                    open_df["Strategy"] = strategy
                    open_df["Factor"] = factor
                    open_rows.append(open_df)

        summary_df = pd.DataFrame(summary_rows)
        factor_df = pd.DataFrame(factor_rows)
        all_trades = pd.concat([x for x in trade_frames if not x.empty], ignore_index=True) if any(not x.empty for x in trade_frames) else pd.DataFrame()
        open_positions_df = pd.concat(open_rows, ignore_index=True) if open_rows else pd.DataFrame()

        st.session_state["kj1130"] = {
            "period": period_label,
            "capital": starting_capital,
            "risk": risk_pct,
            "allocation": allocation_pct,
            "cost": cost_bps,
            "selected_strategy": selected_strategy,
            "summary": summary_df,
            "factor": factor_df,
            "trades": all_trades,
            "open": open_positions_df,
            "errors": errors,
        }

# --------------------------- Display ---------------------------

result = st.session_state.get("kj1130")
if result:
    st.subheader("Research Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Virtual Capital", money(result["capital"]))
    c2.metric("Stocks Loaded", f"{len(STOCKS) - len(result['errors'])}/7")
    c3.metric("Period", result["period"])
    c4.metric("Strategy", result["selected_strategy"])

    if result["errors"]:
        with st.expander("Data loading warnings", expanded=True):
            for stock, error in result["errors"].items():
                st.warning(f"{stock}: {error}")

    st.subheader("Strategy & Factor Comparison")
    summary = result["summary"].copy()
    if not summary.empty:
        display = summary.copy()
        for col in ["Net PnL", "Avg Win", "Avg Loss"]:
            display[col] = display[col].map(money)
        for col in ["Win Rate %", "Return %", "Trade-sequence Max DD %"]:
            display[col] = display[col].map(lambda x: f"{safe_num(x):.2f}%")
        display["Profit Factor"] = display["Profit Factor"].map(lambda x: "∞" if np.isinf(x) else f"{safe_num(x):.2f}")
        st.dataframe(display, use_container_width=True, hide_index=True)

    st.subheader(f"Factor Impact — {result['selected_strategy']}")
    factor = result["factor"].copy()
    if not factor.empty:
        chart_data = factor[["Factor", "Net PnL"]].copy()
        st.plotly_chart(px.bar(chart_data, x="Factor", y="Net PnL", title="Net P&L by factor mode"), use_container_width=True)
        st.dataframe(factor, use_container_width=True, hide_index=True)
        base = factor[factor["Factor"] == "BASELINE"]
        if not base.empty:
            baseline_pnl = safe_num(base.iloc[0]["Net PnL"])
            factor["vs Baseline PnL"] = factor["Net PnL"].map(lambda x: safe_num(x) - baseline_pnl)
            st.caption("Positive difference means higher historical P&L than BASELINE; it does not establish future performance.")

    st.subheader("Open Positions — Mark to Market")
    if result["open"].empty:
        st.info("No open simulated positions at the end of the selected historical period.")
    else:
        st.dataframe(result["open"], use_container_width=True, hide_index=True)

    st.subheader("Trade History")
    if result["trades"].empty:
        st.info("No completed simulated trades in this configuration.")
    else:
        trades = result["trades"].copy()
        if "Entry Date" in trades:
            trades["Entry Date"] = pd.to_datetime(trades["Entry Date"]).dt.strftime("%Y-%m-%d")
        if "Exit Date" in trades:
            trades["Exit Date"] = pd.to_datetime(trades["Exit Date"]).dt.strftime("%Y-%m-%d")
        st.dataframe(trades, use_container_width=True, hide_index=True)

    st.subheader("Download Reports")
    tables = {
        "strategy_factor_summary": result["summary"],
        "factor_impact": result["factor"],
        "completed_trade_history": result["trades"],
        "open_positions_mark_to_market": result["open"],
    }
    zip_bytes = build_zip(tables)
    st.download_button(
        "Download complete research ZIP",
        data=zip_bytes,
        file_name="KJ_AI_Trader_11_30_Reports.zip",
        mime="application/zip",
        use_container_width=True,
    )
    for name, frame in tables.items():
        st.download_button(
            f"Download {name}.csv",
            data=frame.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"KJ_AI_Trader_11_30_{name}.csv",
            mime="text/csv",
            key=f"download_{name}",
        )
else:
    st.info("Set your research parameters in the sidebar and tap RUN FULL RESEARCH.")

st.divider()
st.caption(
    "Important: This is a historical research and virtual simulation tool, not a prediction or guarantee. "
    "Results depend on Yahoo Finance data, simplified execution assumptions and estimated costs. "
    "VWAP20 is a 20-session rolling volume-weighted typical-price proxy, not intraday VWAP. "
    "Trade-sequence drawdown is calculated from realised trade P&L in chronological order; it is not a daily mark-to-market portfolio drawdown."
)
