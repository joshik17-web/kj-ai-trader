import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go

st.set_page_config(page_title="KJ AI Trader 11.12", page_icon="📈", layout="wide")
st.title("📈 KJ AI Trader 11.12")
st.caption("Historical portfolio research only | Virtual capital | No broker connection or live orders")

STOCKS = {
    "RELIANCE": "RELIANCE.NS",
    "SBI": "SBIN.NS",
    "BHARTI AIRTEL": "BHARTIARTL.NS",
    "SUN PHARMA": "SUNPHARMA.NS",
}
PERIODS = {"1 Year": "1y", "2 Years": "2y", "5 Years": "5y", "10 Years": "10y"}
STRATEGIES = ["OLD", "NEW", "HYBRID"]
COSTS = [10, 20, 30]


def copy_table(title, frame):
    st.subheader(title)
    if frame is None or frame.empty:
        st.info("No data available for this section.")
        st.code("No data", language=None)
        return
    st.dataframe(frame, use_container_width=True, hide_index=True)
    st.code(frame.to_string(index=False), language=None)


def indicators(raw):
    d = raw.copy()
    for n in (20, 50, 200):
        d[f"EMA{n}"] = d.Close.ewm(span=n, adjust=False).mean()
    delta = d.Close.diff()
    up, down = delta.clip(lower=0), -delta.clip(upper=0)
    rs = up.ewm(alpha=1 / 14, adjust=False).mean() / down.ewm(
        alpha=1 / 14, adjust=False
    ).mean().replace(0, np.nan)
    d["RSI"] = 100 - 100 / (1 + rs)
    tr = pd.concat(
        [
            d.High - d.Low,
            (d.High - d.Close.shift()).abs(),
            (d.Low - d.Close.shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    d["VolumeRatio"] = d.Volume / d.Volume.rolling(20).mean().replace(0, np.nan)
    d["EMA50_Rising"] = d.EMA50 > d.EMA50.shift(5)
    return d.replace([np.inf, -np.inf], np.nan).dropna()


@st.cache_data(ttl=3600)
def load_data(symbol, period):
    d = yf.download(
        symbol, period=period, interval="1d", auto_adjust=True, progress=False
    )
    if d is None or d.empty:
        return pd.DataFrame()
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    cols = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in d.columns for c in cols):
        return pd.DataFrame()
    d = d[cols].apply(pd.to_numeric, errors="coerce").dropna()
    return indicators(d) if len(d) > 220 else pd.DataFrame()


def make_signals(d, strategy):
    below = d.Close < d.EMA20
    two_below = below & below.shift(1).fillna(False)
    trend = (
        (d.Close > d.EMA200)
        & (d.Close > d.EMA50)
        & (d.EMA20 > d.EMA50)
        & (d.EMA50 > d.EMA200)
        & d.EMA50_Rising
        & d.RSI.between(52, 67)
        & (d.VolumeRatio >= 0.9)
    )
    if strategy == "OLD":
        buy = (
            (d.Close > d.EMA200)
            & (d.EMA20 > d.EMA50)
            & (d.EMA50 > d.EMA200)
            & d.RSI.between(50, 68)
            & (d.VolumeRatio >= 0.8)
        )
        sell = below | (d.RSI < 45)
    elif strategy == "NEW":
        buy = trend & d.RSI.notna()
        sell = two_below | (d.RSI < 42)
    else:
        buy = trend & d.RSI.notna()
        sell = (d.Close < d.EMA50) | two_below | (d.RSI < 40)
    return buy.fillna(False), sell.fillna(False)


def _trade_stats(trades):
    t = pd.DataFrame(trades)
    if t.empty:
        return t, 0, 0.0, 0.0
    wins = t[t["Net P&L"] > 0]
    losses = t[t["Net P&L"] < 0]
    gross_profit = float(wins["Net P&L"].sum()) if not wins.empty else 0.0
    gross_loss = abs(float(losses["Net P&L"].sum())) if not losses.empty else 0.0
    pf = gross_profit / gross_loss if gross_loss else (float("inf") if gross_profit else 0.0)
    win_rate = len(wins) / len(t) * 100
    return t, len(t), win_rate, pf


def _yearly_table(equity, starting_capital):
    if equity.empty:
        return pd.DataFrame(columns=["Year", "Return %"])
    annual = equity["Equity"].resample("YE").last()
    returns = annual.pct_change() * 100
    if len(returns):
        returns.iloc[0] = (annual.iloc[0] / starting_capital - 1) * 100
    return pd.DataFrame(
        {"Year": annual.index.year.astype(int), "Return %": returns.values}
    )


def run_portfolio(data_map, strategy, starting_capital, risk_pct, allocation_pct, bps):
    """Daily multi-stock simulation. Signals use prior close; entries occur next open."""
    usable = {k: v for k, v in data_map.items() if not v.empty}
    if not usable:
        return None

    calendars = sorted(set().union(*[set(df.index) for df in usable.values()]))
    if len(calendars) < 2:
        return None

    signals = {}
    for stock, df in usable.items():
        buy, sell = make_signals(df, strategy)
        signals[stock] = {"buy": buy, "sell": sell, "data": df}

    fee_rate = bps / 10000.0
    trailing_mode = strategy == "HYBRID"
    cash = float(starting_capital)
    positions = {}
    trades = []
    equity_rows = []
    stock_order = sorted(usable.keys())

    def close_position(stock, date, price, reason):
        nonlocal cash
        p = positions.pop(stock)
        qty = p["qty"]
        exit_fee = qty * price * fee_rate
        cash += qty * price - exit_fee
        gross = (price - p["entry"]) * qty
        net = gross - p["entry_fee"] - exit_fee
        trades.append(
            {
                "Stock": stock,
                "Entry Date": p["entry_date"],
                "Exit Date": date,
                "Entry Price": round(p["entry"], 2),
                "Exit Price": round(price, 2),
                "Quantity": qty,
                "Gross P&L": round(gross, 2),
                "Net P&L": round(net, 2),
                "Return %": round(net / max(p["entry"] * qty, 1) * 100, 2),
                "Exit Reason": reason,
            }
        )

    for date in calendars:
        todays = {}
        for stock in stock_order:
            df = signals[stock]["data"]
            if date in df.index:
                todays[stock] = df.index.get_loc(date)

        # 1) Process exits for positions already open, using today's OHLC.
        for stock in stock_order:
            if stock not in positions or stock not in todays:
                continue
            i = todays[stock]
            df = signals[stock]["data"]
            if i == 0:
                continue
            row = df.iloc[i]
            prev = df.iloc[i - 1]
            op, hi, lo = float(row.Open), float(row.High), float(row.Low)
            atr = float(prev.ATR)
            exit_due = bool(signals[stock]["sell"].iloc[i - 1])

            if exit_due:
                close_position(stock, date, op, "NEXT-OPEN SIGNAL EXIT")
                continue

            p = positions[stock]
            if trailing_mode:
                p["highclose"] = max(p["highclose"], float(prev.Close))
                p["stop"] = max(p["stop"], p["highclose"] - 3 * atr)

            px = None
            reason = None
            if op <= p["stop"]:
                px, reason = op, "STOP GAP"
            elif lo <= p["stop"]:
                px, reason = p["stop"], "STOP"
            elif not trailing_mode and op >= p["target"]:
                px, reason = op, "TARGET GAP"
            elif not trailing_mode and hi >= p["target"]:
                px, reason = p["target"], "TARGET"
            if px is not None:
                close_position(stock, date, px, reason)

        # 2) New entries. Alphabetical ordering makes scarce-cash allocation repeatable.
        for stock in stock_order:
            if stock in positions or stock not in todays:
                continue
            i = todays[stock]
            if i == 0:
                continue
            df = signals[stock]["data"]
            if not bool(signals[stock]["buy"].iloc[i - 1]):
                continue
            prev_atr = float(df.ATR.iloc[i - 1])
            op = float(df.Open.iloc[i])
            if not np.isfinite(prev_atr) or prev_atr <= 0 or op <= 0:
                continue

            marked_equity = cash
            for held, pos in positions.items():
                held_df = signals[held]["data"]
                if date in held_df.index:
                    marked_equity += pos["qty"] * float(held_df.loc[date, "Close"])
            risk_cash = max(0.0, marked_equity * risk_pct / 100.0)
            allocation_cash = max(0.0, marked_equity * allocation_pct / 100.0)
            stop_distance = (3 if trailing_mode else 2) * prev_atr
            risk_qty = int(risk_cash / stop_distance)
            allocation_qty = int(allocation_cash / (op * (1 + fee_rate)))
            cash_qty = int(cash / (op * (1 + fee_rate)))
            qty = min(risk_qty, allocation_qty, cash_qty)
            if qty <= 0:
                continue

            entry_fee = qty * op * fee_rate
            total_cost = qty * op + entry_fee
            if total_cost > cash:
                continue
            cash -= total_cost
            positions[stock] = {
                "qty": qty,
                "entry": op,
                "entry_fee": entry_fee,
                "entry_date": date,
                "stop": op - stop_distance,
                "target": op + 2 * stop_distance if not trailing_mode else float("inf"),
                "highclose": op,
            }

            # Entry-day stop/target checks use the same conservative stop-first rule.
            row = df.iloc[i]
            lo, hi = float(row.Low), float(row.High)
            p = positions.get(stock)
            if p is not None:
                if lo <= p["stop"]:
                    close_position(stock, date, min(op, p["stop"]), "ENTRY-DAY STOP")
                elif not trailing_mode and hi >= p["target"]:
                    close_position(stock, date, max(op, p["target"]), "ENTRY-DAY TARGET")

        # 3) Mark the entire portfolio to market at today's close.
        marked = cash
        for stock, p in positions.items():
            df = signals[stock]["data"]
            if date in df.index:
                marked += p["qty"] * float(df.loc[date, "Close"])
            else:
                prior = df[df.index < date]
                if not prior.empty:
                    marked += p["qty"] * float(prior.Close.iloc[-1])
        equity_rows.append((date, marked))

    # Liquidate any remaining positions at the final available close.
    final_date = calendars[-1]
    for stock in list(positions.keys()):
        df = signals[stock]["data"]
        available = df[df.index <= final_date]
        if not available.empty:
            close_position(stock, final_date, float(available.Close.iloc[-1]), "END OF DATA")
    if equity_rows:
        equity_rows[-1] = (final_date, cash)

    equity = pd.DataFrame(equity_rows, columns=["Date", "Equity"])
    equity = equity.drop_duplicates("Date", keep="last").set_index("Date").sort_index()
    trade_df, trade_count, win_rate, profit_factor = _trade_stats(trades)
    drawdown = (equity.Equity / equity.Equity.cummax() - 1).min() * 100
    final_equity = float(equity.Equity.iloc[-1])
    yearly = _yearly_table(equity, starting_capital)
    return {
        "Final Capital ₹": final_equity,
        "Return %": (final_equity / starting_capital - 1) * 100,
        "Trades": trade_count,
        "Win Rate %": win_rate,
        "Profit Factor": profit_factor,
        "Max Drawdown %": float(drawdown),
        "Positive Years": int((yearly["Return %"] > 0).sum()) if not yearly.empty else 0,
        "Total Years": len(yearly),
        "Yearly": yearly,
        "Equity": equity,
        "Trades DF": trade_df,
    }


def pf_text(value):
    return "∞" if not np.isfinite(value) else f"{value:.2f}"


st.sidebar.header("Research settings")
period_label = st.sidebar.selectbox("Historical period", list(PERIODS), index=3)
capital = st.sidebar.number_input(
    "Virtual portfolio starting capital (₹)", 10000, 10000000, 100000, 10000
)
risk = st.sidebar.slider("Risk budget per position (%)", 0.25, 3.0, 1.0, 0.25)
allocation = st.sidebar.slider("Maximum allocation per stock (%)", 5, 50, 20, 5)
base_cost = st.sidebar.number_input("Transaction cost per side (BPS)", 0, 100, 10, 1)
run = st.sidebar.button("RUN 11.12 PORTFOLIO RESEARCH", type="primary", use_container_width=True)
st.sidebar.caption("Virtual historical analysis only. No real-money trading.")

st.info(
    "11.12 tests OLD, NEW and HYBRID as three separate portfolios. "
    "All four stocks share one virtual cash balance in each test. "
    "When several stocks signal on the same day, entries are processed alphabetically."
)

if run:
    data_map = {}
    errors = {}
    progress = st.progress(0)
    status = st.empty()
    for n, (stock, symbol) in enumerate(STOCKS.items(), 1):
        status.write(f"Loading {stock}…")
        try:
            frame = load_data(symbol, PERIODS[period_label])
            if frame.empty:
                errors[stock] = "Yahoo Finance data unavailable or insufficient history."
            else:
                data_map[stock] = frame
        except Exception as exc:
            errors[stock] = str(exc)[:180]
        progress.progress(n / len(STOCKS))

    portfolio_results = {}
    portfolio_summary = []
    portfolio_yearly = []
    portfolio_costs = []
    portfolio_trades = []

    for strategy in STRATEGIES:
        base = run_portfolio(data_map, strategy, capital, risk, allocation, base_cost)
        portfolio_results[strategy] = base
        if base is None:
            continue
        portfolio_summary.append(
            {
                "Portfolio": "All available stocks",
                "Strategy": strategy,
                "Final Capital ₹": round(base["Final Capital ₹"], 2),
                "Return %": round(base["Return %"], 2),
                "Trades": base["Trades"],
                "Win Rate %": round(base["Win Rate %"], 2),
                "Profit Factor": pf_text(base["Profit Factor"]),
                "Max Drawdown %": round(base["Max Drawdown %"], 2),
                "Positive Years": f'{base["Positive Years"]}/{base["Total Years"]}',
            }
        )
        for _, item in base["Yearly"].iterrows():
            portfolio_yearly.append(
                {"Strategy": strategy, "Year": int(item.Year), "Return %": round(item["Return %"], 2)}
            )
        if not base["Trades DF"].empty:
            for _, trade in base["Trades DF"].iterrows():
                row = trade.to_dict()
                row["Strategy"] = strategy
                portfolio_trades.append(row)

        for cost_bps in COSTS:
            cost_result = run_portfolio(data_map, strategy, capital, risk, allocation, cost_bps)
            if cost_result is not None:
                portfolio_costs.append(
                    {
                        "Strategy": strategy,
                        "Cost BPS/side": cost_bps,
                        "Final Capital ₹": round(cost_result["Final Capital ₹"], 2),
                        "Return %": round(cost_result["Return %"], 2),
                        "Profit Factor": pf_text(cost_result["Profit Factor"]),
                        "Max Drawdown %": round(cost_result["Max Drawdown %"], 2),
                        "Trades": cost_result["Trades"],
                    }
                )

    state = {
        "results": portfolio_results,
        "summary": pd.DataFrame(portfolio_summary),
        "yearly": pd.DataFrame(portfolio_yearly),
        "cost": pd.DataFrame(portfolio_costs),
        "trades": pd.DataFrame(portfolio_trades),
        "errors": errors,
        "settings": {
            "Period": period_label,
            "Starting virtual capital ₹": capital,
            "Risk budget %": risk,
            "Per-stock allocation cap %": allocation,
            "Base cost BPS/side": base_cost,
            "Stocks loaded": ", ".join(data_map.keys()),
        },
    }
    st.session_state["r1112"] = state
    status.success("11.12 portfolio research completed.")

state = st.session_state.get("r1112")
if state:
    summary = state["summary"]
    yearly = state["yearly"]
    cost = state["cost"]
    trades = state["trades"]

    st.header("1. Shared-capital portfolio results")
    copy_table("OLD vs NEW vs HYBRID — portfolio summary", summary)

    st.header("2. Year-by-year portfolio returns")
    copy_table("Annual portfolio returns", yearly)

    st.header("3. Transaction-cost sensitivity")
    copy_table("10 / 20 / 30 BPS per side", cost)

    st.header("4. Portfolio equity curves")
    for strategy in STRATEGIES:
        result = state["results"].get(strategy)
        if result is None:
            continue
        st.subheader(f"{strategy} portfolio")
        cols = st.columns(4)
        cols[0].metric("Total return", f'{result["Return %"]:.2f}%')
        cols[1].metric("Profit factor", pf_text(result["Profit Factor"]))
        cols[2].metric("Maximum drawdown", f'{result["Max Drawdown %"]:.2f}%')
        cols[3].metric("Positive years", f'{result["Positive Years"]}/{result["Total Years"]}')
        chart = go.Figure(
            go.Scatter(
                x=result["Equity"].index,
                y=result["Equity"]["Equity"],
                mode="lines",
                name=strategy,
            )
        )
        chart.add_hline(y=capital, line_dash="dash", annotation_text="Starting capital")
        chart.update_layout(
            title=f"{strategy} — shared-capital equity",
            yaxis_title="Portfolio equity (₹)",
            height=340,
        )
        st.plotly_chart(chart, use_container_width=True)

    st.header("5. Complete portfolio trade history")
    copy_table("All portfolio trades — copy icon", trades)

    report = (
        "KJ AI TRADER 11.12 — SHARED-CAPITAL HISTORICAL RESEARCH\n"
        + str(state["settings"])
        + "\n\nPORTFOLIO SUMMARY\n"
        + (summary.to_string(index=False) if not summary.empty else "No results")
        + "\n\nYEAR-BY-YEAR RETURNS\n"
        + (yearly.to_string(index=False) if not yearly.empty else "No results")
        + "\n\nTRANSACTION COST SENSITIVITY\n"
        + (cost.to_string(index=False) if not cost.empty else "No results")
        + "\n\nALL PORTFOLIO TRADES\n"
        + (trades.to_string(index=False) if not trades.empty else "No trades")
    )
    if state["errors"]:
        report += "\n\nDATA WARNINGS\n" + str(state["errors"])
    st.header("6. Complete combined report — copy icon")
    st.code(report, language=None)

    if state["errors"]:
        st.header("Data warnings")
        for stock, message in state["errors"].items():
            st.warning(f"{stock}: {message}")
else:
    st.info("Choose settings in the sidebar and press RUN 11.12 PORTFOLIO RESEARCH.")

st.divider()
st.caption(
    "Educational historical simulation only; it does not identify investments or predict future returns. "
    "Signals are calculated from the previous completed daily bar and entries use the next available open. "
    "Existing positions are checked against daily OHLC; if stop and target are both touched, stop is assumed first. "
    "Same-day signals are processed in alphabetical stock order. Transaction costs are modelled as a fixed BPS "
    "charge on each entry and exit; slippage, liquidity, taxes, data errors and real execution can differ."
)
