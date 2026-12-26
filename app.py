import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go

st.set_page_config(page_title="KJ AI Trader 11.10", page_icon="📈", layout="wide")
st.title("📈 KJ AI Trader 11.10")
st.caption("Historical research only | Next-open execution | ATR look-ahead correction | Cost and regime robustness")

STOCKS = {
    "RELIANCE": "RELIANCE.NS",
    "SBI": "SBIN.NS",
    "BHARTI AIRTEL": "BHARTIARTL.NS",
    "SUN PHARMA": "SUNPHARMA.NS",
}
PERIODS = {"1 Year": "1y", "2 Years": "2y", "5 Years": "5y", "10 Years": "10y"}
STRATEGIES = ["OLD", "NEW", "HYBRID"]
COST_TESTS = [10, 20, 30]


def indicators(raw):
    d = raw.copy()
    for n in (20, 50, 200):
        d[f"EMA{n}"] = d["Close"].ewm(span=n, adjust=False).mean()
    delta = d["Close"].diff()
    gain, loss = delta.clip(lower=0), -delta.clip(upper=0)
    ag = gain.ewm(alpha=1/14, adjust=False).mean()
    al = loss.ewm(alpha=1/14, adjust=False).mean()
    d["RSI"] = 100 - 100 / (1 + ag / al.replace(0, np.nan))
    tr = pd.concat([
        d["High"] - d["Low"],
        (d["High"] - d["Close"].shift()).abs(),
        (d["Low"] - d["Close"].shift()).abs()
    ], axis=1).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1/14, adjust=False).mean()
    d["VolumeRatio"] = d["Volume"] / d["Volume"].rolling(20).mean().replace(0, np.nan)
    up, down = d["High"].diff(), -d["Low"].diff()
    plus = up.where((up > down) & (up > 0), 0.0)
    minus = down.where((down > up) & (down > 0), 0.0)
    pdi = 100 * plus.ewm(alpha=1/14, adjust=False).mean() / d["ATR"].replace(0, np.nan)
    mdi = 100 * minus.ewm(alpha=1/14, adjust=False).mean() / d["ATR"].replace(0, np.nan)
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    d["ADX"] = dx.ewm(alpha=1/14, adjust=False).mean()
    d["EMA50_Rising"] = d["EMA50"] > d["EMA50"].shift(5)
    return d.replace([np.inf, -np.inf], np.nan).dropna()


@st.cache_data(ttl=3600)
def get_data(symbol, period):
    d = yf.download(symbol, period=period, interval="1d", auto_adjust=True, progress=False)
    if d is None or d.empty:
        return pd.DataFrame()
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    required = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in d.columns for c in required):
        return pd.DataFrame()
    d = d[required].apply(pd.to_numeric, errors="coerce").dropna()
    if len(d) < 230:
        return pd.DataFrame()
    return indicators(d)


def signals(d, strategy):
    below20 = d["Close"] < d["EMA20"]
    two_below20 = below20 & below20.shift(1).fillna(False)
    trend_buy = (
        (d["Close"] > d["EMA200"]) &
        (d["Close"] > d["EMA50"]) &
        (d["EMA20"] > d["EMA50"]) &
        (d["EMA50"] > d["EMA200"]) &
        d["EMA50_Rising"] &
        d["RSI"].between(52, 67) &
        (d["VolumeRatio"] >= 0.9) &
        (d["ADX"] >= 18)
    )
    if strategy == "OLD":
        buy = (
            (d["Close"] > d["EMA200"]) &
            (d["EMA20"] > d["EMA50"]) &
            (d["EMA50"] > d["EMA200"]) &
            d["RSI"].between(50, 68) &
            (d["VolumeRatio"] >= 0.8)
        )
        sell = below20 | (d["RSI"] < 45)
    elif strategy == "NEW":
        buy = trend_buy
        sell = two_below20 | (d["RSI"] < 42)
    else:
        buy = trend_buy
        sell = (d["Close"] < d["EMA50"]) | two_below20 | (d["RSI"] < 40)
    return buy.fillna(False), sell.fillna(False)


def backtest(d, strategy, starting_cash, risk_pct, allocation_pct, bps):
    """Daily-bar model: signals/ATR known at prior close; entries and signal exits at next open.
    If stop and target both occur in one bar, stop is assumed first (conservative).
    Stop/target gap fills use the opening price when it is worse/better than the trigger.
    """
    if d.empty or len(d) < 2:
        return None
    buy, sell = signals(d, strategy)
    cash = float(starting_cash)
    qty = 0
    entry = entry_fee = stop = target = 0.0
    entry_date = None
    highest_close = 0.0
    fee = bps / 10000.0
    trailing = strategy == "HYBRID"
    trades, eq = [], []

    def close_position(date, price, reason):
        nonlocal cash, qty, entry, entry_fee, stop, target, entry_date, highest_close
        proceeds = qty * price
        exit_fee = proceeds * fee
        cash += proceeds - exit_fee
        gross = (price - entry) * qty
        net = gross - entry_fee - exit_fee
        trades.append({
            "Entry Date": entry_date, "Exit Date": date,
            "Entry Price": round(entry, 2), "Exit Price": round(price, 2),
            "Quantity": qty, "Gross P&L": round(gross, 2),
            "Net P&L": round(net, 2),
            "Return %": round(net / max(entry * qty, 1) * 100, 2),
            "Exit Reason": reason
        })
        qty = 0
        entry = entry_fee = stop = target = highest_close = 0.0
        entry_date = None

    # Include initial capital as the first equity observation.
    eq.append({"Date": d.index[0], "Equity": cash})
    for i in range(1, len(d)):
        date, row = d.index[i], d.iloc[i]
        op, hi, lo, close = map(float, [row.Open, row.High, row.Low, row.Close])
        prev_atr = float(d["ATR"].iloc[i-1])
        signal_exit_due = bool(sell.iloc[i-1])

        # Existing position: a close-generated sell signal is executable at today's open.
        if qty > 0 and signal_exit_due:
            close_position(date, op, "NEXT-OPEN SIGNAL EXIT")

        # Update trailing stop using information available before today's session.
        if qty > 0 and trailing:
            prev_close = float(d["Close"].iloc[i-1])
            highest_close = max(highest_close, prev_close)
            stop = max(stop, highest_close - 3 * prev_atr)

        # Intraday protective orders. Conservative stop-first rule if both levels are touched.
        if qty > 0:
            exit_price, reason = None, None
            if op <= stop:
                exit_price, reason = op, "STOP GAP"
            elif lo <= stop:
                exit_price, reason = stop, "STOP / TRAILING STOP"
            elif not trailing and op >= target:
                exit_price, reason = op, "TARGET GAP"
            elif not trailing and hi >= target:
                exit_price, reason = target, "TARGET"
            if exit_price is not None:
                close_position(date, exit_price, reason)

        # Entry: previous completed day's signal and ATR; fill at today's open.
        if qty == 0 and not signal_exit_due and bool(buy.iloc[i-1]) and prev_atr > 0 and op > 0:
            stop_distance = (3 if trailing else 2) * prev_atr
            risk_amount = cash * risk_pct / 100
            risk_qty = int(risk_amount / stop_distance) if stop_distance > 0 else 0
            alloc_amount = cash * allocation_pct / 100
            alloc_qty = int(alloc_amount / (op * (1 + fee))) if op > 0 else 0
            new_qty = min(risk_qty, alloc_qty)
            purchase = new_qty * op
            buy_fee = purchase * fee
            if new_qty > 0 and purchase + buy_fee <= cash:
                cash -= purchase + buy_fee
                qty, entry, entry_fee, entry_date = new_qty, op, buy_fee, date
                stop = op - stop_distance
                target = op + 2 * stop_distance if not trailing else 0.0
                highest_close = op
                # Check entry-day OHLC against protective levels too.
                if lo <= stop:
                    close_position(date, min(op, stop), "ENTRY-DAY STOP")
                elif not trailing and hi >= target:
                    close_position(date, max(op, target), "ENTRY-DAY TARGET")

        eq.append({"Date": date, "Equity": cash + qty * close})

    if qty > 0:
        last_date, last_close = d.index[-1], float(d["Close"].iloc[-1])
        close_position(last_date, last_close, "END OF DATA")
        eq[-1]["Equity"] = cash

    equity = pd.DataFrame(eq).drop_duplicates("Date", keep="last").set_index("Date")
    trade_df = pd.DataFrame(trades)
    drawdown = equity["Equity"] / equity["Equity"].cummax() - 1
    yearly_equity = equity["Equity"].resample("YE").last()
    yearly_ret = yearly_equity.pct_change() * 100
    if len(yearly_ret):
        yearly_ret.iloc[0] = (yearly_equity.iloc[0] / starting_cash - 1) * 100
    yearly = pd.DataFrame({"Year": yearly_ret.index.year, "Return %": yearly_ret.values}).dropna()
    wins = trade_df[trade_df["Net P&L"] > 0] if not trade_df.empty else pd.DataFrame()
    losses = trade_df[trade_df["Net P&L"] < 0] if not trade_df.empty else pd.DataFrame()
    gp = float(wins["Net P&L"].sum()) if not wins.empty else 0.0
    gl = abs(float(losses["Net P&L"].sum())) if not losses.empty else 0.0
    pf = gp / gl if gl else (float("inf") if gp else 0.0)
    final = float(equity["Equity"].iloc[-1])
    return {
        "Final Capital ₹": final,
        "Return %": (final / starting_cash - 1) * 100,
        "Trades": len(trade_df),
        "Win Rate %": len(wins) / len(trade_df) * 100 if len(trade_df) else 0.0,
        "Profit Factor": pf,
        "Max Drawdown %": float(drawdown.min() * 100),
        "Positive Years": int((yearly["Return %"] > 0).sum()),
        "Total Years": len(yearly),
        "Yearly": yearly, "Equity": equity, "Trades DF": trade_df
    }



def portfolio_backtest(data_map, strategy, starting_cash, risk_pct, allocation_pct, bps):
    """Shared-cash portfolio model using common dates and next-open signal execution.
    At each open, exits are processed before entries. A stock exited that day cannot
    re-enter until a later session. Simultaneous entries are ranked by prior-day ADX,
    then ticker name for deterministic tie-breaking. Stop-first is assumed when both
    stop and target are touched in the same daily bar.
    """
    if not data_map:
        return None
    common = None
    for d in data_map.values():
        common = d.index if common is None else common.intersection(d.index)
    common = common.sort_values()
    if len(common) < 2:
        return None
    aligned = {s: d.loc[common].copy() for s, d in data_map.items()}
    names = list(aligned)
    sigs = {s: signals(d, strategy) for s, d in aligned.items()}
    fee = bps / 10000.0
    trailing = strategy == "HYBRID"
    cash = float(starting_cash)
    positions = {}
    trades = []
    eq_rows = [{"Date": common[0], "Equity": cash}]

    def close_one(stock, date, price, reason):
        nonlocal cash
        p = positions.pop(stock)
        proceeds = p["qty"] * price
        exit_fee = proceeds * fee
        cash += proceeds - exit_fee
        gross = (price - p["entry"]) * p["qty"]
        net = gross - p["entry_fee"] - exit_fee
        trades.append({
            "Stock": stock, "Entry Date": p["entry_date"], "Exit Date": date,
            "Entry Price": round(p["entry"], 2), "Exit Price": round(price, 2),
            "Quantity": p["qty"], "Gross P&L": round(gross, 2),
            "Net P&L": round(net, 2),
            "Return %": round(net / max(p["entry"] * p["qty"], 1) * 100, 2),
            "Exit Reason": reason
        })

    for i in range(1, len(common)):
        date = common[i]
        closed_today = set()

        # 1) Process signal exits at the open for positions held overnight.
        for stock in names:
            if stock not in positions:
                continue
            d = aligned[stock]
            op = float(d["Open"].iloc[i])
            if bool(sigs[stock][1].iloc[i-1]):
                close_one(stock, date, op, "NEXT-OPEN SIGNAL EXIT")
                closed_today.add(stock)

        # 2) Update trailing stops using only information available before today's session.
        for stock in list(positions):
            if trailing:
                d = aligned[stock]
                p = positions[stock]
                prev_close = float(d["Close"].iloc[i-1])
                prev_atr = float(d["ATR"].iloc[i-1])
                p["highest_close"] = max(p["highest_close"], prev_close)
                p["stop"] = max(p["stop"], p["highest_close"] - 3 * prev_atr)

        # 3) Process protective orders for existing positions.
        for stock in list(positions):
            d = aligned[stock]
            row = d.iloc[i]
            op, hi, lo = map(float, [row.Open, row.High, row.Low])
            p = positions[stock]
            exit_price, reason = None, None
            if op <= p["stop"]:
                exit_price, reason = op, "STOP GAP"
            elif lo <= p["stop"]:
                exit_price, reason = p["stop"], "STOP / TRAILING STOP"
            elif not trailing and op >= p["target"]:
                exit_price, reason = op, "TARGET GAP"
            elif not trailing and hi >= p["target"]:
                exit_price, reason = p["target"], "TARGET"
            if exit_price is not None:
                close_one(stock, date, exit_price, reason)
                closed_today.add(stock)

        # 4) Calculate portfolio equity at prior close for risk/allocation sizing.
        prior_equity = cash
        for stock, p in positions.items():
            prior_equity += p["qty"] * float(aligned[stock]["Close"].iloc[i-1])

        # 5) Rank simultaneous new signals by prior-day ADX, then stock name.
        candidates = []
        for stock in names:
            if stock in positions or stock in closed_today:
                continue
            d = aligned[stock]
            buy_sig = bool(sigs[stock][0].iloc[i-1])
            atr = float(d["ATR"].iloc[i-1])
            op = float(d["Open"].iloc[i])
            if buy_sig and atr > 0 and op > 0:
                adx = float(d["ADX"].iloc[i-1])
                candidates.append((-(adx if np.isfinite(adx) else 0.0), stock))
        candidates.sort()

        for _, stock in candidates:
            d = aligned[stock]
            op = float(d["Open"].iloc[i])
            hi, lo, close = map(float, [d["High"].iloc[i], d["Low"].iloc[i], d["Close"].iloc[i]])
            prev_atr = float(d["ATR"].iloc[i-1])
            stop_distance = (3 if trailing else 2) * prev_atr

            # Revalue after each fill so multiple entries share one cash/equity pool.
            current_equity = cash
            for held_stock, p in positions.items():
                current_equity += p["qty"] * float(aligned[held_stock]["Close"].iloc[i-1])
            risk_amount = current_equity * risk_pct / 100
            risk_qty = int(risk_amount / stop_distance) if stop_distance > 0 else 0
            allocation_amount = current_equity * allocation_pct / 100
            allocation_qty = int(allocation_amount / (op * (1 + fee)))
            cash_qty = int(cash / (op * (1 + fee)))
            new_qty = min(risk_qty, allocation_qty, cash_qty)
            purchase = new_qty * op
            buy_fee = purchase * fee
            if new_qty <= 0 or purchase + buy_fee > cash:
                continue

            cash -= purchase + buy_fee
            stop = op - stop_distance
            target = op + 2 * stop_distance if not trailing else 0.0
            positions[stock] = {
                "qty": new_qty, "entry": op, "entry_fee": buy_fee,
                "entry_date": date, "stop": stop, "target": target,
                "highest_close": op
            }

            # Entry-day OHLC protection; stop wins if both levels are touched.
            if lo <= stop:
                close_one(stock, date, min(op, stop), "ENTRY-DAY STOP")
                closed_today.add(stock)
            elif not trailing and hi >= target:
                close_one(stock, date, max(op, target), "ENTRY-DAY TARGET")
                closed_today.add(stock)

        # 6) End-of-day mark-to-market for the whole portfolio.
        equity_now = cash
        for stock, p in positions.items():
            equity_now += p["qty"] * float(aligned[stock]["Close"].iloc[i])
        eq_rows.append({"Date": date, "Equity": equity_now})

    # Liquidate remaining virtual positions at the last available close.
    last_date = common[-1]
    for stock in list(positions):
        close_one(stock, last_date, float(aligned[stock]["Close"].iloc[-1]), "END OF DATA")
    if len(eq_rows) > 1:
        eq_rows[-1]["Equity"] = cash

    equity = pd.DataFrame(eq_rows).drop_duplicates("Date", keep="last").set_index("Date")
    trade_df = pd.DataFrame(trades)
    drawdown = equity["Equity"] / equity["Equity"].cummax() - 1
    yearly_equity = equity["Equity"].resample("YE").last()
    yearly_ret = yearly_equity.pct_change() * 100
    if len(yearly_ret):
        yearly_ret.iloc[0] = (yearly_equity.iloc[0] / starting_cash - 1) * 100
    yearly = pd.DataFrame({"Year": yearly_ret.index.year, "Return %": yearly_ret.values}).dropna()
    wins = trade_df[trade_df["Net P&L"] > 0] if not trade_df.empty else pd.DataFrame()
    losses = trade_df[trade_df["Net P&L"] < 0] if not trade_df.empty else pd.DataFrame()
    gp = float(wins["Net P&L"].sum()) if not wins.empty else 0.0
    gl = abs(float(losses["Net P&L"].sum())) if not losses.empty else 0.0
    pf = gp / gl if gl else (float("inf") if gp else 0.0)
    final = float(equity["Equity"].iloc[-1])
    return {
        "Final Capital ₹": final, "Return %": (final / starting_cash - 1) * 100,
        "Trades": len(trade_df),
        "Win Rate %": len(wins) / len(trade_df) * 100 if len(trade_df) else 0.0,
        "Profit Factor": pf, "Max Drawdown %": float(drawdown.min() * 100),
        "Positive Years": int((yearly["Return %"] > 0).sum()),
        "Total Years": len(yearly), "Yearly": yearly,
        "Equity": equity, "Trades DF": trade_df
    }


def safe_pf(x):
    return "∞" if not np.isfinite(x) else f"{x:.2f}"


st.sidebar.header("Research settings")
period_label = st.sidebar.selectbox("Historical period", list(PERIODS), index=3)
capital = st.sidebar.number_input("Virtual starting capital (₹)", 10000, 10000000, 100000, 10000)
risk = st.sidebar.slider("Risk budget per trade (%)", 0.25, 3.0, 1.0, 0.25)
allocation = st.sidebar.slider("Maximum allocation per stock (%)", 5, 50, 20, 5)
base_cost = st.sidebar.number_input("Base transaction cost per side (BPS)", 0, 100, 10, 1)
run = st.sidebar.button("RUN 11.10 ROBUSTNESS RESEARCH", type="primary", use_container_width=True)
st.sidebar.caption("No live orders, broker connection, or real-money execution.")

if run:
    progress = st.progress(0)
    status = st.empty()
    data_map, errors = {}, {}
    for n, (stock, symbol) in enumerate(STOCKS.items(), start=1):
        status.write(f"Loading {stock}...")
        try:
            d = get_data(symbol, PERIODS[period_label])
            if d.empty:
                errors[stock] = "Insufficient or unavailable Yahoo Finance data."
            else:
                data_map[stock] = d
        except Exception as e:
            errors[stock] = str(e)[:180]
        progress.progress(n / len(STOCKS))
    results = {}
    for stock, d in data_map.items():
        results[stock] = {}
        for strategy in STRATEGIES:
            results[stock][strategy] = backtest(d, strategy, capital, risk, allocation, base_cost)
    portfolio_results = {}
    portfolio_cost_rows = []
    for strategy in STRATEGIES:
        portfolio_results[strategy] = portfolio_backtest(
            data_map, strategy, capital, risk, allocation, base_cost
        )
        for c in COST_TESTS:
            pr = portfolio_backtest(data_map, strategy, capital, risk, allocation, c)
            if pr:
                portfolio_cost_rows.append({
                    "Strategy": strategy, "Cost BPS/side": c,
                    "Final Capital ₹": round(pr["Final Capital ₹"], 2),
                    "Return %": round(pr["Return %"], 2),
                    "Trades": pr["Trades"],
                    "Profit Factor": safe_pf(pr["Profit Factor"]),
                    "Max Drawdown %": round(pr["Max Drawdown %"], 2),
                    "Positive Years": f'{pr["Positive Years"]}/{pr["Total Years"]}'
                })

    cost_rows = []
    for stock, d in data_map.items():
        for strategy in STRATEGIES:
            for c in COST_TESTS:
                r = backtest(d, strategy, capital, risk, allocation, c)
                if r:
                    cost_rows.append({"Stock": stock, "Strategy": strategy, "Cost BPS/side": c,
                                      "Return %": r["Return %"], "Max Drawdown %": r["Max Drawdown %"],
                                      "Profit Factor": r["Profit Factor"], "Trades": r["Trades"]})
    regime_rows = []
    for stock, d in data_map.items():
        # Fixed calendar split, not optimized on results. First/second half are clearly labeled.
        midpoint = d.index.min() + (d.index.max() - d.index.min()) / 2
        for label, part in [("Earlier half", d[d.index <= midpoint]), ("Later half", d[d.index > midpoint])]:
            if len(part) >= 220:
                for strategy in STRATEGIES:
                    r = backtest(part, strategy, capital, risk, allocation, base_cost)
                    if r:
                        regime_rows.append({"Stock": stock, "Period": label, "Strategy": strategy,
                                            "Start": part.index.min().date(), "End": part.index.max().date(),
                                            "Return %": r["Return %"], "Max Drawdown %": r["Max Drawdown %"],
                                            "Profit Factor": r["Profit Factor"],
                                            "Positive Years": f'{r["Positive Years"]}/{r["Total Years"]}'})
    st.session_state["kj119"] = {
        "results": results, "cost": pd.DataFrame(cost_rows),
        "portfolio": portfolio_results,
        "portfolio_cost": pd.DataFrame(portfolio_cost_rows),
        "regime": pd.DataFrame(regime_rows), "errors": errors,
        "settings": {"period": period_label, "capital": capital, "risk": risk,
                     "allocation": allocation, "cost": base_cost}
    }
    status.success("11.10 research run completed.")

state = st.session_state.get("kj119")
if not state:
    st.info("Set the research period and assumptions, then run the 11.10 research.")
else:
    results, cost_df, regime_df, errors = state["results"], state["cost"], state["regime"], state["errors"]
    rows, yearly_rows = [], []
    for stock, sr in results.items():
        for strategy, r in sr.items():
            if r is None:
                continue
            rows.append({"Stock": stock, "Strategy": strategy,
                         "Final Capital ₹": round(r["Final Capital ₹"], 2),
                         "Return %": round(r["Return %"], 2), "Trades": r["Trades"],
                         "Win Rate %": round(r["Win Rate %"], 2),
                         "Profit Factor": safe_pf(r["Profit Factor"]),
                         "Max Drawdown %": round(r["Max Drawdown %"], 2),
                         "Positive Years": f'{r["Positive Years"]}/{r["Total Years"]}'})
            for _, yr in r["Yearly"].iterrows():
                yearly_rows.append({"Stock": stock, "Strategy": strategy,
                                    "Year": int(yr["Year"]), "Return %": round(float(yr["Return %"]), 2)})
    summary = pd.DataFrame(rows)
    yearly_df = pd.DataFrame(yearly_rows)
    st.header("Shared-capital portfolio research")
    st.caption(
        "One virtual cash pool across the available stocks. Entries/exits use next-open execution; "
        "same-day re-entry is blocked. Simultaneous entries are ranked by prior-day ADX, then ticker name."
    )
    portfolio_rows = []
    for strat, pr in state["portfolio"].items():
        if pr:
            portfolio_rows.append({
                "Strategy": strat,
                "Final Capital ₹": round(pr["Final Capital ₹"], 2),
                "Return %": round(pr["Return %"], 2),
                "Trades": pr["Trades"],
                "Win Rate %": round(pr["Win Rate %"], 2),
                "Profit Factor": safe_pf(pr["Profit Factor"]),
                "Max Drawdown %": round(pr["Max Drawdown %"], 2),
                "Positive Years": f'{pr["Positive Years"]}/{pr["Total Years"]}'
            })
    portfolio_summary = pd.DataFrame(portfolio_rows)
    st.dataframe(portfolio_summary, use_container_width=True, hide_index=True)
    st.download_button(
        "Download shared portfolio results CSV",
        portfolio_summary.to_csv(index=False).encode("utf-8-sig"),
        "kj_ai_trader_11_10_shared_portfolio.csv", "text/csv"
    )
    if not state["portfolio_cost"].empty:
        st.subheader("Shared portfolio cost sensitivity")
        st.dataframe(state["portfolio_cost"], use_container_width=True, hide_index=True)
    for strat, pr in state["portfolio"].items():
        if pr:
            st.subheader(f"{strat} shared portfolio equity")
            pfig = go.Figure(go.Scatter(
                x=pr["Equity"].index, y=pr["Equity"]["Equity"], mode="lines"
            ))
            pfig.add_hline(y=capital, line_dash="dash", annotation_text="Starting capital")
            pfig.update_layout(
                title=f"Shared portfolio — {strat}",
                yaxis_title="Virtual equity (₹)", height=320
            )
            st.plotly_chart(pfig, use_container_width=True)
            with st.expander(f"{strat} shared portfolio trade history"):
                st.dataframe(pr["Trades DF"], use_container_width=True, hide_index=True)
                st.download_button(
                    f"Download {strat} portfolio trades",
                    pr["Trades DF"].to_csv(index=False).encode("utf-8-sig"),
                    f"kj_ai_trader_11_10_{strat.lower()}_portfolio_trades.csv",
                    "text/csv", key=f"portfolio_trades_{strat}"
                )

    st.header("Individual stock results")
    st.dataframe(summary, use_container_width=True, hide_index=True)
    st.download_button("Download individual results CSV", summary.to_csv(index=False).encode("utf-8-sig"),
                       "kj_ai_trader_11_10_individual_results.csv", "text/csv")

    st.header("Stock consistency view")
    if not summary.empty:
        consistency = summary.copy()
        consistency["PF numeric"] = consistency["Profit Factor"].replace("∞", np.inf).astype(float)
        consistency["Positive-year numerator"] = consistency["Positive Years"].str.split("/").str[0].astype(int)
        consistency["Positive-year denominator"] = consistency["Positive Years"].str.split("/").str[1].astype(int)
        consistency = consistency.groupby("Stock").agg(
            Tested_Strategies=("Strategy", "count"),
            Avg_Return=("Return %", "mean"),
            Avg_PF=("PF numeric", "mean"),
            Worst_Drawdown=("Max Drawdown %", "min"),
            Positive_Years=("Positive-year numerator", "sum"),
            Tested_Years=("Positive-year denominator", "sum")
        ).reset_index()
        consistency["Positive-Year Rate %"] = 100 * consistency["Positive_Years"] / consistency["Tested_Years"].replace(0, np.nan)
        consistency = consistency.rename(columns={"Avg_Return": "Average Strategy Return %", "Avg_PF": "Average PF", "Worst_Drawdown": "Worst Drawdown %"})
        st.dataframe(consistency.sort_values(["Positive-Year Rate %", "Worst Drawdown %"], ascending=[False, False]),
                     use_container_width=True, hide_index=True)
        st.caption("This descriptive view pools strategy-year observations; it is not a forecast or a stock recommendation.")

    st.header("Year-by-year returns")
    st.dataframe(yearly_df, use_container_width=True, hide_index=True)
    st.download_button("Download all stock-year results CSV", yearly_df.to_csv(index=False).encode("utf-8-sig"),
                       "kj_ai_trader_11_10_yearly_results.csv", "text/csv")

    st.header("Transaction-cost sensitivity")
    st.caption("Same strategy rules and dates; only assumed transaction costs change.")
    st.dataframe(cost_df, use_container_width=True, hide_index=True)
    st.download_button("Download cost sensitivity CSV", cost_df.to_csv(index=False).encode("utf-8-sig"),
                       "kj_ai_trader_11_10_cost_sensitivity.csv", "text/csv")

    st.header("Earlier-half vs later-half robustness")
    st.caption("The historical sample is split at its midpoint. This is a diagnostic, not an optimized train/test system.")
    st.dataframe(regime_df, use_container_width=True, hide_index=True)
    st.download_button("Download period split CSV", regime_df.to_csv(index=False).encode("utf-8-sig"),
                       "kj_ai_trader_11_10_period_split.csv", "text/csv")

    st.header("Combined research report — copy once")
    settings = state["settings"]
    report = (
        "KJ AI TRADER 11.10 — HISTORICAL RESEARCH\n"
        f'Period: {settings["period"]} | Capital: ₹{settings["capital"]:,.0f} | '
        f'Risk budget: {settings["risk"]}% | Allocation cap: {settings["allocation"]}% | '
        f'Base cost: {settings["cost"]} BPS/side\n\n'
        "INDIVIDUAL RESULTS\n" + summary.to_string(index=False) +
        "\n\nYEARLY RESULTS\n" + yearly_df.to_string(index=False) +
        "\n\nCOST SENSITIVITY\n" + cost_df.to_string(index=False) +
        "\n\nPERIOD SPLIT\n" + regime_df.to_string(index=False)
    )
    if errors:
        report += "\n\nDATA WARNINGS\n" + "\n".join(f"{k}: {v}" for k, v in errors.items())
    st.text_area("Select all and copy this complete report", report, height=420)

    st.header("Individual stock deep dive")
    stock_choice = st.selectbox("Stock", list(results))
    strategy_choice = st.selectbox("Strategy", STRATEGIES)
    r = results[stock_choice][strategy_choice]
    if r:
        m = st.columns(4)
        m[0].metric("Return", f'{r["Return %"]:.2f}%')
        m[1].metric("Profit factor", safe_pf(r["Profit Factor"]))
        m[2].metric("Max drawdown", f'{r["Max Drawdown %"]:.2f}%')
        m[3].metric("Positive years", f'{r["Positive Years"]}/{r["Total Years"]}')
        fig = go.Figure(go.Scatter(x=r["Equity"].index, y=r["Equity"]["Equity"], mode="lines"))
        fig.add_hline(y=capital, line_dash="dash", annotation_text="Starting capital")
        fig.update_layout(title=f"{stock_choice} — {strategy_choice}", yaxis_title="Virtual equity (₹)", height=360)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(r["Trades DF"], use_container_width=True, hide_index=True)
        st.download_button("Download selected trade history",
                           r["Trades DF"].to_csv(index=False).encode("utf-8-sig"),
                           f"{stock_choice}_{strategy_choice}_11_10_trades.csv", "text/csv")

    if errors:
        st.header("Data warnings")
        for stock, message in errors.items():
            st.warning(f"{stock}: {message}")

st.divider()
st.caption(
    "KJ AI Trader 11.10 | Educational historical backtesting only. "
    "Daily OHLC bars cannot reveal the exact intraday order of stop/target touches; "
    "when both are touched, this model assumes the stop happened first. "
    "Costs, slippage, liquidity, corporate actions and data quality can still differ from reality. "
    "Past performance does not predict future results. No live trading."
)
