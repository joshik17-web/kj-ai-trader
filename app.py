import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
import io
import zipfile

st.set_page_config(
    page_title="KJ AI Trader 11.16",
    page_icon="📈",
    layout="wide"
)

st.title("📈 KJ AI Trader 11.16")
st.caption(
    "Stock Quality Research | Monthly Performance | "
    "Trade Diagnostics | Risk Testing | Virtual Capital Only"
)

STOCKS = {
    "RELIANCE": "RELIANCE.NS",
    "SBI": "SBIN.NS",
    "BHARTI AIRTEL": "BHARTIARTL.NS",
    "SUN PHARMA": "SUNPHARMA.NS"
}

PERIODS = {
    "1 Year": "1y",
    "2 Years": "2y",
    "5 Years": "5y",
    "10 Years": "10y"
}

STRATEGIES = ["OLD", "NEW", "HYBRID"]
COSTS = [10, 20, 30]
RISK_LEVELS = [0.5, 1.0, 1.5, 2.0]


# --------------------------------------------------
# DISPLAY HELPERS
# --------------------------------------------------

def show_table(title, frame):
    st.subheader(title)
    if frame is None or frame.empty:
        st.info("No data available.")
        return
    st.dataframe(frame, use_container_width=True, hide_index=True)
    with st.expander("Copy table as text"):
        st.code(frame.to_string(index=False), language=None)


def pf_text(value):
    if not np.isfinite(value):
        return "∞"
    return f"{value:.2f}"


def safe_float(value):
    try:
        x = float(value)
        return x if np.isfinite(x) else 0.0
    except Exception:
        return 0.0


# --------------------------------------------------
# 11.16 TRADE DIAGNOSTICS
# --------------------------------------------------

def trade_diagnostics(trades, group_columns):
    """
    Descriptive analysis of completed historical trades.
    Consecutive losses are counted chronologically within each group.
    """
    columns = list(group_columns)
    summary_columns = columns + [
        "Closed Trades", "Winning Trades", "Losing Trades",
        "Average Winning Trade ₹", "Average Losing Trade ₹",
        "Largest Win ₹", "Largest Loss ₹",
        "Max Consecutive Losing Trades"
    ]
    exit_columns = columns + [
        "Exit Reason", "Trades", "Winning Trades",
        "Win Rate %", "Net P&L ₹", "Average P&L ₹"
    ]
    monthly_columns = columns + [
        "Month", "Closed Trades", "Winning Trades",
        "Monthly Win Rate %", "Net P&L ₹"
    ]

    if trades is None or trades.empty:
        return (
            pd.DataFrame(columns=summary_columns),
            pd.DataFrame(columns=exit_columns),
            pd.DataFrame(columns=monthly_columns)
        )

    t = trades.copy()
    t["Net P&L"] = pd.to_numeric(t["Net P&L"], errors="coerce").fillna(0)
    t["Exit Date"] = pd.to_datetime(t["Exit Date"], errors="coerce")
    t["Win"] = t["Net P&L"] > 0
    t["Loss"] = t["Net P&L"] < 0

    summary_rows = []
    grouped = t.groupby(columns, dropna=False) if columns else [((), t)]

    for key, part in grouped:
        if not isinstance(key, tuple):
            key = (key,)
        part = part.sort_values(
            ["Exit Date", "Entry Date"] if "Entry Date" in part.columns else ["Exit Date"]
        )
        wins = part.loc[part["Net P&L"] > 0, "Net P&L"]
        losses = part.loc[part["Net P&L"] < 0, "Net P&L"]

        max_streak = 0
        streak = 0
        for pnl in part["Net P&L"]:
            if pnl < 0:
                streak += 1
                max_streak = max(max_streak, streak)
            else:
                streak = 0

        row = dict(zip(columns, key))
        row.update({
            "Closed Trades": int(len(part)),
            "Winning Trades": int((part["Net P&L"] > 0).sum()),
            "Losing Trades": int((part["Net P&L"] < 0).sum()),
            "Average Winning Trade ₹": float(wins.mean()) if not wins.empty else 0.0,
            "Average Losing Trade ₹": float(losses.mean()) if not losses.empty else 0.0,
            "Largest Win ₹": float(wins.max()) if not wins.empty else 0.0,
            "Largest Loss ₹": float(losses.min()) if not losses.empty else 0.0,
            "Max Consecutive Losing Trades": int(max_streak)
        })
        summary_rows.append(row)

    exit_rows = []
    exit_group_cols = columns + ["Exit Reason"]
    for key, part in t.groupby(exit_group_cols, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(exit_group_cols, key))
        row.update({
            "Trades": int(len(part)),
            "Winning Trades": int((part["Net P&L"] > 0).sum()),
            "Win Rate %": float((part["Net P&L"] > 0).mean() * 100),
            "Net P&L ₹": float(part["Net P&L"].sum()),
            "Average P&L ₹": float(part["Net P&L"].mean())
        })
        exit_rows.append(row)

    monthly = t.dropna(subset=["Exit Date"]).copy()
    monthly["Month"] = monthly["Exit Date"].dt.to_period("M").astype(str)
    monthly_rows = []
    monthly_group_cols = columns + ["Month"]
    for key, part in monthly.groupby(monthly_group_cols, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(monthly_group_cols, key))
        row.update({
            "Closed Trades": int(len(part)),
            "Winning Trades": int((part["Net P&L"] > 0).sum()),
            "Monthly Win Rate %": float((part["Net P&L"] > 0).mean() * 100),
            "Net P&L ₹": float(part["Net P&L"].sum())
        })
        monthly_rows.append(row)

    summary = pd.DataFrame(summary_rows, columns=summary_columns)
    exits = pd.DataFrame(exit_rows, columns=exit_columns)
    months = pd.DataFrame(monthly_rows, columns=monthly_columns)

    for frame in (summary, exits, months):
        numeric = frame.select_dtypes(include="number").columns
        frame[numeric] = frame[numeric].round(2)

    return summary, exits, months


# --------------------------------------------------
# INDICATORS
# --------------------------------------------------

def indicators(raw):
    d = raw.copy()
    for n in (20, 50, 200):
        d[f"EMA{n}"] = d.Close.ewm(span=n, adjust=False).mean()
    delta = d.Close.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    avg_up = up.ewm(alpha=1 / 14, adjust=False).mean()
    avg_down = down.ewm(alpha=1 / 14, adjust=False).mean().replace(0, np.nan)
    rs = avg_up / avg_down
    d["RSI"] = 100 - 100 / (1 + rs)
    tr = pd.concat([
        d.High - d.Low,
        (d.High - d.Close.shift()).abs(),
        (d.Low - d.Close.shift()).abs()
    ], axis=1).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    d["VolumeRatio"] = d.Volume / d.Volume.rolling(20).mean().replace(0, np.nan)
    d["EMA50_Rising"] = d.EMA50 > d.EMA50.shift(5)
    return d.replace([np.inf, -np.inf], np.nan).dropna()


# --------------------------------------------------
# DATA
# --------------------------------------------------

@st.cache_data(ttl=3600)
def load_data(symbol, period):
    d = yf.download(symbol, period=period, interval="1d", auto_adjust=True, progress=False)
    if d is None or d.empty:
        return pd.DataFrame()
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    cols = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in d.columns for c in cols):
        return pd.DataFrame()
    d = d[cols].apply(pd.to_numeric, errors="coerce").dropna()
    if len(d) <= 220:
        return pd.DataFrame()
    return indicators(d)


# --------------------------------------------------
# SIGNALS
# --------------------------------------------------

def make_signals(d, strategy):
    below = d.Close < d.EMA20
    two_below = below & below.shift(1).fillna(False)
    trend = (
        (d.Close > d.EMA200) & (d.Close > d.EMA50)
        & (d.EMA20 > d.EMA50) & (d.EMA50 > d.EMA200)
        & d.EMA50_Rising & d.RSI.between(52, 67)
        & (d.VolumeRatio >= 0.9)
    )
    if strategy == "OLD":
        buy = (
            (d.Close > d.EMA200) & (d.EMA20 > d.EMA50)
            & (d.EMA50 > d.EMA200) & d.RSI.between(50, 68)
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


# --------------------------------------------------
# TRADE STATISTICS
# --------------------------------------------------

def trade_stats(trades):
    t = pd.DataFrame(trades)
    if t.empty:
        return t, 0, 0.0, 0.0
    wins = t[t["Net P&L"] > 0]
    losses = t[t["Net P&L"] < 0]
    gp = float(wins["Net P&L"].sum()) if not wins.empty else 0.0
    gl = abs(float(losses["Net P&L"].sum())) if not losses.empty else 0.0
    if gl > 0:
        pf = gp / gl
    elif gp > 0:
        pf = float("inf")
    else:
        pf = 0.0
    return t, len(t), len(wins) / len(t) * 100, pf


# --------------------------------------------------
# YEARLY REPORT
# --------------------------------------------------

def yearly_table(equity, starting_capital):
    if equity.empty:
        return pd.DataFrame(columns=["Year", "Return %"])
    annual = equity["Equity"].resample("YE").last()
    returns = annual.pct_change() * 100
    if len(returns):
        returns.iloc[0] = (annual.iloc[0] / starting_capital - 1) * 100
    return pd.DataFrame({"Year": annual.index.year.astype(int), "Return %": returns.values})


# --------------------------------------------------
# MONTHLY REPORT
# --------------------------------------------------

def monthly_table(result, starting_capital):
    equity = result["Equity"]
    if equity.empty:
        return pd.DataFrame()
    month_end = equity.resample("ME").last()
    previous = month_end["Equity"].shift(1)
    previous.iloc[0] = starting_capital
    month_end["Starting Capital ₹"] = previous
    month_end["Ending Capital ₹"] = month_end["Equity"]
    month_end["Net P&L ₹"] = month_end["Ending Capital ₹"] - month_end["Starting Capital ₹"]
    month_end["Return %"] = month_end["Net P&L ₹"] / month_end["Starting Capital ₹"].replace(0, np.nan) * 100
    month_end["Open Positions"] = month_end["Open Positions"].fillna(0)
    trades = result["Trades DF"].copy()
    if not trades.empty:
        trades["Exit Date"] = pd.to_datetime(trades["Exit Date"])
        trades["Month"] = trades["Exit Date"].dt.to_period("M")
        trades["Win"] = trades["Net P&L"] > 0
        grouped = trades.groupby("Month").agg(
            Closed_Trades=("Net P&L", "count"),
            Winning_Trades=("Win", "sum"),
            Trade_Net_PnL=("Net P&L", "sum")
        )
        grouped["Monthly Win Rate %"] = grouped["Winning_Trades"] / grouped["Closed_Trades"] * 100
        month_end["Month"] = month_end.index.to_period("M")
        month_end = month_end.join(grouped, on="Month")
        month_end.drop(columns=["Month"], inplace=True)
    else:
        month_end["Closed_Trades"] = 0
        month_end["Winning_Trades"] = 0
        month_end["Trade_Net_PnL"] = 0.0
        month_end["Monthly Win Rate %"] = 0.0
    month_end = month_end.reset_index()
    month_end.rename(columns={"Date": "Month End"}, inplace=True)
    month_end["Month"] = pd.to_datetime(month_end["Month End"]).dt.strftime("%Y-%m")
    return month_end[
        ["Month", "Starting Capital ₹", "Ending Capital ₹", "Net P&L ₹",
         "Return %", "Closed_Trades", "Winning_Trades",
         "Monthly Win Rate %", "Open Positions"]
    ].rename(columns={"Closed_Trades": "Closed Trades", "Winning_Trades": "Winning Trades"}).round(2)


# --------------------------------------------------
# PORTFOLIO ENGINE
# --------------------------------------------------

def run_portfolio(data_map, strategy, starting_capital, risk_pct, allocation_pct, bps):
    usable = {k: v for k, v in data_map.items() if v is not None and not v.empty}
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
        trades.append({
            "Stock": stock, "Entry Date": p["entry_date"], "Exit Date": date,
            "Entry Price": round(p["entry"], 2), "Exit Price": round(price, 2),
            "Quantity": qty, "Allocation ₹": round(p["entry"] * qty, 2),
            "Planned Risk ₹": round(p["planned_risk"], 2),
            "Gross P&L": round(gross, 2), "Entry Fee ₹": round(p["entry_fee"], 2),
            "Exit Fee ₹": round(exit_fee, 2), "Net P&L": round(net, 2),
            "Return %": round(net / max(p["entry"] * qty, 1) * 100, 2),
            "Exit Reason": reason, "Strategy": strategy
        })

    for date in calendars:
        todays = {}
        for stock in stock_order:
            df = signals[stock]["data"]
            if date in df.index:
                todays[stock] = df.index.get_loc(date)

        # EXITS
        for stock in stock_order:
            if stock not in positions or stock not in todays:
                continue
            i = todays[stock]
            if i == 0:
                continue
            df = signals[stock]["data"]
            row = df.iloc[i]
            prev = df.iloc[i - 1]
            op, hi, lo, atr = float(row.Open), float(row.High), float(row.Low), float(prev.ATR)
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

        # ENTRIES
        for stock in stock_order:
            if stock in positions or stock not in todays:
                continue
            i = todays[stock]
            if i == 0:
                continue
            df = signals[stock]["data"]
            if not bool(signals[stock]["buy"].iloc[i - 1]):
                continue
            prev_atr, op = float(df.ATR.iloc[i - 1]), float(df.Open.iloc[i])
            if not np.isfinite(prev_atr) or prev_atr <= 0 or op <= 0:
                continue
            marked_equity = cash
            for held, pos in positions.items():
                held_df = signals[held]["data"]
                if date in held_df.index:
                    marked_equity += pos["qty"] * float(held_df.loc[date, "Close"])
            risk_cash = max(0.0, marked_equity * risk_pct / 100)
            allocation_cash = max(0.0, marked_equity * allocation_pct / 100)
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
                "qty": qty, "entry": op, "entry_fee": entry_fee,
                "entry_date": date, "stop": op - stop_distance,
                "target": op + 2 * stop_distance if not trailing_mode else float("inf"),
                "highclose": op, "planned_risk": qty * stop_distance
            }
            # ENTRY DAY: STOP-FIRST ASSUMPTION
            row = df.iloc[i]
            lo, hi = float(row.Low), float(row.High)
            p = positions.get(stock)
            if p is not None:
                if lo <= p["stop"]:
                    close_position(stock, date, min(op, p["stop"]), "ENTRY-DAY STOP")
                elif not trailing_mode and hi >= p["target"]:
                    close_position(stock, date, max(op, p["target"]), "ENTRY-DAY TARGET")

        # DAILY EQUITY
        marked = cash
        for stock, p in positions.items():
            df = signals[stock]["data"]
            if date in df.index:
                marked += p["qty"] * float(df.loc[date, "Close"])
            else:
                prior = df[df.index < date]
                if not prior.empty:
                    marked += p["qty"] * float(prior.Close.iloc[-1])
        equity_rows.append((date, marked, len(positions)))

    # FINAL LIQUIDATION
    final_date = calendars[-1]
    for stock in list(positions.keys()):
        df = signals[stock]["data"]
        available = df[df.index <= final_date]
        if not available.empty:
            close_position(stock, final_date, float(available.Close.iloc[-1]), "END OF DATA")
    if equity_rows:
        equity_rows[-1] = (final_date, cash, 0)
    equity = pd.DataFrame(equity_rows, columns=["Date", "Equity", "Open Positions"])
    equity = equity.drop_duplicates("Date", keep="last").set_index("Date").sort_index()
    trade_df, count, win_rate, pf = trade_stats(trades)
    drawdown = (equity.Equity / equity.Equity.cummax() - 1).min() * 100
    final_equity = float(equity.Equity.iloc[-1])
    yearly = yearly_table(equity, starting_capital)
    return {
        "Final Capital ₹": final_equity,
        "Return %": (final_equity / starting_capital - 1) * 100,
        "Trades": count, "Win Rate %": win_rate, "Profit Factor": pf,
        "Max Drawdown %": float(drawdown),
        "Positive Years": int((yearly["Return %"] > 0).sum()) if not yearly.empty else 0,
        "Total Years": len(yearly), "Yearly": yearly,
        "Equity": equity, "Trades DF": trade_df
    }


# --------------------------------------------------
# QUALITY SCORE
# --------------------------------------------------

def quality_score(result):
    if result is None or result["Total Years"] <= 0:
        return 0.0
    positive_ratio = result["Positive Years"] / result["Total Years"]
    pf = result["Profit Factor"]
    pf_score = 1.0 if not np.isfinite(pf) else min(max(pf, 0), 2) / 2
    dd_score = max(0, 1 - abs(result["Max Drawdown %"]) / 25)
    return_score = min(max(result["Return %"], 0), 50) / 50
    return round(positive_ratio * 40 + pf_score * 30 + dd_score * 20 + return_score * 10, 2)


def result_row(stock, strategy, result, cost):
    return {
        "Stock": stock, "Strategy": strategy, "Cost BPS/side": cost,
        "Final Capital ₹": round(result["Final Capital ₹"], 2),
        "Return %": round(result["Return %"], 2), "Trades": result["Trades"],
        "Win Rate %": round(result["Win Rate %"], 2),
        "Profit Factor": pf_text(result["Profit Factor"]),
        "Max Drawdown %": round(result["Max Drawdown %"], 2),
        "Positive Years": f'{result["Positive Years"]}/{result["Total Years"]}',
        "Quality Score": quality_score(result)
    }


# --------------------------------------------------
# FINAL RESEARCH VERDICT
# --------------------------------------------------

def final_research_verdict(state):
    summary = state["portfolio_summary"]
    if summary.empty:
        return pd.DataFrame([{"Finding": "Insufficient data", "Details": "Portfolio results are unavailable."}])
    rows = []
    for _, row in summary.iterrows():
        strategy = row["Strategy"]
        result = state["portfolio_results"].get(strategy)
        if result is None:
            continue
        positive_years, total_years = result["Positive Years"], result["Total Years"]
        pf, ret, dd = result["Profit Factor"], result["Return %"], result["Max Drawdown %"]
        if ret > 0 and positive_years >= max(1, int(np.ceil(total_years * 0.6))) and pf >= 1.2:
            assessment = "Stronger historical profile"
        elif ret > 0 and pf > 1:
            assessment = "Mixed positive historical profile"
        else:
            assessment = "Weak or inconsistent historical profile"
        rows.append({
            "Strategy": strategy, "Assessment": assessment,
            "Return %": round(ret, 2), "Profit Factor": pf_text(pf),
            "Max Drawdown %": round(dd, 2),
            "Positive Years": f"{positive_years}/{total_years}",
            "Trades": result["Trades"]
        })
    verdict = pd.DataFrame(rows)
    if not verdict.empty:
        verdict = verdict.sort_values(["Assessment", "Return %"], ascending=[True, False]).reset_index(drop=True)
    return verdict


# --------------------------------------------------
# ZIP EXPORT
# --------------------------------------------------

def create_research_zip(state):
    memory_file = io.BytesIO()
    with zipfile.ZipFile(memory_file, "w", zipfile.ZIP_DEFLATED) as archive:
        def add_csv(name, frame):
            if frame is not None and not frame.empty:
                archive.writestr(name, frame.to_csv(index=False).encode("utf-8"))

        csv_items = [
            ("individual_summary", "individual_summary"),
            ("individual_yearly", "individual_yearly"),
            ("individual_costs", "individual_costs"),
            ("individual_trades", "individual_trades"),
            ("individual_trade_diagnostics", "individual_trade_diagnostics"),
            ("individual_exit_analysis", "individual_exit_analysis"),
            ("individual_monthly_trade_analysis", "individual_monthly_trade_analysis"),
            ("selected_portfolios", "selected_portfolios"),
            ("portfolio_summary", "portfolio_summary"),
            ("portfolio_monthly", "portfolio_monthly"),
            ("portfolio_yearly", "portfolio_yearly"),
            ("portfolio_trade_diagnostics", "portfolio_trade_diagnostics"),
            ("portfolio_exit_analysis", "portfolio_exit_analysis"),
            ("portfolio_monthly_trade_analysis", "portfolio_monthly_trade_analysis"),
            ("risk_comparison", "risk_comparison"),
            ("portfolio_costs", "portfolio_costs"),
            ("portfolio_trades", "portfolio_trades"),
            ("final_verdict", "final_verdict")
        ]
        for key, state_key in csv_items:
            add_csv(f"11_16_{key}.csv", state.get(state_key))

        for strategy, ranking in state["rankings"].items():
            add_csv(f"11_16_{strategy.lower()}_ranking.csv", ranking)

        settings_text = "KJ AI Trader 11.16 Research Settings\n\n" + pd.Series(state["settings"]).to_string()
        archive.writestr("11_16_research_settings.txt", settings_text)
        if state["errors"]:
            archive.writestr("11_16_data_warnings.txt", pd.Series(state["errors"]).to_string())
        archive.writestr(
            "IMPORTANT_README.txt",
            "KJ AI Trader 11.16\nHistorical virtual simulation only.\n"
            "No broker connection or live orders.\n"
            "Historical results do not predict future performance.\n"
            "Results depend on data quality and simulation assumptions.\n"
        )
    memory_file.seek(0)
    return memory_file.getvalue()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.header("11.16 Research Settings")
period_label = st.sidebar.selectbox("Historical period", list(PERIODS), index=3)
capital = st.sidebar.number_input("Starting virtual capital (₹)", 10000, 10000000, 100000, 10000)
risk = st.sidebar.slider("Selected risk budget per trade (%)", 0.25, 3.0, 1.0, 0.25)
allocation = st.sidebar.slider("Maximum allocation per stock (%)", 5, 50, 20, 5)
base_cost = st.sidebar.number_input("Transaction cost per side (BPS)", 0, 100, 10, 1)
run = st.sidebar.button("RUN 11.16 FULL RESEARCH", type="primary", use_container_width=True)
st.sidebar.caption("Historical virtual simulation only. No live orders.")
st.info(
    "11.16 adds average win/loss, largest win/loss, losing streak, "
    "exit-reason and monthly closed-trade diagnostics. Strategy rules are unchanged."
)


# --------------------------------------------------
# MAIN RESEARCH
# --------------------------------------------------

if run:
    data_map = {}
    errors = {}
    progress = st.progress(0)
    status = st.empty()

    for n, (stock, symbol) in enumerate(STOCKS.items(), 1):
        status.write(f"Loading {stock}...")
        try:
            frame = load_data(symbol, PERIODS[period_label])
            if frame.empty:
                errors[stock] = "Data unavailable or insufficient history."
            else:
                data_map[stock] = frame
        except Exception as exc:
            errors[stock] = str(exc)[:180]
        progress.progress(n / len(STOCKS))

    if not data_map:
        st.error("No stock data could be loaded. Try again later.")
    else:
        individual_results = {}
        individual_summary, individual_yearly = [], []
        individual_costs, individual_trades = [], []
        status.write("Running individual stock tests...")

        for stock, frame in data_map.items():
            for strategy in STRATEGIES:
                base_result = run_portfolio({stock: frame}, strategy, capital, risk, allocation, base_cost)
                individual_results[(stock, strategy)] = base_result
                if base_result is not None:
                    individual_summary.append(result_row(stock, strategy, base_result, base_cost))
                    for _, item in base_result["Yearly"].iterrows():
                        individual_yearly.append({
                            "Stock": stock, "Strategy": strategy,
                            "Year": int(item.Year), "Return %": round(item["Return %"], 2)
                        })
                    if not base_result["Trades DF"].empty:
                        individual_trades.extend(base_result["Trades DF"].to_dict("records"))
                for cost_bps in COSTS:
                    cost_result = run_portfolio({stock: frame}, strategy, capital, risk, allocation, cost_bps)
                    if cost_result is not None:
                        individual_costs.append(result_row(stock, strategy, cost_result, cost_bps))

        individual_summary = pd.DataFrame(individual_summary)
        individual_yearly = pd.DataFrame(individual_yearly)
        individual_costs = pd.DataFrame(individual_costs)
        individual_trades = pd.DataFrame(individual_trades)

        rankings = {}
        for strategy in STRATEGIES:
            rows = []
            for stock in data_map:
                result = individual_results.get((stock, strategy))
                if result is None:
                    continue
                rows.append({
                    "Stock": stock, "Return %": round(result["Return %"], 2),
                    "Profit Factor": pf_text(result["Profit Factor"]),
                    "Max Drawdown %": round(result["Max Drawdown %"], 2),
                    "Win Rate %": round(result["Win Rate %"], 2), "Trades": result["Trades"],
                    "Positive Years": f'{result["Positive Years"]}/{result["Total Years"]}',
                    "Quality Score": quality_score(result)
                })
            ranking = pd.DataFrame(rows)
            if not ranking.empty:
                ranking = ranking.sort_values("Quality Score", ascending=False).reset_index(drop=True)
                ranking.insert(0, "Rank", range(1, len(ranking) + 1))
            rankings[strategy] = ranking

        portfolio_results = {}
        portfolio_summary, portfolio_yearly, portfolio_monthly = [], [], []
        portfolio_costs, portfolio_trades = [], []
        status.write("Running shared-capital portfolio tests...")

        for strategy in STRATEGIES:
            base = run_portfolio(data_map, strategy, capital, risk, allocation, base_cost)
            portfolio_results[strategy] = base
            if base is None:
                continue
            portfolio_summary.append({
                "Strategy": strategy, "Final Capital ₹": round(base["Final Capital ₹"], 2),
                "Return %": round(base["Return %"], 2), "Trades": base["Trades"],
                "Win Rate %": round(base["Win Rate %"], 2),
                "Profit Factor": pf_text(base["Profit Factor"]),
                "Max Drawdown %": round(base["Max Drawdown %"], 2),
                "Positive Years": f'{base["Positive Years"]}/{base["Total Years"]}'
            })
            for _, item in base["Yearly"].iterrows():
                portfolio_yearly.append({
                    "Strategy": strategy, "Year": int(item.Year),
                    "Return %": round(item["Return %"], 2)
                })
            monthly = monthly_table(base, capital)
            if not monthly.empty:
                monthly.insert(0, "Strategy", strategy)
                portfolio_monthly.extend(monthly.to_dict("records"))
            if not base["Trades DF"].empty:
                portfolio_trades.extend(base["Trades DF"].to_dict("records"))
            for cost_bps in COSTS:
                cost_result = run_portfolio(data_map, strategy, capital, risk, allocation, cost_bps)
                if cost_result is not None:
                    portfolio_costs.append({
                        "Strategy": strategy, "Cost BPS/side": cost_bps,
                        "Final Capital ₹": round(cost_result["Final Capital ₹"], 2),
                        "Return %": round(cost_result["Return %"], 2),
                        "Profit Factor": pf_text(cost_result["Profit Factor"]),
                        "Max Drawdown %": round(cost_result["Max Drawdown %"], 2),
                        "Trades": cost_result["Trades"]
                    })

        portfolio_summary = pd.DataFrame(portfolio_summary)
        portfolio_yearly = pd.DataFrame(portfolio_yearly)
        portfolio_monthly = pd.DataFrame(portfolio_monthly)
        portfolio_costs = pd.DataFrame(portfolio_costs)
        portfolio_trades = pd.DataFrame(portfolio_trades)

        selected_portfolios = []
        for strategy in STRATEGIES:
            ranking = rankings[strategy]
            if ranking.empty:
                continue
            ranked_stocks = ranking["Stock"].tolist()
            for count in (2, 3, 4):
                chosen = ranked_stocks[:count]
                if len(chosen) < 2:
                    continue
                subset = {stock: data_map[stock] for stock in chosen}
                result = run_portfolio(subset, strategy, capital, risk, allocation, base_cost)
                if result is not None:
                    selected_portfolios.append({
                        "Strategy": strategy, "Stock Count": len(chosen),
                        "Selected Stocks": ", ".join(chosen),
                        "Final Capital ₹": round(result["Final Capital ₹"], 2),
                        "Return %": round(result["Return %"], 2), "Trades": result["Trades"],
                        "Win Rate %": round(result["Win Rate %"], 2),
                        "Profit Factor": pf_text(result["Profit Factor"]),
                        "Max Drawdown %": round(result["Max Drawdown %"], 2),
                        "Positive Years": f'{result["Positive Years"]}/{result["Total Years"]}'
                    })
        selected_portfolios = pd.DataFrame(selected_portfolios)

        risk_comparison = []
        status.write("Testing different risk levels...")
        for test_risk in RISK_LEVELS:
            for strategy in STRATEGIES:
                result = run_portfolio(data_map, strategy, capital, test_risk, allocation, base_cost)
                if result is not None:
                    risk_comparison.append({
                        "Risk Budget %": test_risk, "Strategy": strategy,
                        "Final Capital ₹": round(result["Final Capital ₹"], 2),
                        "Return %": round(result["Return %"], 2), "Trades": result["Trades"],
                        "Win Rate %": round(result["Win Rate %"], 2),
                        "Profit Factor": pf_text(result["Profit Factor"]),
                        "Max Drawdown %": round(result["Max Drawdown %"], 2),
                        "Positive Years": f'{result["Positive Years"]}/{result["Total Years"]}'
                    })
        risk_comparison = pd.DataFrame(risk_comparison)

        # NEW 11.16 DIAGNOSTIC TABLES
        individual_trade_diagnostics, individual_exit_analysis, individual_monthly_trade_analysis = trade_diagnostics(
            individual_trades, ["Stock", "Strategy"]
        )
        portfolio_trade_diagnostics, portfolio_exit_analysis, portfolio_monthly_trade_analysis = trade_diagnostics(
            portfolio_trades, ["Strategy"]
        )

        state = {
            "settings": {
                "Version": "11.16", "Period": period_label,
                "Starting capital ₹": capital, "Selected risk %": risk,
                "Maximum allocation %": allocation,
                "Transaction cost BPS/side": base_cost,
                "Loaded stocks": ", ".join(data_map.keys())
            },
            "errors": errors,
            "individual_summary": individual_summary,
            "individual_yearly": individual_yearly,
            "individual_costs": individual_costs,
            "individual_trades": individual_trades,
            "individual_trade_diagnostics": individual_trade_diagnostics,
            "individual_exit_analysis": individual_exit_analysis,
            "individual_monthly_trade_analysis": individual_monthly_trade_analysis,
            "rankings": rankings, "portfolio_results": portfolio_results,
            "portfolio_summary": portfolio_summary,
            "portfolio_yearly": portfolio_yearly,
            "portfolio_monthly": portfolio_monthly,
            "portfolio_costs": portfolio_costs,
            "portfolio_trades": portfolio_trades,
            "portfolio_trade_diagnostics": portfolio_trade_diagnostics,
            "portfolio_exit_analysis": portfolio_exit_analysis,
            "portfolio_monthly_trade_analysis": portfolio_monthly_trade_analysis,
            "selected_portfolios": selected_portfolios,
            "risk_comparison": risk_comparison
        }
        state["final_verdict"] = final_research_verdict(state)
        st.session_state["r1116"] = state
        progress.progress(1.0)
        status.success("11.16 FULL RESEARCH COMPLETED.")


# --------------------------------------------------
# RESULTS
# --------------------------------------------------

state = st.session_state.get("r1116")
if state:
    st.divider()
    st.header("1. Research Settings")
    st.json(state["settings"])

    st.header("2. Individual Stock Results")
    show_table("OLD vs NEW vs HYBRID", state["individual_summary"])

    st.header("3. Automatic Stock Quality Ranking")
    st.caption("Research heuristic only: Positive years 40%, PF 30%, Drawdown 20%, Return 10%. Not a prediction.")
    for strategy in STRATEGIES:
        show_table(f"{strategy} — Stock Quality Ranking", state["rankings"][strategy])

    st.header("4. Individual Stock Yearly Consistency")
    show_table("Annual stock returns", state["individual_yearly"])

    st.header("5. Individual Stock Cost Stress Test")
    show_table("10 / 20 / 30 BPS per side", state["individual_costs"])

    st.header("6. Top 2 / Top 3 / Top 4 Portfolios")
    show_table("Selected stock portfolio comparison", state["selected_portfolios"])

    st.header("7. Shared-Capital Portfolio Results")
    show_table("All available stocks", state["portfolio_summary"])

    st.header("8. Portfolio Year-by-Year Returns")
    show_table("Annual portfolio returns", state["portfolio_yearly"])

    st.header("9. Monthly Paper Simulation — Historical Replay")
    st.warning(
        "This is a historical monthly replay, not an automatically persisted live paper-trading account. "
        "Monthly ending equity includes open-position market value. Closed-trade statistics count trades by their exit month."
    )
    show_table("Monthly starting capital, ending capital, P&L and trades", state["portfolio_monthly"])

    st.header("10. Monthly Performance Charts")
    for strategy in STRATEGIES:
        monthly = state["portfolio_monthly"]
        if monthly.empty:
            continue
        part = monthly[monthly["Strategy"] == strategy]
        if part.empty:
            continue
        chart = go.Figure()
        chart.add_trace(go.Bar(x=part["Month"], y=part["Net P&L ₹"], name="Monthly Net P&L"))
        chart.update_layout(title=f"{strategy} — Monthly Net P&L", xaxis_title="Month", yaxis_title="Net P&L (₹)", height=350)
        st.plotly_chart(chart, use_container_width=True)

    st.header("11. Risk Level Comparison")
    st.caption(
        "The risk budget is calculated against total marked portfolio equity for each new position. "
        "The allocation cap is a separate limit on each stock. Actual planned risk can be lower when "
        "the allocation or available cash limit binds."
    )
    show_table("0.5% / 1% / 1.5% / 2% risk comparison", state["risk_comparison"])

    st.header("12. Portfolio Transaction Cost Sensitivity")
    show_table("Portfolio cost stress test", state["portfolio_costs"])

    st.header("13. Portfolio Equity Curves")
    for strategy in STRATEGIES:
        result = state["portfolio_results"].get(strategy)
        if result is None:
            continue
        st.subheader(f"{strategy} Portfolio")
        cols = st.columns(4)
        cols[0].metric("Total Return", f'{result["Return %"]:.2f}%')
        cols[1].metric("Profit Factor", pf_text(result["Profit Factor"]))
        cols[2].metric("Max Drawdown", f'{result["Max Drawdown %"]:.2f}%')
        cols[3].metric("Positive Years", f'{result["Positive Years"]}/{result["Total Years"]}')
        chart = go.Figure()
        chart.add_trace(go.Scatter(x=result["Equity"].index, y=result["Equity"]["Equity"], mode="lines", name=strategy))
        chart.add_hline(y=state["settings"]["Starting capital ₹"], line_dash="dash", annotation_text="Starting Capital")
        chart.update_layout(title=f"{strategy} — Equity Curve", yaxis_title="Portfolio Equity (₹)", height=350)
        st.plotly_chart(chart, use_container_width=True)

    st.header("14. 11.16 Trade Diagnostics")
    st.caption(
        "Average/maximum wins and losses are calculated from completed trades after simulated transaction costs. "
        "A losing streak counts consecutive losing closed trades in exit-date order; breakeven or winning trades reset it."
    )
    show_table("Individual stock — average win/loss and losing streak", state["individual_trade_diagnostics"])
    show_table("Portfolio — average win/loss and losing streak", state["portfolio_trade_diagnostics"])
    show_table("Individual stock — exit reason analysis", state["individual_exit_analysis"])
    show_table("Portfolio — exit reason analysis", state["portfolio_exit_analysis"])
    show_table("Individual stock — monthly closed-trade analysis", state["individual_monthly_trade_analysis"])
    show_table("Portfolio — monthly closed-trade analysis", state["portfolio_monthly_trade_analysis"])

    st.header("15. Complete Trade History")
    show_table("All portfolio trades", state["portfolio_trades"])
    show_table("All individual stock trades", state["individual_trades"])

    st.header("16. Final Research Verdict")
    st.caption("This assessment summarizes historical backtest results only. It does not identify a guaranteed profitable strategy.")
    show_table("Strategy-level historical assessment", state["final_verdict"])

    st.header("17. Download Reports")
    downloads = [
        ("Individual Summary", state["individual_summary"], "11_16_individual_summary.csv"),
        ("Individual Yearly Returns", state["individual_yearly"], "11_16_individual_yearly.csv"),
        ("Individual Cost Test", state["individual_costs"], "11_16_individual_costs.csv"),
        ("Selected Portfolios", state["selected_portfolios"], "11_16_selected_portfolios.csv"),
        ("Portfolio Summary", state["portfolio_summary"], "11_16_portfolio_summary.csv"),
        ("Portfolio Monthly Report", state["portfolio_monthly"], "11_16_monthly_report.csv"),
        ("Portfolio Yearly Returns", state["portfolio_yearly"], "11_16_portfolio_yearly.csv"),
        ("Risk Comparison", state["risk_comparison"], "11_16_risk_comparison.csv"),
        ("Portfolio Cost Test", state["portfolio_costs"], "11_16_portfolio_costs.csv"),
        ("Portfolio Trades", state["portfolio_trades"], "11_16_portfolio_trades.csv"),
        ("Individual Trades", state["individual_trades"], "11_16_individual_trades.csv"),
        ("Individual Trade Diagnostics", state["individual_trade_diagnostics"], "11_16_individual_trade_diagnostics.csv"),
        ("Portfolio Trade Diagnostics", state["portfolio_trade_diagnostics"], "11_16_portfolio_trade_diagnostics.csv"),
        ("Individual Exit Analysis", state["individual_exit_analysis"], "11_16_individual_exit_analysis.csv"),
        ("Portfolio Exit Analysis", state["portfolio_exit_analysis"], "11_16_portfolio_exit_analysis.csv"),
        ("Individual Monthly Trade Analysis", state["individual_monthly_trade_analysis"], "11_16_individual_monthly_trade_analysis.csv"),
        ("Portfolio Monthly Trade Analysis", state["portfolio_monthly_trade_analysis"], "11_16_portfolio_monthly_trade_analysis.csv"),
        ("Final Verdict", state["final_verdict"], "11_16_final_verdict.csv")
    ]
    for label, frame, filename in downloads:
        st.download_button(
            f"Download {label}", data=frame.to_csv(index=False).encode("utf-8"),
            file_name=filename, mime="text/csv", use_container_width=True
        )
    st.download_button(
        "📦 DOWNLOAD ALL REPORTS — 11.16 ZIP",
        data=create_research_zip(state),
        file_name="KJ_AI_Trader_11_16_Complete_Research.zip",
        mime="application/zip", type="primary", use_container_width=True
    )
    if state["errors"]:
        st.header("Data Warnings")
        for stock, message in state["errors"].items():
            st.warning(f"{stock}: {message}")
else:
    st.info("Choose settings and press RUN 11.16 FULL RESEARCH.")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()
st.caption(
    "KJ AI Trader 11.16 — Educational historical simulation only. "
    "No broker connection, live orders or real-money trading. "
    "Signals use the previous completed daily bar and entries use "
    "the next available open. Stop-first assumptions apply when "
    "daily OHLC touches both stop and target. Costs are fixed BPS "
    "per side. Slippage, taxes, liquidity, corporate actions, data "
    "errors and actual execution can differ. Historical results "
    "do not predict future performance."
)
