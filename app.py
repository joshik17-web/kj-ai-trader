
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from itertools import combinations

st.set_page_config(
    page_title="KJ AI Trader 11.13",
    page_icon="📈",
    layout="wide"
)

st.title("📈 KJ AI Trader 11.13")
st.caption(
    "Stock Quality Analyzer | Historical Research Only | "
    "Virtual Capital | No Broker Connection"
)

STOCKS = {
    "RELIANCE": "RELIANCE.NS",
    "SBI": "SBIN.NS",
    "BHARTI AIRTEL": "BHARTIARTL.NS",
    "SUN PHARMA": "SUNPHARMA.NS",
}

PERIODS = {
    "1 Year": "1y",
    "2 Years": "2y",
    "5 Years": "5y",
    "10 Years": "10y",
}

STRATEGIES = ["OLD", "NEW", "HYBRID"]
COSTS = [10, 20, 30]


# --------------------------------------------------
# DISPLAY HELPERS
# --------------------------------------------------

def copy_table(title, frame):
    st.subheader(title)

    if frame is None or frame.empty:
        st.info("No data available.")
        return

    st.dataframe(
        frame,
        use_container_width=True,
        hide_index=True
    )

    st.code(
        frame.to_string(index=False),
        language=None
    )


def pf_text(value):
    if not np.isfinite(value):
        return "∞"
    return f"{value:.2f}"


def safe_number(value):
    try:
        value = float(value)
        return value if np.isfinite(value) else 0.0
    except Exception:
        return 0.0


# --------------------------------------------------
# TECHNICAL INDICATORS
# --------------------------------------------------

def indicators(raw):
    d = raw.copy()

    for n in (20, 50, 200):
        d[f"EMA{n}"] = d.Close.ewm(
            span=n,
            adjust=False
        ).mean()

    delta = d.Close.diff()

    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)

    rs = (
        up.ewm(alpha=1 / 14, adjust=False).mean()
        /
        down.ewm(alpha=1 / 14, adjust=False)
        .mean().replace(0, np.nan)
    )

    d["RSI"] = 100 - 100 / (1 + rs)

    tr = pd.concat(
        [
            d.High - d.Low,
            (d.High - d.Close.shift()).abs(),
            (d.Low - d.Close.shift()).abs()
        ],
        axis=1
    ).max(axis=1)

    d["ATR"] = tr.ewm(
        alpha=1 / 14,
        adjust=False
    ).mean()

    d["VolumeRatio"] = (
        d.Volume /
        d.Volume.rolling(20).mean().replace(0, np.nan)
    )

    d["EMA50_Rising"] = d.EMA50 > d.EMA50.shift(5)

    return (
        d.replace([np.inf, -np.inf], np.nan)
        .dropna()
    )


# --------------------------------------------------
# HISTORICAL DATA
# --------------------------------------------------

@st.cache_data(ttl=3600)
def load_data(symbol, period):

    d = yf.download(
        symbol,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False
    )

    if d is None or d.empty:
        return pd.DataFrame()

    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)

    cols = ["Open", "High", "Low", "Close", "Volume"]

    if not all(c in d.columns for c in cols):
        return pd.DataFrame()

    d = d[cols].apply(
        pd.to_numeric,
        errors="coerce"
    ).dropna()

    if len(d) <= 220:
        return pd.DataFrame()

    return indicators(d)


# --------------------------------------------------
# STRATEGIES
# --------------------------------------------------

def make_signals(d, strategy):

    below = d.Close < d.EMA20

    two_below = (
        below &
        below.shift(1).fillna(False)
    )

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

        sell = (
            two_below |
            (d.RSI < 42)
        )

    else:

        buy = trend & d.RSI.notna()

        sell = (
            (d.Close < d.EMA50)
            | two_below
            | (d.RSI < 40)
        )

    return (
        buy.fillna(False),
        sell.fillna(False)
    )


# --------------------------------------------------
# TRADE STATISTICS
# --------------------------------------------------

def trade_stats(trades):

    t = pd.DataFrame(trades)

    if t.empty:
        return t, 0, 0.0, 0.0

    wins = t[t["Net P&L"] > 0]
    losses = t[t["Net P&L"] < 0]

    gp = (
        float(wins["Net P&L"].sum())
        if not wins.empty else 0.0
    )

    gl = (
        abs(float(losses["Net P&L"].sum()))
        if not losses.empty else 0.0
    )

    if gl:
        pf = gp / gl
    elif gp:
        pf = float("inf")
    else:
        pf = 0.0

    win_rate = len(wins) / len(t) * 100

    return t, len(t), win_rate, pf


# --------------------------------------------------
# YEARLY RETURNS
# --------------------------------------------------

def yearly_table(equity, starting_capital):

    if equity.empty:
        return pd.DataFrame(
            columns=["Year", "Return %"]
        )

    annual = equity["Equity"].resample("YE").last()

    returns = annual.pct_change() * 100

    if len(returns):
        returns.iloc[0] = (
            annual.iloc[0] / starting_capital - 1
        ) * 100

    return pd.DataFrame({
        "Year": annual.index.year.astype(int),
        "Return %": returns.values
    })


# --------------------------------------------------
# PORTFOLIO ENGINE
# --------------------------------------------------

def run_portfolio(
    data_map,
    strategy,
    starting_capital,
    risk_pct,
    allocation_pct,
    bps
):

    usable = {
        k: v for k, v in data_map.items()
        if not v.empty
    }

    if not usable:
        return None

    calendars = sorted(
        set().union(
            *[set(df.index) for df in usable.values()]
        )
    )

    if len(calendars) < 2:
        return None

    signals = {}

    for stock, df in usable.items():

        buy, sell = make_signals(df, strategy)

        signals[stock] = {
            "buy": buy,
            "sell": sell,
            "data": df
        }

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

        net = (
            gross
            - p["entry_fee"]
            - exit_fee
        )

        trades.append({
            "Stock": stock,
            "Entry Date": p["entry_date"],
            "Exit Date": date,
            "Entry Price": round(p["entry"], 2),
            "Exit Price": round(price, 2),
            "Quantity": qty,
            "Gross P&L": round(gross, 2),
            "Net P&L": round(net, 2),
            "Return %": round(
                net / max(p["entry"] * qty, 1) * 100,
                2
            ),
            "Exit Reason": reason,
            "Strategy": strategy
        })

    for date in calendars:

        todays = {}

        for stock in stock_order:

            df = signals[stock]["data"]

            if date in df.index:
                todays[stock] = df.index.get_loc(date)

        # EXIT PROCESSING

        for stock in stock_order:

            if stock not in positions or stock not in todays:
                continue

            i = todays[stock]

            df = signals[stock]["data"]

            if i == 0:
                continue

            row = df.iloc[i]
            prev = df.iloc[i - 1]

            op = float(row.Open)
            hi = float(row.High)
            lo = float(row.Low)

            atr = float(prev.ATR)

            exit_due = bool(
                signals[stock]["sell"].iloc[i - 1]
            )

            if exit_due:
                close_position(
                    stock,
                    date,
                    op,
                    "NEXT-OPEN SIGNAL EXIT"
                )
                continue

            p = positions[stock]

            if trailing_mode:

                p["highclose"] = max(
                    p["highclose"],
                    float(prev.Close)
                )

                p["stop"] = max(
                    p["stop"],
                    p["highclose"] - 3 * atr
                )

            px = None
            reason = None

            if op <= p["stop"]:

                px = op
                reason = "STOP GAP"

            elif lo <= p["stop"]:

                px = p["stop"]
                reason = "STOP"

            elif not trailing_mode and op >= p["target"]:

                px = op
                reason = "TARGET GAP"

            elif not trailing_mode and hi >= p["target"]:

                px = p["target"]
                reason = "TARGET"

            if px is not None:

                close_position(
                    stock,
                    date,
                    px,
                    reason
                )

        # ENTRY PROCESSING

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

            if (
                not np.isfinite(prev_atr)
                or prev_atr <= 0
                or op <= 0
            ):
                continue

            marked_equity = cash

            for held, pos in positions.items():

                held_df = signals[held]["data"]

                if date in held_df.index:

                    marked_equity += (
                        pos["qty"]
                        * float(held_df.loc[date, "Close"])
                    )

            risk_cash = max(
                0.0,
                marked_equity * risk_pct / 100
            )

            allocation_cash = max(
                0.0,
                marked_equity * allocation_pct / 100
            )

            stop_distance = (
                3 if trailing_mode else 2
            ) * prev_atr

            risk_qty = int(
                risk_cash / stop_distance
            )

            allocation_qty = int(
                allocation_cash /
                (op * (1 + fee_rate))
            )

            cash_qty = int(
                cash / (op * (1 + fee_rate))
            )

            qty = min(
                risk_qty,
                allocation_qty,
                cash_qty
            )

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
                "target": (
                    op + 2 * stop_distance
                    if not trailing_mode
                    else float("inf")
                ),
                "highclose": op
            }

            # ENTRY-DAY CHECK

            row = df.iloc[i]

            lo = float(row.Low)
            hi = float(row.High)

            p = positions.get(stock)

            if p is not None:

                if lo <= p["stop"]:

                    close_position(
                        stock,
                        date,
                        min(op, p["stop"]),
                        "ENTRY-DAY STOP"
                    )

                elif (
                    not trailing_mode
                    and hi >= p["target"]
                ):

                    close_position(
                        stock,
                        date,
                        max(op, p["target"]),
                        "ENTRY-DAY TARGET"
                    )

        # DAILY MARK TO MARKET

        marked = cash

        for stock, p in positions.items():

            df = signals[stock]["data"]

            if date in df.index:

                marked += (
                    p["qty"]
                    * float(df.loc[date, "Close"])
                )

            else:

                prior = df[df.index < date]

                if not prior.empty:

                    marked += (
                        p["qty"]
                        * float(prior.Close.iloc[-1])
                    )

        equity_rows.append((date, marked))

    # FINAL LIQUIDATION

    final_date = calendars[-1]

    for stock in list(positions.keys()):

        df = signals[stock]["data"]

        available = df[df.index <= final_date]

        if not available.empty:

            close_position(
                stock,
                final_date,
                float(available.Close.iloc[-1]),
                "END OF DATA"
            )

    if equity_rows:
        equity_rows[-1] = (final_date, cash)

    equity = pd.DataFrame(
        equity_rows,
        columns=["Date", "Equity"]
    )

    equity = (
        equity.drop_duplicates("Date", keep="last")
        .set_index("Date")
        .sort_index()
    )

    trade_df, count, win_rate, pf = trade_stats(trades)

    drawdown = (
        equity.Equity /
        equity.Equity.cummax() - 1
    ).min() * 100

    final_equity = float(equity.Equity.iloc[-1])

    yearly = yearly_table(
        equity,
        starting_capital
    )

    return {
        "Final Capital ₹": final_equity,
        "Return %": (
            final_equity / starting_capital - 1
        ) * 100,
        "Trades": count,
        "Win Rate %": win_rate,
        "Profit Factor": pf,
        "Max Drawdown %": float(drawdown),
        "Positive Years": int(
            (yearly["Return %"] > 0).sum()
        ) if not yearly.empty else 0,
        "Total Years": len(yearly),
        "Yearly": yearly,
        "Equity": equity,
        "Trades DF": trade_df
    }


# --------------------------------------------------
# STOCK QUALITY SCORE
# --------------------------------------------------

def quality_score(result):

    if result is None:
        return 0.0

    total_years = result["Total Years"]

    if total_years <= 0:
        return 0.0

    positive_ratio = (
        result["Positive Years"] / total_years
    )

    pf = result["Profit Factor"]

    if not np.isfinite(pf):
        pf_score = 1.0
    else:
        pf_score = min(max(pf, 0), 2) / 2

    dd = abs(result["Max Drawdown %"])

    dd_score = max(
        0,
        1 - dd / 25
    )

    return_score = (
        min(max(result["Return %"], 0), 50) / 50
    )

    score = (
        positive_ratio * 40
        + pf_score * 30
        + dd_score * 20
        + return_score * 10
    )

    return round(score, 2)


def result_row(stock, strategy, result, cost):

    return {
        "Stock": stock,
        "Strategy": strategy,
        "Cost BPS/side": cost,
        "Final Capital ₹": round(
            result["Final Capital ₹"], 2
        ),
        "Return %": round(
            result["Return %"], 2
        ),
        "Trades": result["Trades"],
        "Win Rate %": round(
            result["Win Rate %"], 2
        ),
        "Profit Factor": pf_text(
            result["Profit Factor"]
        ),
        "Max Drawdown %": round(
            result["Max Drawdown %"], 2
        ),
        "Positive Years": (
            f'{result["Positive Years"]}/'
            f'{result["Total Years"]}'
        ),
        "Quality Score": quality_score(result)
    }


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.header("Research Settings")

period_label = st.sidebar.selectbox(
    "Historical period",
    list(PERIODS),
    index=3
)

capital = st.sidebar.number_input(
    "Virtual portfolio starting capital (₹)",
    10000,
    10000000,
    100000,
    10000
)

risk = st.sidebar.slider(
    "Risk budget per position (%)",
    0.25,
    3.0,
    1.0,
    0.25
)

allocation = st.sidebar.slider(
    "Maximum allocation per stock (%)",
    5,
    50,
    20,
    5
)

base_cost = st.sidebar.number_input(
    "Transaction cost per side (BPS)",
    0,
    100,
    10,
    1
)

run = st.sidebar.button(
    "RUN 11.13 FULL RESEARCH",
    type="primary",
    use_container_width=True
)

st.sidebar.caption(
    "Virtual historical research only. "
    "No real-money trading."
)

st.info(
    "11.13 performs individual stock tests, "
    "automatic quality ranking, portfolio tests "
    "and transaction-cost stress testing. "
    "All portfolios use shared virtual cash."
)


# --------------------------------------------------
# MAIN RESEARCH
# --------------------------------------------------

if run:

    data_map = {}
    errors = {}

    progress = st.progress(0)
    status = st.empty()

    for n, (stock, symbol) in enumerate(
        STOCKS.items(), 1
    ):

        status.write(f"Loading {stock}...")

        try:

            frame = load_data(
                symbol,
                PERIODS[period_label]
            )

            if frame.empty:

                errors[stock] = (
                    "Yahoo Finance data unavailable "
                    "or insufficient history."
                )

            else:

                data_map[stock] = frame

        except Exception as exc:

            errors[stock] = str(exc)[:180]

        progress.progress(
            n / len(STOCKS)
        )

    if not data_map:

        st.error(
            "No stock data could be loaded. "
            "Try again later."
        )

    else:

        # INDIVIDUAL STOCK TESTS

        individual_results = {}
        individual_summary = []
        individual_yearly = []
        individual_costs = []
        individual_trades = []

        total_jobs = (
            len(data_map)
            * len(STRATEGIES)
            * (1 + len(COSTS))
        )

        completed = 0

        status.write(
            "Running individual stock quality tests..."
        )

        for stock, frame in data_map.items():

            for strategy in STRATEGIES:

                base_result = run_portfolio(
                    {stock: frame},
                    strategy,
                    capital,
                    risk,
                    allocation,
                    base_cost
                )

                individual_results[
                    (stock, strategy)
                ] = base_result

                if base_result is not None:

                    individual_summary.append(
                        result_row(
                            stock,
                            strategy,
                            base_result,
                            base_cost
                        )
                    )

                    for _, item in base_result[
                        "Yearly"
                    ].iterrows():

                        individual_yearly.append({
                            "Stock": stock,
                            "Strategy": strategy,
                            "Year": int(item.Year),
                            "Return %": round(
                                item["Return %"], 2
                            )
                        })

                    if not base_result[
                        "Trades DF"
                    ].empty:

                        for _, trade in base_result[
                            "Trades DF"
                        ].iterrows():

                            individual_trades.append(
                                trade.to_dict()
                            )

                completed += 1

                for cost_bps in COSTS:

                    cost_result = run_portfolio(
                        {stock: frame},
                        strategy,
                        capital,
                        risk,
                        allocation,
                        cost_bps
                    )

                    if cost_result is not None:

                        individual_costs.append(
                            result_row(
                                stock,
                                strategy,
                                cost_result,
                                cost_bps
                            )
                        )

                    completed += 1

                progress.progress(
                    min(completed / total_jobs, 1.0)
                )

        individual_summary = pd.DataFrame(
            individual_summary
        )

        individual_yearly = pd.DataFrame(
            individual_yearly
        )

        individual_costs = pd.DataFrame(
            individual_costs
        )

        individual_trades = pd.DataFrame(
            individual_trades
        )

        # STRATEGY-WISE AUTOMATIC RANKING

        rankings = {}

        for strategy in STRATEGIES:

            rows = []

            for stock in data_map:

                result = individual_results.get(
                    (stock, strategy)
                )

                if result is None:
                    continue

                rows.append({
                    "Stock": stock,
                    "Return %": round(
                        result["Return %"], 2
                    ),
                    "Profit Factor": pf_text(
                        result["Profit Factor"]
                    ),
                    "Max Drawdown %": round(
                        result["Max Drawdown %"], 2
                    ),
                    "Win Rate %": round(
                        result["Win Rate %"], 2
                    ),
                    "Trades": result["Trades"],
                    "Positive Years": (
                        f'{result["Positive Years"]}/'
                        f'{result["Total Years"]}'
                    ),
                    "Quality Score": quality_score(
                        result
                    )
                })

            ranking = pd.DataFrame(rows)

            if not ranking.empty:

                ranking = ranking.sort_values(
                    "Quality Score",
                    ascending=False
                ).reset_index(drop=True)

                ranking.insert(
                    0,
                    "Rank",
                    range(1, len(ranking) + 1)
                )

            rankings[strategy] = ranking

        # SHARED CAPITAL PORTFOLIO TESTS

        portfolio_results = {}
        portfolio_summary = []
        portfolio_yearly = []
        portfolio_costs = []
        portfolio_trades = []

        for strategy in STRATEGIES:

            base = run_portfolio(
                data_map,
                strategy,
                capital,
                risk,
                allocation,
                base_cost
            )

            portfolio_results[strategy] = base

            if base is None:
                continue

            portfolio_summary.append({
                "Portfolio": "All available stocks",
                "Strategy": strategy,
                "Final Capital ₹": round(
                    base["Final Capital ₹"], 2
                ),
                "Return %": round(
                    base["Return %"], 2
                ),
                "Trades": base["Trades"],
                "Win Rate %": round(
                    base["Win Rate %"], 2
                ),
                "Profit Factor": pf_text(
                    base["Profit Factor"]
                ),
                "Max Drawdown %": round(
                    base["Max Drawdown %"], 2
                ),
                "Positive Years": (
                    f'{base["Positive Years"]}/'
                    f'{base["Total Years"]}'
                )
            })

            for _, item in base["Yearly"].iterrows():

                portfolio_yearly.append({
                    "Strategy": strategy,
                    "Year": int(item.Year),
                    "Return %": round(
                        item["Return %"], 2
                    )
                })

            if not base["Trades DF"].empty:

                for _, trade in base[
                    "Trades DF"
                ].iterrows():

                    portfolio_trades.append(
                        trade.to_dict()
                    )

            for cost_bps in COSTS:

                cost_result = run_portfolio(
                    data_map,
                    strategy,
                    capital,
                    risk,
                    allocation,
                    cost_bps
                )

                if cost_result is not None:

                    portfolio_costs.append({
                        "Strategy": strategy,
                        "Cost BPS/side": cost_bps,
                        "Final Capital ₹": round(
                            cost_result["Final Capital ₹"], 2
                        ),
                        "Return %": round(
                            cost_result["Return %"], 2
                        ),
                        "Profit Factor": pf_text(
                            cost_result["Profit Factor"]
                        ),
                        "Max Drawdown %": round(
                            cost_result["Max Drawdown %"], 2
                        ),
                        "Trades": cost_result["Trades"]
                    })

        portfolio_summary = pd.DataFrame(
            portfolio_summary
        )

        portfolio_yearly = pd.DataFrame(
            portfolio_yearly
        )

        portfolio_costs = pd.DataFrame(
            portfolio_costs
        )

        portfolio_trades = pd.DataFrame(
            portfolio_trades
        )

        # TOP 2 / 3 / 4 PORTFOLIO TESTS

        selected_portfolios = []

        for strategy in STRATEGIES:

            ranking = rankings[strategy]

            if ranking.empty:
                continue

            ranked_stocks = ranking[
                "Stock"
            ].tolist()

            for count in (2, 3, 4):

                chosen = ranked_stocks[:count]

                if len(chosen) < 2:
                    continue

                subset = {
                    stock: data_map[stock]
                    for stock in chosen
                }

                result = run_portfolio(
                    subset,
                    strategy,
                    capital,
                    risk,
                    allocation,
                    base_cost
                )

                if result is None:
                    continue

                selected_portfolios.append({
                    "Strategy": strategy,
                    "Stock Count": len(chosen),
                    "Selected Stocks": ", ".join(chosen),
                    "Final Capital ₹": round(
                        result["Final Capital ₹"], 2
                    ),
                    "Return %": round(
                        result["Return %"], 2
                    ),
                    "Trades": result["Trades"],
                    "Win Rate %": round(
                        result["Win Rate %"], 2
                    ),
                    "Profit Factor": pf_text(
                        result["Profit Factor"]
                    ),
                    "Max Drawdown %": round(
                        result["Max Drawdown %"], 2
                    ),
                    "Positive Years": (
                        f'{result["Positive Years"]}/'
                        f'{result["Total Years"]}'
                    )
                })

        selected_portfolios = pd.DataFrame(
            selected_portfolios
        )

        # SAVE RESULTS

        state = {
            "settings": {
                "Period": period_label,
                "Starting capital ₹": capital,
                "Risk budget %": risk,
                "Allocation cap %": allocation,
                "Base transaction cost BPS": base_cost,
                "Loaded stocks": ", ".join(data_map.keys())
            },
            "errors": errors,
            "individual_summary": individual_summary,
            "individual_yearly": individual_yearly,
            "individual_costs": individual_costs,
            "individual_trades": individual_trades,
            "rankings": rankings,
            "portfolio_results": portfolio_results,
            "portfolio_summary": portfolio_summary,
            "portfolio_yearly": portfolio_yearly,
            "portfolio_costs": portfolio_costs,
            "portfolio_trades": portfolio_trades,
            "selected_portfolios": selected_portfolios
        }

        st.session_state["r1113"] = state

        status.success(
            "11.13 FULL RESEARCH COMPLETED."
        )


# --------------------------------------------------
# RESULTS DASHBOARD
# --------------------------------------------------

state = st.session_state.get("r1113")

if state:

    st.divider()

    st.header("1. Research Settings")

    st.json(state["settings"])

    st.header("2. Individual Stock Performance")

    copy_table(
        "Individual stock results — OLD vs NEW vs HYBRID",
        state["individual_summary"]
    )

    st.header("3. Automatic Stock Quality Ranking")

    st.caption(
        "Quality Score is a research heuristic, not a prediction. "
        "Weights: Positive years 40%, Profit Factor 30%, "
        "Drawdown 20%, Return 10%. "
        "Profit Factor is capped at 2 and return contribution "
        "is capped at 50%."
    )

    for strategy in STRATEGIES:

        st.subheader(
            f"{strategy} — Stock Quality Ranking"
        )

        ranking = state["rankings"][strategy]

        copy_table(
            f"{strategy} ranking",
            ranking
        )

        if not ranking.empty:

            best = ranking.iloc[0]

            st.metric(
                f"{strategy} highest quality candidate",
                best["Stock"],
                f'Score: {best["Quality Score"]:.2f}/100'
            )

    st.header("4. Individual Stock Yearly Consistency")

    copy_table(
        "Every stock — annual returns",
        state["individual_yearly"]
    )

    st.header("5. Individual Stock Transaction Cost Stress Test")

    copy_table(
        "Individual stocks at 10 / 20 / 30 BPS",
        state["individual_costs"]
    )

    st.header("6. Top 2 / Top 3 / Top 4 Stock Portfolios")

    st.caption(
        "Stocks are selected using each strategy's individual "
        "quality ranking. Each selected group is then tested "
        "again with shared virtual cash."
    )

    copy_table(
        "Selected stock portfolio comparison",
        state["selected_portfolios"]
    )

    st.header("7. Shared-Capital Portfolio Results")

    copy_table(
        "All available stocks — OLD vs NEW vs HYBRID",
        state["portfolio_summary"]
    )

    st.header("8. Portfolio Year-by-Year Returns")

    copy_table(
        "Annual portfolio returns",
        state["portfolio_yearly"]
    )

    st.header("9. Portfolio Transaction Cost Sensitivity")

    copy_table(
        "Portfolio 10 / 20 / 30 BPS",
        state["portfolio_costs"]
    )

    st.header("10. Portfolio Equity Curves")

    for strategy in STRATEGIES:

        result = state["portfolio_results"].get(
            strategy
        )

        if result is None:
            continue

        st.subheader(f"{strategy} Portfolio")

        cols = st.columns(4)

        cols[0].metric(
            "Total Return",
            f'{result["Return %"]:.2f}%'
        )

        cols[1].metric(
            "Profit Factor",
            pf_text(result["Profit Factor"])
        )

        cols[2].metric(
            "Maximum Drawdown",
            f'{result["Max Drawdown %"]:.2f}%'
        )

        cols[3].metric(
            "Positive Years",
            f'{result["Positive Years"]}/'
            f'{result["Total Years"]}'
        )

        chart = go.Figure()

        chart.add_trace(
            go.Scatter(
                x=result["Equity"].index,
                y=result["Equity"]["Equity"],
                mode="lines",
                name=strategy
            )
        )

        chart.add_hline(
            y=state["settings"]["Starting capital ₹"],
            line_dash="dash",
            annotation_text="Starting Capital"
        )

        chart.update_layout(
            title=f"{strategy} — Shared Capital Equity",
            yaxis_title="Portfolio Equity (₹)",
            height=350
        )

        st.plotly_chart(
            chart,
            use_container_width=True
        )

    st.header("11. Complete Trade History")

    copy_table(
        "All individual and portfolio trades",
        state["individual_trades"].assign(
            Test_Type="Individual"
        ).pipe(
            lambda x: pd.concat(
                [
                    x,
                    state["portfolio_trades"].assign(
                        Test_Type="Portfolio"
                    )
                ],
                ignore_index=True
            )
        )
    )

    # DOWNLOADS

    st.header("12. Download Research Reports")

    downloads = [
        (
            "Individual Stock Summary",
            state["individual_summary"],
            "11_13_individual_summary.csv"
        ),
        (
            "Individual Yearly Returns",
            state["individual_yearly"],
            "11_13_yearly_returns.csv"
        ),
        (
            "Individual Cost Sensitivity",
            state["individual_costs"],
            "11_13_individual_costs.csv"
        ),
        (
            "Selected Portfolios",
            state["selected_portfolios"],
            "11_13_selected_portfolios.csv"
        ),
        (
            "Portfolio Summary",
            state["portfolio_summary"],
            "11_13_portfolio_summary.csv"
        ),
        (
            "Portfolio Cost Sensitivity",
            state["portfolio_costs"],
            "11_13_portfolio_costs.csv"
        ),
        (
            "Individual Trade History",
            state["individual_trades"],
            "11_13_individual_trades.csv"
        ),
        (
            "Portfolio Trade History",
            state["portfolio_trades"],
            "11_13_portfolio_trades.csv"
        )
    ]

    for label, frame, filename in downloads:

        st.download_button(
            label=f"Download {label}",
            data=frame.to_csv(index=False).encode("utf-8"),
            file_name=filename,
            mime="text/csv",
            use_container_width=True
        )

    # COMBINED REPORT

    report = (
        "KJ AI TRADER 11.13 — STOCK QUALITY ANALYZER\n\n"
        + str(state["settings"])
        + "\n\nINDIVIDUAL STOCK RESULTS\n"
        + state["individual_summary"].to_string(index=False)
        + "\n\nINDIVIDUAL YEARLY RETURNS\n"
        + state["individual_yearly"].to_string(index=False)
        + "\n\nINDIVIDUAL COST SENSITIVITY\n"
        + state["individual_costs"].to_string(index=False)
        + "\n\nSELECTED PORTFOLIOS\n"
        + state["selected_portfolios"].to_string(index=False)
        + "\n\nPORTFOLIO SUMMARY\n"
        + state["portfolio_summary"].to_string(index=False)
        + "\n\nPORTFOLIO YEARLY RETURNS\n"
        + state["portfolio_yearly"].to_string(index=False)
        + "\n\nPORTFOLIO COST SENSITIVITY\n"
        + state["portfolio_costs"].to_string(index=False)
    )

    st.download_button(
        "Download Complete 11.13 Research Report",
        data=report.encode("utf-8"),
        file_name="KJ_AI_TRADER_11_13_REPORT.txt",
        mime="text/plain",
        type="primary",
        use_container_width=True
    )

    if state["errors"]:

        st.header("Data Warnings")

        for stock, message in state["errors"].items():

            st.warning(
                f"{stock}: {message}"
            )

else:

    st.info(
        "Choose research settings in the sidebar "
        "and press RUN 11.13 FULL RESEARCH."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "KJ AI Trader 11.13 — Educational historical simulation only. "
    "No broker connection, live orders or real-money trading. "
    "Signals use the previous completed daily bar and entries "
    "use the next available open. Stop-first assumptions apply "
    "when daily OHLC touches both stop and target. "
    "Costs are fixed BPS per side. Slippage, taxes, liquidity, "
    "corporate actions, data errors and actual execution can differ. "
    "Historical results do not predict future performance."
)
