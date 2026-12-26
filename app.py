
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go

# ==========================================
# KJ AI TRADER 11.3
# ==========================================

st.set_page_config(
    page_title="KJ AI Trader 11.3",
    page_icon="📈",
    layout="wide"
)

st.title("📈 KJ AI Trader 11.3")
st.caption(
    "7-Stock Research Dashboard | "
    "OLD vs NEW Strategy | Historical Paper Backtesting"
)

STOCKS = {
    "RELIANCE": {"symbol": "RELIANCE.NS", "sector": "Energy"},
    "LT": {"symbol": "LT.NS", "sector": "Engineering"},
    "HDFCBANK": {"symbol": "HDFCBANK.NS", "sector": "Private Banking"},
    "SBIN": {"symbol": "SBIN.NS", "sector": "PSU Banking"},
    "TCS": {"symbol": "TCS.NS", "sector": "IT"},
    "BHARTIARTL": {"symbol": "BHARTIARTL.NS", "sector": "Telecom"},
    "SUNPHARMA": {"symbol": "SUNPHARMA.NS", "sector": "Pharma"}
}

PERIODS = {
    "1 Year": "1y",
    "2 Years": "2y",
    "5 Years": "5y",
    "10 Years": "10y"
}

# ==========================================
# SETTINGS
# ==========================================

st.sidebar.header("Backtest Settings")

period_label = st.sidebar.selectbox(
    "Historical Period",
    list(PERIODS.keys()),
    index=3
)

initial_capital = st.sidebar.number_input(
    "Initial Capital (₹)",
    min_value=10000,
    max_value=10000000,
    value=100000,
    step=10000
)

risk_pct = st.sidebar.slider(
    "Risk Per Trade (%)",
    min_value=0.5,
    max_value=3.0,
    value=1.0,
    step=0.5
) / 100

allocation_pct = st.sidebar.slider(
    "Maximum Capital Allocation (%)",
    min_value=5,
    max_value=50,
    value=20,
    step=5
) / 100

cost_bps = st.sidebar.number_input(
    "Estimated Cost Per Side (BPS)",
    min_value=0,
    max_value=100,
    value=10,
    step=5
)

run_test = st.sidebar.button(
    "🚀 RUN 7-STOCK BACKTEST",
    type="primary",
    use_container_width=True
)

st.sidebar.divider()
st.sidebar.caption(
    "Educational historical backtesting only. "
    "No live orders or trading execution."
)

# ==========================================
# DATA DOWNLOAD
# ==========================================

@st.cache_data(ttl=3600, show_spinner=False)
def download_stock(symbol, period):

    df = yf.download(
        symbol,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False
    )

    if df is None or df.empty:
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):

        if "Close" in df.columns.get_level_values(0):
            df.columns = df.columns.get_level_values(0)

        elif "Close" in df.columns.get_level_values(1):
            df.columns = df.columns.get_level_values(1)

    required = ["Open", "High", "Low", "Close", "Volume"]

    if not all(col in df.columns for col in required):
        return pd.DataFrame()

    df = df[required].copy()

    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna()
    df = df[df["Close"] > 0]

    return df


# ==========================================
# INDICATORS
# ==========================================

def calculate_indicators(df):

    df = df.copy()

    df["EMA20"] = df["Close"].ewm(
        span=20, adjust=False
    ).mean()

    df["EMA50"] = df["Close"].ewm(
        span=50, adjust=False
    ).mean()

    df["EMA200"] = df["Close"].ewm(
        span=200, adjust=False
    ).mean()

    delta = df["Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14, adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14, adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    df["RSI"] = 100 - (100 / (1 + rs))
    df["RSI"] = df["RSI"].fillna(50)

    previous_close = df["Close"].shift(1)

    tr1 = df["High"] - df["Low"]
    tr2 = (df["High"] - previous_close).abs()
    tr3 = (df["Low"] - previous_close).abs()

    df["TR"] = pd.concat(
        [tr1, tr2, tr3], axis=1
    ).max(axis=1)

    df["ATR"] = df["TR"].ewm(
        alpha=1/14, adjust=False
    ).mean()

    df["VolumeMA"] = df["Volume"].rolling(20).mean()

    df["VolumeRatio"] = (
        df["Volume"] /
        df["VolumeMA"].replace(0, np.nan)
    )

    # ADX calculation

    up_move = df["High"].diff()
    down_move = -df["Low"].diff()

    plus_dm = pd.Series(
        np.where(
            (up_move > down_move) & (up_move > 0),
            up_move,
            0
        ),
        index=df.index
    )

    minus_dm = pd.Series(
        np.where(
            (down_move > up_move) & (down_move > 0),
            down_move,
            0
        ),
        index=df.index
    )

    atr14 = df["TR"].ewm(
        alpha=1/14, adjust=False
    ).mean()

    plus_di = (
        100 * plus_dm.ewm(
            alpha=1/14, adjust=False
        ).mean() / atr14.replace(0, np.nan)
    )

    minus_di = (
        100 * minus_dm.ewm(
            alpha=1/14, adjust=False
        ).mean() / atr14.replace(0, np.nan)
    )

    dx = (
        100 * (plus_di - minus_di).abs() /
        (plus_di + minus_di).replace(0, np.nan)
    )

    df["ADX"] = dx.ewm(
        alpha=1/14, adjust=False
    ).mean()

    df["EMA50_Rising"] = (
        df["EMA50"] > df["EMA50"].shift(5)
    )

    df["BelowEMA20"] = df["Close"] < df["EMA20"]

    return df.dropna().copy()


# ==========================================
# STRATEGY SIGNALS
# ==========================================

def create_signals(df):

    df = df.copy()

    # OLD 11.2 strategy

    df["OLD_BUY"] = (
        (df["Close"] > df["EMA200"]) &
        (df["EMA20"] > df["EMA50"]) &
        (df["EMA50"] > df["EMA200"]) &
        (df["RSI"].between(50, 68)) &
        (df["VolumeRatio"] >= 0.8)
    )

    # NEW 11.3 strategy
    # Stronger trend and momentum confirmation

    df["NEW_BUY"] = (
        (df["Close"] > df["EMA200"]) &
        (df["Close"] > df["EMA50"]) &
        (df["EMA20"] > df["EMA50"]) &
        (df["EMA50"] > df["EMA200"]) &
        (df["EMA50_Rising"]) &
        (df["RSI"].between(52, 67)) &
        (df["VolumeRatio"] >= 0.9) &
        (df["ADX"] >= 18)
    )

    return df


# ==========================================
# BACKTEST ENGINE
# ==========================================

def run_backtest(df, strategy):

    cash = float(initial_capital)
    position = 0
    entry_price = 0.0
    stop_price = 0.0
    target_price = 0.0
    entry_fee = 0.0
    entry_date = None
    entry_index = None

    cost = cost_bps / 10000

    trades = []
    equity_rows = []

    for i in range(len(df)):

        row = df.iloc[i]
        date = df.index[i]

        previous = df.iloc[i - 1] if i > 0 else None

        # ----------------------------------
        # EXIT CHECK
        # ----------------------------------

        if position > 0:

            exit_price = None
            exit_reason = None

            # Conservative stop priority

            if row["Low"] <= stop_price:

                exit_price = stop_price
                exit_reason = "Stop Loss"

            elif row["High"] >= target_price:

                exit_price = target_price
                exit_reason = "Target"

            else:

                if strategy == "OLD":

                    exit_condition = (
                        row["Close"] < row["EMA20"] or
                        row["RSI"] < 45
                    )

                else:

                    two_day_weakness = (
                        i >= 1 and
                        df["BelowEMA20"].iloc[i] and
                        df["BelowEMA20"].iloc[i - 1]
                    )

                    exit_condition = (
                        two_day_weakness or
                        row["RSI"] < 42
                    )

                if exit_condition:
                    exit_price = row["Close"]
                    exit_reason = "Trend Exit"

            if exit_price is not None:

                gross_pnl = (
                    exit_price - entry_price
                ) * position

                exit_fee = (
                    exit_price * position * cost
                )

                net_pnl = (
                    gross_pnl - entry_fee - exit_fee
                )

                cash += (
                    exit_price * position - exit_fee
                )

                trades.append({
                    "Entry Date": entry_date,
                    "Exit Date": date,
                    "Entry Price": round(entry_price, 2),
                    "Exit Price": round(exit_price, 2),
                    "Quantity": position,
                    "Net P&L": round(net_pnl, 2),
                    "Return %": round(
                        net_pnl /
                        (entry_price * position) * 100, 2
                    ),
                    "Exit Reason": exit_reason
                })

                position = 0
                entry_price = 0.0
                entry_fee = 0.0
                entry_date = None
                entry_index = None

        # ----------------------------------
        # ENTRY CHECK
        # Signal from previous completed day
        # ----------------------------------

        if (
            position == 0 and
            previous is not None and
            i > 0
        ):

            signal_column = (
                "OLD_BUY" if strategy == "OLD"
                else "NEW_BUY"
            )

            if bool(previous[signal_column]):

                entry = float(row["Open"])
                atr = float(previous["ATR"])

                stop_distance = 2 * atr

                if (
                    entry > 0 and
                    stop_distance > 0 and
                    np.isfinite(stop_distance)
                ):

                    stop = entry - stop_distance
                    target = entry + 2 * stop_distance

                    current_equity = cash

                    risk_amount = (
                        current_equity * risk_pct
                    )

                    risk_quantity = int(
                        risk_amount / stop_distance
                    )

                    allocation_quantity = int(
                        (cash * allocation_pct) /
                        (entry * (1 + cost))
                    )

                    quantity = min(
                        risk_quantity,
                        allocation_quantity
                    )

                    if quantity > 0:

                        purchase_value = entry * quantity
                        fee = purchase_value * cost
                        total_cost = purchase_value + fee

                        if total_cost <= cash:

                            cash -= total_cost

                            position = quantity
                            entry_price = entry
                            stop_price = stop
                            target_price = target
                            entry_fee = fee
                            entry_date = date
                            entry_index = i

        # ----------------------------------
        # EQUITY CALCULATION
        # ----------------------------------

        if position > 0:

            market_value = (
                position * row["Close"]
            )

            estimated_exit_fee = market_value * cost

            equity = (
                cash + market_value - estimated_exit_fee
            )

        else:
            equity = cash

        equity_rows.append({
            "Date": date,
            "Equity": equity
        })

    # ----------------------------------
    # CLOSE ANY OPEN POSITION AT LAST CLOSE
    # ----------------------------------

    if position > 0:

        last_date = df.index[-1]
        last_price = float(df["Close"].iloc[-1])

        gross_pnl = (
            last_price - entry_price
        ) * position

        exit_fee = last_price * position * cost

        net_pnl = (
            gross_pnl - entry_fee - exit_fee
        )

        cash += last_price * position - exit_fee

        trades.append({
            "Entry Date": entry_date,
            "Exit Date": last_date,
            "Entry Price": round(entry_price, 2),
            "Exit Price": round(last_price, 2),
            "Quantity": position,
            "Net P&L": round(net_pnl, 2),
            "Return %": round(
                net_pnl /
                (entry_price * position) * 100, 2
            ),
            "Exit Reason": "End of Test"
        })

        position = 0

        if equity_rows:
            equity_rows[-1]["Equity"] = cash

    # ----------------------------------
    # METRICS
    # ----------------------------------

    equity_df = pd.DataFrame(equity_rows)

    if equity_df.empty:
        return None

    final_capital = float(cash)

    strategy_return = (
        final_capital / initial_capital - 1
    ) * 100

    buy_hold_quantity = int(
        initial_capital * allocation_pct /
        (df["Open"].iloc[0] * (1 + cost))
    )

    buy_hold_entry = float(df["Open"].iloc[0])

    buy_hold_cost = (
        buy_hold_quantity *
        buy_hold_entry *
        (1 + cost)
    )

    buy_hold_final = (
        initial_capital - buy_hold_cost +
        buy_hold_quantity *
        float(df["Close"].iloc[-1]) *
        (1 - cost)
    )

    buy_hold_return = (
        buy_hold_final / initial_capital - 1
    ) * 100

    trade_df = pd.DataFrame(trades)

    if not trade_df.empty:

        wins = trade_df[
            trade_df["Net P&L"] > 0
        ]

        losses = trade_df[
            trade_df["Net P&L"] < 0
        ]

        win_rate = (
            len(wins) / len(trade_df) * 100
        )

        gross_profit = wins["Net P&L"].sum()
        gross_loss = abs(losses["Net P&L"].sum())

        profit_factor = (
            gross_profit / gross_loss
            if gross_loss > 0
            else (float("inf") if gross_profit > 0 else 0)
        )

        average_trade = trade_df["Return %"].mean()

    else:

        win_rate = 0
        profit_factor = 0
        average_trade = 0

    equity_df["Peak"] = equity_df["Equity"].cummax()

    equity_df["Drawdown"] = (
        equity_df["Equity"] /
        equity_df["Peak"] - 1
    ) * 100

    max_drawdown = float(
        equity_df["Drawdown"].min()
    )

    return {
        "strategy": strategy,
        "strategy_return": strategy_return,
        "buy_hold_return": buy_hold_return,
        "final_capital": final_capital,
        "buy_hold_final": buy_hold_final,
        "trades": len(trade_df),
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "max_drawdown": max_drawdown,
        "average_trade": average_trade,
        "equity": equity_df,
        "trade_history": trade_df
    }


# ==========================================
# RUN ALL STOCKS
# ==========================================

def execute_all():

    results = {}
    errors = {}

    progress = st.progress(0)
    status = st.empty()

    total = len(STOCKS)

    for index, (name, info) in enumerate(STOCKS.items()):

        status.write(
            f"Downloading and testing {name}..."
        )

        try:

            raw = download_stock(
                info["symbol"],
                PERIODS[period_label]
            )

            if raw.empty or len(raw) < 220:
                errors[name] = "Insufficient historical data"
                progress.progress((index + 1) / total)
                continue

            data = calculate_indicators(raw)
            data = create_signals(data)

            if len(data) < 50:
                errors[name] = "Insufficient indicator data"
                progress.progress((index + 1) / total)
                continue

            old_result = run_backtest(data, "OLD")
            new_result = run_backtest(data, "NEW")

            if old_result is None or new_result is None:
                errors[name] = "Backtest could not be completed"
            else:
                results[name] = {
                    "sector": info["sector"],
                    "data": data,
                    "OLD": old_result,
                    "NEW": new_result
                }

        except Exception as e:
            errors[name] = str(e)

        progress.progress((index + 1) / total)

    status.success("Backtesting completed.")

    return results, errors


# ==========================================
# SESSION STATE
# ==========================================

if "kj113_results" not in st.session_state:
    st.session_state["kj113_results"] = {}

if "kj113_errors" not in st.session_state:
    st.session_state["kj113_errors"] = {}

if "kj113_period" not in st.session_state:
    st.session_state["kj113_period"] = None


if run_test:

    results, errors = execute_all()

    st.session_state["kj113_results"] = results
    st.session_state["kj113_errors"] = errors
    st.session_state["kj113_period"] = period_label


results = st.session_state["kj113_results"]
errors = st.session_state["kj113_errors"]

if not results:

    st.info(
        "Select settings in the sidebar and click "
        "'RUN 7-STOCK BACKTEST' to begin."
    )

    st.stop()


if st.session_state["kj113_period"] != period_label:

    st.warning(
        "The selected period has changed. "
        "Run the backtest again to update the results."
    )

    st.stop()


# ==========================================
# DASHBOARD
# ==========================================

st.divider()
st.header("📊 OLD vs NEW Multi-Stock Dashboard")

rows = []

for name, item in results.items():

    old = item["OLD"]
    new = item["NEW"]

    rows.append({
        "Stock": name,
        "Sector": item["sector"],
        "OLD Return %": round(old["strategy_return"], 2),
        "NEW Return %": round(new["strategy_return"], 2),
        "Buy & Hold %": round(new["buy_hold_return"], 2),
        "OLD PF": round(old["profit_factor"], 2),
        "NEW PF": round(new["profit_factor"], 2),
        "NEW Win Rate %": round(new["win_rate"], 2),
        "NEW Max DD %": round(new["max_drawdown"], 2),
        "NEW Trades": new["trades"]
    })

summary = pd.DataFrame(rows)

st.dataframe(
    summary,
    use_container_width=True,
    hide_index=True
)

# ==========================================
# OVERALL METRICS
# ==========================================

old_average = summary["OLD Return %"].mean()
new_average = summary["NEW Return %"].mean()

positive_count = int(
    (summary["NEW Return %"] > 0).sum()
)

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Stocks with Positive NEW Returns",
    f"{positive_count} / {len(summary)}"
)

c2.metric(
    "Stocks Tested",
    len(summary)
)

c3.metric(
    "OLD Average Return",
    f"{old_average:.2f}%"
)

c4.metric(
    "NEW Average Return",
    f"{new_average:.2f}%",
    delta=f"{new_average - old_average:+.2f}%"
)

st.divider()

# ==========================================
# SECTOR ANALYSIS
# ==========================================

st.header("🏭 Sector Performance")

sector_summary = (
    summary.groupby("Sector")[
        ["OLD Return %", "NEW Return %", "Buy & Hold %"]
    ]
    .mean()
    .round(2)
    .reset_index()
)

st.dataframe(
    sector_summary,
    use_container_width=True,
    hide_index=True
)

fig_sector = go.Figure()

fig_sector.add_trace(
    go.Bar(
        x=sector_summary["Sector"],
        y=sector_summary["OLD Return %"],
        name="OLD Strategy"
    )
)

fig_sector.add_trace(
    go.Bar(
        x=sector_summary["Sector"],
        y=sector_summary["NEW Return %"],
        name="NEW Strategy"
    )
)

fig_sector.update_layout(
    barmode="group",
    title="Average Strategy Return by Sector",
    yaxis_title="Return (%)",
    template="plotly_dark"
)

st.plotly_chart(
    fig_sector,
    use_container_width=True
)

# ==========================================
# STOCK ANALYSIS
# ============================
