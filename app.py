
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go

# ==========================================
# APP CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="KJ AI Trader 11.1",
    page_icon="📈",
    layout="wide"
)

st.title("📈 KJ AI Trader 11.1")
st.caption("5-Stock Research & Historical Backtesting System")

st.warning(
    "Educational historical backtesting only. "
    "No live orders or guaranteed profits."
)

# ==========================================
# STOCK UNIVERSE
# ==========================================

STOCKS = {
    "RELIANCE": "RELIANCE.NS",
    "LT": "LT.NS",
    "HDFCBANK": "HDFCBANK.NS",
    "TCS": "TCS.NS",
    "BHARTIARTL": "BHARTIARTL.NS"
}

# ==========================================
# MARKET DATA
# ==========================================

@st.cache_data(ttl=3600, show_spinner=False)
def get_data(ticker, period):

    df = yf.download(
        ticker,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=False
    )

    if df.empty:
        raise ValueError("No market data available")

    if isinstance(df.columns, pd.MultiIndex):

        if "Close" in df.columns.get_level_values(0):
            df.columns = df.columns.get_level_values(0)
        else:
            df.columns = df.columns.get_level_values(1)

    required = ["Open", "High", "Low", "Close", "Volume"]

    df = df[required].copy()

    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.dropna(inplace=True)

    if len(df) < 30:
        raise ValueError("Insufficient historical data")

    # EMA indicators

    df["EMA20"] = df["Close"].ewm(
        span=20, adjust=False
    ).mean()

    df["EMA50"] = df["Close"].ewm(
        span=50, adjust=False
    ).mean()

    df["EMA200"] = df["Close"].ewm(
        span=200, adjust=False
    ).mean()

    # RSI

    delta = df["Close"].diff()

    gain = delta.clip(lower=0).ewm(
        alpha=1/14,
        adjust=False
    ).mean()

    loss = (-delta.clip(upper=0)).ewm(
        alpha=1/14,
        adjust=False
    ).mean()

    rs = gain / loss.replace(0, np.nan)

    df["RSI"] = 100 - (100 / (1 + rs))
    df["RSI"] = df["RSI"].fillna(50)

    # ATR

    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - df["Close"].shift()).abs(),
        (df["Low"] - df["Close"].shift()).abs()
    ], axis=1).max(axis=1)

    df["ATR"] = tr.ewm(
        alpha=1/14,
        adjust=False
    ).mean()

    # Volume

    df["VolumeAvg"] = df["Volume"].rolling(20).mean()

    df["VolumeRatio"] = (
        df["Volume"] /
        df["VolumeAvg"].replace(0, np.nan)
    )

    # Entry strategy

    df["BUY"] = (
        (df["Close"] > df["EMA200"]) &
        (df["EMA20"] > df["EMA50"]) &
        (df["EMA50"] > df["EMA200"]) &
        (df["RSI"] >= 50) &
        (df["RSI"] <= 68) &
        (df["VolumeRatio"] >= 0.8)
    )

    df.dropna(inplace=True)

    return df


# ==========================================
# TRADE EXECUTION
# ==========================================

def finish_trade(
    position,
    exit_price,
    reason,
    cash,
    trades,
    date,
    cost_rate
):

    entry = position["entry"]
    qty = position["qty"]

    charges = (
        (entry + exit_price) *
        qty *
        cost_rate
    )

    gross = (exit_price - entry) * qty

    net = gross - charges

    cash += net

    trades.append({
        "Entry Date": position["date"],
        "Exit Date": date,
        "Entry Price": round(entry, 2),
        "Exit Price": round(exit_price, 2),
        "Quantity": qty,
        "P&L": round(net, 2),
        "Return %": round(
            net / (entry * qty) * 100, 2
        ),
        "Exit Reason": reason
    })

    return cash


# ==========================================
# BACKTEST ENGINE
# ==========================================

def backtest(
    df,
    initial_capital,
    risk_pct,
    allocation_pct,
    cost_bps
):

    cash = float(initial_capital)

    cost_rate = cost_bps / 10000

    position = None

    trades = []
    equity_points = []

    for i in range(1, len(df)):

        row = df.iloc[i]
        prev = df.iloc[i - 1]

        # ENTRY

        if position is None:

            if bool(prev["BUY"]):

                entry = float(row["Open"])

                atr = float(prev["ATR"])

                stop = entry - (2 * atr)

                target = entry + (2 * (entry - stop))

                risk_per_share = entry - stop

                if risk_per_share > 0:

                    risk_amount = (
                        cash * risk_pct / 100
                    )

                    max_allocation = (
                        cash * allocation_pct / 100
                    )

                    qty_risk = int(
                        risk_amount / risk_per_share
                    )

                    qty_capital = int(
                        max_allocation / entry
                    )

                    qty = min(
                        qty_risk,
                        qty_capital
                    )

                    if qty > 0:

                        position = {
                            "entry": entry,
                            "stop": stop,
                            "target": target,
                            "qty": qty,
                            "date": df.index[i]
                        }

        # EXIT

        if position is not None:

            stop = position["stop"]
            target = position["target"]

            exit_price = None
            reason = None

            if row["Open"] <= stop:

                exit_price = float(row["Open"])
                reason = "Stop Loss Gap"

            elif row["Low"] <= stop:

                exit_price = stop
                reason = "Stop Loss"

            elif row["Open"] >= target:

                exit_price = target
                reason = "Target"

            elif row["High"] >= target:

                exit_price = target
                reason = "Target"

            elif (
                row["Close"] < row["EMA20"]
                or row["RSI"] < 45
            ):

                exit_price = float(row["Close"])
                reason = "Trend Exit"

            if exit_price is not None:

                cash = finish_trade(
                    position,
                    exit_price,
                    reason,
                    cash,
                    trades,
                    df.index[i],
                    cost_rate
                )

                position = None

        # EQUITY

        if position is not None:

            unrealized = (
                (float(row["Close"]) - position["entry"])
                * position["qty"]
            )

            charges = (
                (position["entry"] + float(row["Close"]))
                * position["qty"]
                * cost_rate
            )

            equity = cash + unrealized - charges

        else:

            equity = cash

        equity_points.append({
            "Date": df.index[i],
            "Equity": equity
        })

    # Close remaining position

    if position is not None:

        cash = finish_trade(
            position,
            float(df["Close"].iloc[-1]),
            "End of Test",
            cash,
            trades,
            df.index[-1],
            cost_rate
        )

        if equity_points:
            equity_points[-1]["Equity"] = cash

    trade_df = pd.DataFrame(trades)

    equity_df = pd.DataFrame(equity_points)

    # PERFORMANCE METRICS

    if not equity_df.empty:

        values = equity_df["Equity"]

        peak = values.cummax()

        drawdown = (values / peak - 1) * 100

        max_drawdown = float(drawdown.min())

    else:

        max_drawdown = 0.0

    if not trade_df.empty:

        wins = trade_df[trade_df["P&L"] > 0]

        losses = trade_df[trade_df["P&L"] < 0]

        win_rate = (
            len(wins) / len(trade_df)
        ) * 100

        gross_profit = wins["P&L"].sum()

        gross_loss = abs(losses["P&L"].sum())

        if gross_loss > 0:

            profit_factor = (
                gross_profit / gross_loss
            )

        elif gross_profit > 0:

            profit_factor = float("inf")

        else:

            profit_factor = 0

        average_trade = trade_df["Return %"].mean()

    else:

        win_rate = 0
        profit_factor = 0
        average_trade = 0

    strategy_return = (
        cash / initial_capital - 1
    ) * 100

    buy_hold_return = (
        df["Close"].iloc[-1] /
        df["Close"].iloc[0] - 1
    ) * 100

    return {
        "final_capital": cash,
        "strategy_return": strategy_return,
        "buy_hold_return": buy_hold_return,
        "trades": len(trade_df),
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "max_drawdown": max_drawdown,
        "average_trade": average_trade,
        "trade_history": trade_df,
        "equity_curve": equity_df
    }


# ==========================================
# SIDEBAR SETTINGS
# ==========================================

st.sidebar.header("⚙️ Backtest Settings")

period = st.sidebar.selectbox(
    "Historical Period",
    ["1y", "2y", "5y", "10y"],
    index=2,
    key="historical_period_v11"
)

capital = st.sidebar.number_input(
    "Starting Capital (₹)",
    min_value=10000,
    value=100000,
    step=10000
)

risk_pct = st.sidebar.slider(
    "Risk per Trade (%)",
    0.25,
    2.0,
    1.0,
    0.25
)

allocation_pct = st.sidebar.slider(
    "Maximum Capital Allocation (%)",
    5,
    50,
    20,
    5
)

cost_bps = st.sidebar.number_input(
    "Estimated Cost per Side (BPS)",
    min_value=0,
    value=10,
    step=1
)

# ==========================================
# STOCK UNIVERSE
# ==========================================

st.subheader("Selected Stock Universe")

st.write(
    " | ".join(STOCKS.keys())
)

st.caption(
    f"Selected historical period: {period.upper()}"
)

# ==========================================
# RUN ALL BACKTESTS
# ==========================================

if st.button(
    "🚀 RUN ALL 5 STOCK BACKTESTS",
    type="primary",
    use_container_width=True
):

    results = {}
    errors = {}

    progress = st.progress(0)

    status = st.empty()

    for i, (name, ticker) in enumerate(STOCKS.items()):

        status.write(f"Testing {name}...")

        try:

            data = get_data(ticker, period)

            result = backtest(
                data,
                capital,
                risk_pct,
                allocation_pct,
                cost_bps
            )

            results[name] = {
                "data": data,
                "result": result
            }

        except Exception as e:

            errors[name] = str(e)

        progress.progress(
            (i + 1) / len(STOCKS)
        )

    st.session_state["kj11_results"] = results

    st.session_state["kj11_errors"] = errors

    st.session_state["kj11_period"] = period

    status.success("Backtesting completed!")

# ==========================================
# RESULTS DASHBOARD
# ==========================================

if "kj11_results" in st.session_state:

    results = st.session_state["kj11_results"]

    errors = st.session_state.get(
        "kj11_errors", {}
    )

    result_period = st.session_state.get(
        "kj11_period"
    )

    if result_period != period:

        st.warning(
            "Historical period changed. "
            "Click RUN ALL 5 STOCK BACKTESTS "
            "to generate fresh results."
        )

    elif results:

        st.divider()

        st.header("🏆 Multi-Stock Performance Dashboard")

        summary = []

        for name, item in results.items():

            r = item["result"]

            pf = r["profit_factor"]

            summary.append({

                "Stock": name,

                "Strategy Return %": round(
                    r["strategy_return"], 2
                ),

                "Buy & Hold %": round(
                    r["buy_hold_return"], 2
                ),

                "Trades": r["trades"],

                "Win Rate %": round(
                    r["win_rate"], 2
                ),

                "Profit Factor": (
                    "Infinity" if np.isinf(pf)
                    else round(pf, 2)
                ),

                "Max Drawdown %": round(
                    r["max_drawdown"], 2
                )
            })

        summary_df = pd.DataFrame(summary)

        st.dataframe(
            summary_df,
            use_container_width=True,
            hide_index=True
        )

        profitable = sum(
            x["Strategy Return %"] > 0
            for x in summary
        )

        a, b = st.columns(2)

        a.metric(
            "Stocks with Positive Returns",
            f"{profitable} / {len(summary)}"
        )

        b.metric(
            "Stocks Tested",
            len(summary)
        )

    # DATA ERRORS

    if errors:

        st.divider()

        st.subheader("⚠️ Data Errors")

        for name, error in errors.items():

            st.error(f"{name}: {error}")

    # ======================================
    # INDIVIDUAL STOCK ANALYSIS
    # ======================================

    st.divider()

    st.header("📊 Individual Stock Analysis")

    # Always show all five stocks

            selected = st.selectbox(
        "Select Stock",
        list(STOCKS.keys()),
        key="individual_stock_v11"
    )

    st.write("Selected Stock:", selected)

    if result_period == period:
        if selected in results:

            item = results[selected]

            r = item["result"]

            st.subheader(
                f"{selected} Performance"
            )

            # METRICS

            a, b, c = st.columns(3)

            a.metric(
                "Strategy Return",
                f'{r["strategy_return"]:.2f}%'
            )

            b.metric(
                "Buy & Hold Return",
                f'{r["buy_hold_return"]:.2f}%'
            )

            c.metric(
                "Final Capital",
                f'₹{r["final_capital"]:,.2f}'
            )

            a, b, c = st.columns(3)

            a.metric(
                "Completed Trades",
                r["trades"]
            )

            b.metric(
                "Win Rate",
                f'{r["win_rate"]:.2f}%'
            )

            pf = r["profit_factor"]

            c.metric(
                "Profit Factor",
                "Infinity" if np.isinf(pf)
                else f"{pf:.2f}"
            )

            a, b, c = st.columns(3)

            a.metric(
                "Maximum Drawdown",
                f'{r["max_drawdown"]:.2f}%'
            )

            b.metric(
                "Average Trade",
                f'{r["average_trade"]:.2f}%'
            )

            c.metric(
                "Open Position",
                "NO"
            )

            # EQUITY CURVE

            st.subheader("Equity Curve")

            eq = r["equity_curve"]

            if not eq.empty:

                fig = go.Figure()

                fig.add_trace(
                    go.Scatter(
                        x=eq["Date"],
                        y=eq["Equity"],
                        mode="lines",
                        name="Strategy Equity"
                    )
                )

                fig.update_layout(
                    xaxis_title="Date",
                    yaxis_title="Capital (₹)",
                    template="plotly_dark",
                    hovermode="x unified"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            # TRADE HISTORY

            st.subheader("Trade History")

            history = r["trade_history"]

            if not history.empty:

                st.dataframe(
                    history,
                    use_container_width=True,
                    hide_index=True
                )

                csv = history.to_csv(
                    index=False
                ).encode("utf-8-sig")

                st.download_button(
                    label="📥 Download Trade History CSV",
                    data=csv,
                    file_name=f"{selected}_trade_history.csv",
                    mime="text/csv",
                    key=f"download_{selected}_v11"
                )

            else:

                st.info(
                    "No completed trades in this period."
                )

        else:

            st.warning(
                f"{selected} could not be backtested. "
                "Please check the Data Errors section."
            )

    else:

        st.info(
            "Run the backtest for the newly selected period "
            "to view stock analysis."
        )

else:

    st.info(
        "Select your settings and click "
        "RUN ALL 5 STOCK BACKTESTS to begin."
    )
