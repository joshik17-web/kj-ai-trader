
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go

# ==========================================
# APP CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="KJ AI Trader 11.2",
    page_icon="📈",
    layout="wide"
)

st.title("📈 KJ AI Trader 11.2")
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
        df.columns = df.columns.get_level_values(0)

    required = [
        "Open", "High", "Low", "Close", "Volume"
    ]

    df = df[required].copy()

    for col in required:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    df.dropna(inplace=True)

    if len(df) < 250:
        raise ValueError(
            "Insufficient historical data"
        )

    # EMA INDICATORS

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
        alpha=1/14, adjust=False
    ).mean()

    loss = (-delta.clip(upper=0)).ewm(
        alpha=1/14, adjust=False
    ).mean()

    rs = gain / loss.replace(0, np.nan)

    df["RSI"] = 100 - (
        100 / (1 + rs)
    )

    df["RSI"] = df["RSI"].fillna(50)

    # ATR

    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - df["Close"].shift()).abs(),
            (df["Low"] - df["Close"].shift()).abs()
        ],
        axis=1
    ).max(axis=1)

    df["ATR"] = tr.ewm(
        alpha=1/14, adjust=False
    ).mean()

    # VOLUME

    df["VolumeAvg"] = df["Volume"].rolling(
        20
    ).mean()

    df["VolumeRatio"] = (
        df["Volume"] /
        df["VolumeAvg"].replace(0, np.nan)
    )

    # BUY SIGNAL

    df["BUY"] = (
        (df["Close"] > df["EMA200"]) &
        (df["EMA20"] > df["EMA50"]) &
        (df["EMA50"] > df["EMA200"]) &
        (df["RSI"] >= 50) &
        (df["RSI"] <= 68) &
        (df["VolumeRatio"] >= 0.8)
    )

    df.dropna(inplace=True)

    if len(df) < 30:
        raise ValueError(
            "Insufficient data after indicators"
        )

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

    entry_fee = position["entry_fee"]

    exit_value = exit_price * qty

    exit_fee = exit_value * cost_rate

    gross = (
        exit_price - entry
    ) * qty

    net = (
        gross - entry_fee - exit_fee
    )

    # Purchase amount was already deducted.
    # Add sale proceeds after exit charges.

    cash += exit_value - exit_fee

    trades.append({
        "Entry Date": position["date"],
        "Exit Date": date,
        "Entry Price": round(entry, 2),
        "Exit Price": round(exit_price, 2),
        "Quantity": qty,
        "Entry Charges": round(entry_fee, 2),
        "Exit Charges": round(exit_fee, 2),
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

    if df.empty or len(df) < 2:
        raise ValueError(
            "Insufficient data for backtesting"
        )

    if initial_capital <= 0:
        raise ValueError("Invalid capital")

    if not 0 < risk_pct <= 100:
        raise ValueError("Invalid risk percentage")

    if not 0 < allocation_pct <= 100:
        raise ValueError(
            "Invalid allocation percentage"
        )

    cash = float(initial_capital)

    cost_rate = cost_bps / 10000

    position = None

    trades = []
    equity_points = []

    equity_points.append({
        "Date": df.index[0],
        "Equity": cash
    })

    # ======================================
    # DAILY BACKTEST LOOP
    # ======================================

    for i in range(1, len(df)):

        row = df.iloc[i]
        prev = df.iloc[i - 1]

        # ==================================
        # BUY LOGIC
        # ==================================

        if position is None and bool(prev["BUY"]):

            entry = float(row["Open"])
            atr = float(prev["ATR"])

            if (
                np.isfinite(entry)
                and np.isfinite(atr)
                and entry > 0
                and atr > 0
            ):

                stop = entry - (2 * atr)

                risk_per_share = entry - stop

                target = entry + (
                    2 * risk_per_share
                )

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

                    qty_allocation = int(
                        max_allocation / entry
                    )

                    qty_affordable = int(
                        cash /
                        (entry * (1 + cost_rate))
                    )

                    qty = min(
                        qty_risk,
                        qty_allocation,
                        qty_affordable
                    )

                    if qty > 0:

                        investment = entry * qty

                        entry_fee = (
                            investment * cost_rate
                        )

                        cash -= (
                            investment + entry_fee
                        )

                        position = {
                            "entry": entry,
                            "stop": stop,
                            "target": target,
                            "qty": qty,
                            "date": df.index[i],
                            "entry_fee": entry_fee
                        }

        # ==================================
        # SELL LOGIC
        # ==================================

        if position is not None:

            stop = position["stop"]
            target = position["target"]

            day_open = float(row["Open"])
            day_low = float(row["Low"])
            day_high = float(row["High"])
            day_close = float(row["Close"])

            exit_price = None
            reason = None

            # Stop has priority when both
            # stop and target are touched.

            if day_open <= stop:

                exit_price = day_open
                reason = "Stop Loss Gap"

            elif day_open >= target:

                exit_price = day_open
                reason = "Target Gap"

            elif day_low <= stop:

                exit_price = stop
                reason = "Stop Loss"

            elif day_high >= target:

                exit_price = target
                reason = "Target"

            elif (
                day_close < float(row["EMA20"])
                or float(row["RSI"]) < 45
            ):

                exit_price = day_close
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

        # ==================================
        # EQUITY CALCULATION
        # ==================================

        if position is not None:

            market_value = (
                float(row["Close"])
                * position["qty"]
            )

            estimated_exit_fee = (
                market_value * cost_rate
            )

            equity = (
                cash
                + market_value
                - estimated_exit_fee
            )

        else:

            equity = cash

        equity_points.append({
            "Date": df.index[i],
            "Equity": equity
        })

    # ======================================
    # CLOSE FINAL OPEN POSITION
    # ======================================

    if position is not None:

        final_price = float(
            df["Close"].iloc[-1]
        )

        cash = finish_trade(
            position,
            final_price,
            "End of Test",
            cash,
            trades,
            df.index[-1],
            cost_rate
        )

        position = None

        equity_points[-1]["Equity"] = cash

    # ======================================
    # PERFORMANCE METRICS
    # ======================================

    trade_df = pd.DataFrame(trades)

    equity_df = pd.DataFrame(equity_points)

    # MAXIMUM DRAWDOWN

    values = equity_df["Equity"]

    peak = values.cummax()

    drawdown = (
        values / peak - 1
    ) * 100

    max_drawdown = float(
        drawdown.min()
    )

    # WIN RATE AND PROFIT FACTOR

    if not trade_df.empty:

        wins = trade_df[
            trade_df["P&L"] > 0
        ]

        losses = trade_df[
            trade_df["P&L"] < 0
        ]

        win_rate = (
            len(wins) / len(trade_df)
        ) * 100

        gross_profit = float(
            wins["P&L"].sum()
        )

        gross_loss = abs(
            float(losses["P&L"].sum())
        )

        if gross_loss > 0:

            profit_factor = (
                gross_profit / gross_loss
            )

        elif gross_profit > 0:

            profit_factor = float("inf")

        else:

            profit_factor = 0

        average_trade = float(
            trade_df["Return %"].mean()
        )

    else:

        win_rate = 0
        profit_factor = 0
        average_trade = 0

    # STRATEGY RETURN

    strategy_return = (
        cash / initial_capital - 1
    ) * 100

    # ======================================
    # BUY AND HOLD BENCHMARK
    # ======================================

    buy_hold_investment = (
        initial_capital
        * allocation_pct / 100
    )

    first_price = float(
        df["Close"].iloc[0]
    )

    last_price = float(
        df["Close"].iloc[-1]
    )

    buy_hold_shares = int(
        buy_hold_investment / first_price
    )

    actual_investment = (
        buy_hold_shares * first_price
    )

    entry_cost = (
        actual_investment * cost_rate
    )

    exit_value = (
        buy_hold_shares * last_price
    )

    exit_cost = (
        exit_value * cost_rate
    )

    buy_hold_final = (
        initial_capital
        - actual_investment
        - entry_cost
        + exit_value
        - exit_cost
    )

    buy_hold_return = (
        buy_hold_final / initial_capital - 1
    ) * 100

    # ======================================
    # RETURN RESULTS
    # ======================================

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

st.write(" | ".join(STOCKS.keys()))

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

    for i, (name, ticker) in enumerate(
        STOCKS.items()
    ):

        status.write(
            f"Testing {name}..."
        )

        try:

            data = get_data(
                ticker,
                period
            )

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

    status.success(
        "Backtesting completed!"
    )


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

        st.header(
            "🏆 Multi-Stock Performance Dashboard"
        )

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

                "Final Capital": round(
                    r["final_capital"], 2
                ),

                "Trades": r["trades"],

                "Win Rate %": round(
                    r["win_rate"], 2
                ),

                "Profit Factor": (
                    "Infinity"
                    if np.isinf(pf)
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

        a, b, c = st.columns(3)

        a.metric(
            "Stocks with Positive Returns",
            f"{profitable} / {len(summary)}"
        )

        b.metric(
            "Stocks Tested",
            len(summary)
        )

        avg_return = np.mean([
            x["Strategy Return %"]
            for x in summary
        ])

        c.metric(
            "Average Strategy Return",
            f"{avg_return:.2f}%"
        )

    # ======================================
    # DATA ERRORS
    # ======================================

    if errors:

        st.divider()

        st.subheader("⚠️ Data Errors")

        for name, error in errors.items():

            st.error(
                f"{name}: {error}"
            )

    # ======================================
    # INDIVIDUAL STOCK ANALYSIS
    # ======================================

    st.divider()

    st.header(
        "📊 Individual Stock Analysis"
    )

    selected = st.selectbox(
        "Select Stock",
        list(STOCKS.keys()),
        key="individual_stock_v11"
    )

    st.write(
        "Selected Stock:", selected
    )

    if result_period == period:

        if selected in results:

            item = results[selected]

            r = item["result"]

            st.subheader(
                f"{selected} Performance"
            )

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
                "Infinity"
                if np.isinf(pf)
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

            # ==================================
            # EQUITY CURVE
            # ==================================

            st.subheader(
                "Equity Curve"
            )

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
