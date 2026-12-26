
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go

# ==========================================
# KJ AI TRADER 11.4
# Educational Historical Backtesting Only
# ==========================================

st.set_page_config(
    page_title="KJ AI Trader 11.4",
    page_icon="📈",
    layout="wide"
)

st.title("📈 KJ AI Trader 11.4")
st.caption(
    "7-Stock Historical Backtesting | OLD vs NEW vs CONSISTENCY"
)

STOCKS = {
    "RELIANCE": "RELIANCE.NS",
    "LT": "LT.NS",
    "HDFC BANK": "HDFCBANK.NS",
    "SBI": "SBIN.NS",
    "TCS": "TCS.NS",
    "BHARTI AIRTEL": "BHARTIARTL.NS",
    "SUN PHARMA": "SUNPHARMA.NS"
}

PERIODS = {
    "1 Year": "1y",
    "2 Years": "2y",
    "5 Years": "5y",
    "10 Years": "10y"
}

# ==========================================
# SIDEBAR SETTINGS
# ==========================================

st.sidebar.header("⚙️ Backtest Settings")

period_name = st.sidebar.selectbox(
    "Historical Period",
    list(PERIODS.keys()),
    index=3
)

initial_capital = st.sidebar.number_input(
    "Starting Capital (₹)",
    min_value=10000,
    max_value=10000000,
    value=100000,
    step=10000
)

risk_percent = st.sidebar.slider(
    "Risk Per Trade (%)",
    min_value=0.25,
    max_value=3.0,
    value=1.0,
    step=0.25
)

max_allocation = st.sidebar.slider(
    "Maximum Capital Allocation (%)",
    min_value=5,
    max_value=100,
    value=20,
    step=5
)

cost_bps = st.sidebar.number_input(
    "Transaction Cost Per Side (BPS)",
    min_value=0,
    max_value=100,
    value=10,
    step=1
)

run_button = st.sidebar.button(
    "🚀 RUN 7-STOCK BACKTEST",
    type="primary",
    use_container_width=True
)

st.sidebar.divider()
st.sidebar.caption(
    "Educational research only. No live trading or order execution."
)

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

    high_low = df["High"] - df["Low"]

    high_close = (
        df["High"] - df["Close"].shift(1)
    ).abs()

    low_close = (
        df["Low"] - df["Close"].shift(1)
    ).abs()

    tr = pd.concat(
        [high_low, high_close, low_close],
        axis=1
    ).max(axis=1)

    df["ATR"] = tr.ewm(
        alpha=1/14, adjust=False
    ).mean()

    df["VolumeAvg"] = df["Volume"].rolling(20).mean()

    df["VolumeRatio"] = (
        df["Volume"] /
        df["VolumeAvg"].replace(0, np.nan)
    )

    plus_dm = df["High"].diff()
    minus_dm = -df["Low"].diff()

    plus_dm = plus_dm.where(
        (plus_dm > minus_dm) & (plus_dm > 0), 0
    )

    minus_dm = minus_dm.where(
        (minus_dm > plus_dm) & (minus_dm > 0), 0
    )

    plus_di = (
        100 * plus_dm.ewm(alpha=1/14, adjust=False).mean()
        / df["ATR"].replace(0, np.nan)
    )

    minus_di = (
        100 * minus_dm.ewm(alpha=1/14, adjust=False).mean()
        / df["ATR"].replace(0, np.nan)
    )

    dx = (
        100 * (plus_di - minus_di).abs()
        / (plus_di + minus_di).replace(0, np.nan)
    )

    df["ADX"] = dx.ewm(
        alpha=1/14, adjust=False
    ).mean()

    df["EMA50_Rising"] = df["EMA50"] > df["EMA50"].shift(5)

    df["ADX_Rising"] = df["ADX"] >= df["ADX"].shift(3)

    return df.replace([np.inf, -np.inf], np.nan).dropna()


# ==========================================
# DOWNLOAD DATA
# ==========================================

@st.cache_data(ttl=3600)
def download_stock_data(symbol, period):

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

    required = [
        "Open", "High", "Low", "Close", "Volume"
    ]

    if not all(col in df.columns for col in required):
        return pd.DataFrame()

    df = df[required].copy()

    for col in required:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    df = df.dropna()

    if len(df) < 220:
        return pd.DataFrame()

    return calculate_indicators(df)


# ==========================================
# STRATEGY SIGNALS
# ==========================================

def get_signals(df, strategy):

    if strategy == "OLD":

        buy = (
            (df["Close"] > df["EMA200"]) &
            (df["EMA20"] > df["EMA50"]) &
            (df["EMA50"] > df["EMA200"]) &
            (df["RSI"] >= 50) &
            (df["RSI"] <= 68) &
            (df["VolumeRatio"] >= 0.8)
        )

        exit_signal = (
            (df["Close"] < df["EMA20"]) |
            (df["RSI"] < 45)
        )

    elif strategy == "NEW":

        buy = (
            (df["Close"] > df["EMA200"]) &
            (df["Close"] > df["EMA50"]) &
            (df["EMA20"] > df["EMA50"]) &
            (df["EMA50"] > df["EMA200"]) &
            df["EMA50_Rising"] &
            (df["RSI"] >= 52) &
            (df["RSI"] <= 67) &
            (df["VolumeRatio"] >= 0.9) &
            (df["ADX"] >= 18)
        )

        below_ema20 = df["Close"] < df["EMA20"]

        two_below = (
            below_ema20 &
            below_ema20.shift(1).fillna(False)
        )

        exit_signal = (
            two_below |
            (df["RSI"] < 42)
        )

    else:

        buy = (
            (df["Close"] > df["EMA200"]) &
            (df["Close"] > df["EMA50"]) &
            (df["EMA20"] > df["EMA50"]) &
            (df["EMA50"] > df["EMA200"]) &
            df["EMA50_Rising"] &
            (df["RSI"] >= 53) &
            (df["RSI"] <= 68) &
            (df["VolumeRatio"] >= 0.9) &
            (df["ADX"] >= 20) &
            df["ADX_Rising"]
        )

        below_ema20 = df["Close"] < df["EMA20"]

        two_below = (
            below_ema20 &
            below_ema20.shift(1).fillna(False)
        )

        exit_signal = (
            (df["Close"] < df["EMA50"]) |
            two_below |
            (df["RSI"] < 40)
        )

    return buy.fillna(False), exit_signal.fillna(False)


# ==========================================
# BACKTEST ENGINE
# ==========================================

def run_backtest(
    df,
    strategy,
    capital,
    risk_pct,
    allocation_pct,
    cost_bps
):

    if df.empty or len(df) < 2:
        return None

    buy_signal, exit_signal = get_signals(
        df, strategy
    )

    cash = float(capital)
    position = 0
    entry_price = 0.0
    entry_fee = 0.0
    stop_price = 0.0
    target_price = 0.0
    highest_close = 0.0
    entry_date = None

    fee_rate = cost_bps / 10000

    trades = []
    equity_rows = []

    for i in range(1, len(df)):

        date = df.index[i]
        row = df.iloc[i]

        open_price = float(row["Open"])
        high_price = float(row["High"])
        low_price = float(row["Low"])
        close_price = float(row["Close"])
        atr = float(row["ATR"])

        previous_buy = bool(buy_signal.iloc[i - 1])
        current_exit = bool(exit_signal.iloc[i])

        # --------------------------
        # MANAGE OPEN POSITION
        # --------------------------

        if position > 0:

            exit_price = None
            exit_reason = None

            if strategy == "CONSISTENCY":

                # Trailing stop is based on previous
                # completed candle; no same-day lookahead.
                if i > 1:
                    previous_close = float(
                        df["Close"].iloc[i - 1]
                    )

                    previous_atr = float(
                        df["ATR"].iloc[i - 1]
                    )

                    highest_close = max(
                        highest_close, previous_close
                    )

                    new_stop = (
                        highest_close - 3 * previous_atr
                    )

                    stop_price = max(
                        stop_price, new_stop
                    )

            # Stop has priority if both levels
            # are touched in the same daily candle.
            if low_price <= stop_price:

                exit_price = min(
                    open_price, stop_price
                )

                exit_reason = "STOP LOSS"

            elif (
                strategy != "CONSISTENCY"
                and high_price >= target_price
            ):

                exit_price = max(
                    open_price, target_price
                )

                exit_reason = "TARGET"

            elif current_exit:

                exit_price = close_price
                exit_reason = "SIGNAL EXIT"

            if exit_price is not None:

                gross_value = position * exit_price
                exit_fee = gross_value * fee_rate

                cash += gross_value - exit_fee

                gross_pnl = (
                    exit_price - entry_price
                ) * position

                net_pnl = (
                    gross_pnl - entry_fee - exit_fee
                )

                trades.append({
                    "Entry Date": entry_date,
                    "Exit Date": date,
                    "Entry Price": round(entry_price, 2),
                    "Exit Price": round(exit_price, 2),
                    "Quantity": position,
                    "Gross P&L": round(gross_pnl, 2),
                    "Net P&L": round(net_pnl, 2),
                    "Return %": round(
                        net_pnl /
                        max(entry_price * position, 1) * 100,
                        2
                    ),
                    "Exit Reason": exit_reason
                })

                position = 0
                entry_price = 0.0
                entry_fee = 0.0
                stop_price = 0.0
                target_price = 0.0
                highest_close = 0.0
                entry_date = None

        # --------------------------
        # NEW ENTRY
        # --------------------------

        if position == 0 and previous_buy and atr > 0:

            entry = open_price

            stop_distance = (
                3 * atr if strategy == "CONSISTENCY"
                else 2 * atr
            )

            if stop_distance <= 0:
                stop_distance = 2 * atr

            risk_amount = cash * risk_pct / 100

            risk_quantity = int(
                risk_amount / stop_distance
            )

            allocation_amount = (
                cash * allocation_pct / 100
            )

            allocation_quantity = int(
                allocation_amount / (entry * (1 + fee_rate))
            )

            quantity = min(
                risk_quantity, allocation_quantity
            )

            if quantity > 0:

                purchase_value = quantity * entry
                buy_fee = purchase_value * fee_rate
                total_cost = purchase_value + buy_fee

                if total_cost <= cash:

                    cash -= total_cost

                    position = quantity
                    entry_price = entry
                    entry_fee = buy_fee
                    entry_date = date

                    stop_price = entry - stop_distance

                    target_price = (
                        entry + 2 * stop_distance
                    )

                    highest_close = entry

        # --------------------------
        # EQUITY TRACKING
        # --------------------------

        market_value = position * close_price

        estimated_exit_fee = (
            market_value * fee_rate
        )

        equity = (
            cash + market_value - estimated_exit_fee
        )

        equity_rows.append({
            "Date": date,
            "Equity": equity
        })

    # Close any remaining position at last close.
    if position > 0:

        last_date = df.index[-1]
        last_close = float(df["Close"].iloc[-1])

        gross_value = position * last_close
        exit_fee = gross_value * fee_rate

        cash += gross_value - exit_fee

        gross_pnl = (
            last_close - entry_price
        ) * position

        net_pnl = (
            gross_pnl - entry_fee - exit_fee
        )

        trades.append({
            "Entry Date": entry_date,
            "Exit Date": last_date,
            "Entry Price": round(entry_price, 2),
            "Exit Price": round(last_close, 2),
            "Quantity": position,
            "Gross P&L": round(gross_pnl, 2),
            "Net P&L": round(net_pnl, 2),
            "Return %": round(
                net_pnl /
                max(entry_price * position, 1) * 100,
                2
            ),
            "Exit Reason": "END OF DATA"
        })

        if equity_rows:
            equity_rows[-1]["Equity"] = cash

    equity_df = pd.DataFrame(equity_rows)

    if equity_df.empty:
        return None

    equity_df["Date"] = pd.to_datetime(
        equity_df["Date"]
    )

    equity_df = equity_df.set_index("Date")

    final_equity = float(cash)

    strategy_return = (
        final_equity / capital - 1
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

        if gross_loss > 0:
            profit_factor = gross_profit / gross_loss
        elif gross_profit > 0:
            profit_factor = float("inf")
        else:
            profit_factor = 0

        average_trade = trade_df["Net P&L"].mean()

    else:

        win_rate = 0
        profit_factor = 0
        average_trade = 0

    equity_series = equity_df["Equity"]

    running_max = equity_series.cummax()

    drawdown = (
        equity_series / running_max - 1
    ) * 100

    max_drawdown = float(drawdown.min())

    # Year-wise returns from year-end equity.
    yearly_equity = equity_series.resample("YE").last()

    yearly_returns = yearly_equity.pct_change() * 100

    if len(yearly_returns) > 0:
        first_year = yearly_equity.index[0]
        first_return = (
            yearly_equity.iloc[0] / capital - 1
        ) * 100

        yearly_returns.iloc[0] = first_return

    yearly_df = pd.DataFrame({
        "Year": yearly_returns.index.year,
        "Return %": yearly_returns.values
    })

    yearly_df = yearly_df.dropna()

    positive_years = int(
        (yearly_df["Return %"] > 0).sum()
    )

    total_years = len(yearly_df)

    buy_hold_return = (
        float(df["Close"].iloc[-1]) /
        float(df["Close"].iloc[0]) - 1
    ) * 100

    return {
        "final_capital": final_equity,
        "strategy_return": strategy_return,
        "buy_hold_return": buy_hold_return,
        "trades": len(trade_df),
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "max_drawdown": max_drawdown,
        "average_trade": average_trade,
        "positive_years": positive_years,
        "total_years": total_years,
        "yearly": yearly_df,
        "equity": equity_df,
        "drawdown": drawdown,
        "trade_history": trade_df
    }


# ==========================================
# RUN ALL BACKTESTS
# ==========================================

if run_button:

    st.session_state["kj114_results"] = {}
    st.session_state["kj114_errors"] = {}
    st.session_state["kj114_period"] = period_name
    st.session_state["kj114_settings"] = {
        "capital": initial_capital,
        "risk": risk_percent,
        "allocation": max_allocation,
        "cost": cost_bps
    }

    progress = st.progress(0)
    status = st.empty()

    results = {}
    errors = {}

    strategies = [
        "OLD",
        "NEW",
        "CONSISTENCY"
    ]

    stock_items = list(STOCKS.items())
    total = len(stock_items)

    for number, (stock_name, symbol) in enumerate(
        stock_items, start=1
    ):

        status.write(
            f"Downloading and testing {stock_name}..."
        )

        try:

            data = download_stock_data(
                symbol,
                PERIODS[period_name]
            )

            if data.empty:
                errors[stock_name] = (
                    "Insufficient or unavailable historical data"
                )
                progress.progress(number / total)
                continue

            stock_results = {}

            for strategy in strategies:

                result = run_backtest(
                    data,
                    strategy,
                    initial_capital,
                    risk_percent,
                    max_allocation,
                    cost_bps
                )

                stock_results[strategy] = result

            results[stock_name] = {
                "data": data,
                "strategies": stock_results
            }

        except Exception as error:

            errors[stock_name] = str(error)

        progress.progress(number / total)

    st.session_state["kj114_results"] = results
    st.session_state["kj114_errors"] = errors

    status.success("Backtesting completed.")

# ==========================================
# DISPLAY RESULTS
# ==========================================

results = st.session_state.get(
    "kj114_results", {}
)

errors = st.session_state.get(
    "kj114_errors", {}
)

result_period = st.session_state.get(
    "kj114_period"
)

if not results:

    st.info(
        "Click RUN 7-STOCK BACKTEST in the sidebar to begin."
    )

    if errors:
        st.error(errors)

else:

    st.divider()

    st.header("📊 Multi-Stock Performance Dashboard")

    rows = []

    for stock_name, item in results.items():

        for strategy in [
            "OLD", "NEW", "CONSISTENCY"
        ]:

            r = item["strategies"].get(strategy)

            if r is None:
                continue

            rows.append({
                "Stock": stock_name,
                "Strategy": strategy,
                "Return %": round(
                    r["strategy_return"], 2
                ),
                "Buy & Hold %": round(
                    r["buy_hold_return"], 2
                ),
                "Trades": r["trades"],
                "Win Rate %": round(
                    r["win_rate"], 2
                ),
                "Profit Factor": round(
                    r["profit_factor"], 2
                ) if np.isfinite(r["profit_factor"]) else "∞",
                "Max Drawdown %": round(
                    r["max_drawdown"], 2
                ),
                "Positive Years": (
                    f'{r["positive_years"]}/'
                    f'{r["total_years"]}'
                )
            })

    summary_df = pd.DataFrame(rows)

    st.dataframe(
        summary_df,
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------
    # STRATEGY AVERAGES
    # --------------------------------------

    st.subheader("📈 Strategy Average Returns")

    average_data = (
        summary_df.groupby("Strategy")["Return %"]
        .mean()
        .reindex(["OLD", "NEW", "CONSISTENCY"])
    )

    cols = st.columns(3)

    for col, strategy in zip(
        cols, ["OLD", "NEW", "CONSISTENCY"]
    ):

        value = average_data.get(strategy, 0)

        col.metric(
            f"{strategy} Average Return",
            f"{value:.2f}%"
        )

    fig_avg = go.Figure()

    fig_avg.add_trace(
        go.Bar(
            x=average_data.index,
            y=average_data.values,
            text=[
                f"{v:.2f}%" for v in average_data.values
            ],
            textposition="outside"
        )
    )

    fig_avg.update_layout(
        title="Average Return Comparison",
        yaxis_title="Return (%)",
        height=400
    )

    st.plotly_chart(
        fig_avg,
        use_container_width=True
    )

    # --------------------------------------
    # POSITIVE STOCK COUNT
    # --------------------------------------

    st.subheader("✅ Positive Return Stocks")

    for strategy in [
        "OLD", "NEW", "CONSISTENCY"
    ]:

        subset = summary_df[
            summary_df["Strategy"] == strategy
        ]

        positive = int(
            (subset["Return %"] > 0).sum()
        )

        st.write(
            f"**{strategy}:** {positive} / {len(subset)} stocks positive"
        )

    # --------------------------------------
    # YEARLY CONSISTENCY
    # --------------------------------------

    st.divider()
    st.header("📅 Year-wise Consistency Analysis")

    yearly_rows = []

    for stock_name, item in results.items():

        for strategy in [
            "OLD", "NEW", "CONSISTENCY"
        ]:

            r = item["strategies"].get(strategy)

            if r is None or r["yearly"].empty:
                continue

            yearly = r["yearly"].copy()

            for _, year_row in yearly.iterrows():

                yearly_rows.append({
                    "Stock": stock_name,
                    "Strategy": strategy,
                    "Year": int(year_row["Year"]),
                    "Return %": round(
                        float(year_row["Return %"]), 2
                    )
                })

    yearly_all = pd.DataFrame(yearly_rows)

    if not yearly_all.empty:

        selected_year_strategy = st.selectbox(
            "Select Strategy for Year-wise Analysis",
            ["OLD", "NEW", "CONSISTENCY"],
            index=2,
            key="kj114_year_strategy"
        )

        yearly_view = yearly_all[
            yearly_all["Strategy"] ==
            selected_year_strategy
        ]

        st.dataframe(
            yearly_view,
            use_container_width=True,
            hide_index=True
        )

        if not yearly_view.empty:

            yearly_average = (
                yearly_view.groupby("Year")["Return %"]
                .mean()
                .reset_index()
            )

            fig_year = go.Figure()

            fig_year.add_trace(
                go.Bar(
                    x=yearly_average["Year"].astype(str),
                    y=yearly_average["Return %"],
                    text=[
                        f"{v:.2f}%"
                        for v in yearly_average["Return %"]
                    ],
                    textposition="outside"
                )
            )

            fig_year.update_layout(
                title=f"{selected_year_strategy} Average Yearly Returns",
                yaxis_title="Return (%)",
                height=400
            )

            st.plotly_chart(
                fig_year,
                use_container_width=True
            )

    # --------------------------------------
    # SECTOR ANALYSIS
    # --------------------------------------

    st.divider()
    st.header("🏭 Sector Analysis")

    sectors = {
        "RELIANCE": "Energy",
        "LT": "Engineering",
        "HDFC BANK": "Private Banking",
        "SBI": "PSU Banking",
        "TCS": "IT",
        "BHARTI AIRTEL": "Telecom",
        "SUN PHARMA": "Pharma"
    }

    sector_rows = []

    for stock_name, item in results.items():

        strategy_result = item["strategies"].get(
            "CONSISTENCY"
        )

        if strategy_result is not None:

            sector_rows.append({
                "Sector": sectors.get(
                    stock_name, "Other"
                ),
                "Stock": stock_name,
                "Return %": round(
                    strategy_result["strategy_return"], 2
                ),
                "Profit Factor": round(
                    strategy_result["profit_factor"], 2
                ) if np.isfinite(
                    strategy_result["profit_factor"]
                ) else "∞",
                "Max Drawdown %": round(
                    strategy_result["max_drawdown"], 2
                )
            })

    sector_df = pd.DataFrame(sector_rows)

    if not sector_df.empty:

        st.dataframe(
            sector_df,
            use_container_width=True,
            hide_index=True
        )

    # --------------------------------------
    # INDIVIDUAL STOCK ANALYSIS
    # --------------------------------------

    st.divider()
    st.header("🔍 Individual Stock Analysis")

    selected = st.selectbox(
        "Select Stock",
        list(results.keys()),
        key="kj114_individual_stock"
    )

    selected_strategy = st.selectbox(
        "Select Strategy",
        ["OLD", "NEW", "CONSISTENCY"],
        index=2,
        key="kj114_individual_strategy"
    )

    item = results[selected]

    r = item["strategies"].get(
        selected_strategy
    )

    if r is not None:

        st.subheader(
            f"{selected} - {selected_strategy}"
        )

        metrics = st.columns(4)

        metrics[0].metric(
            "Strategy Return",
            f'{r["strategy_return"]:.2f}%'
        )

        metrics[1].metric(
            "Buy & Hold Return",
            f'{r["buy_hold_return"]:.2f}%'
        )

        metrics[2].metric(
            "Profit Factor",
            f'{r["profit_factor"]:.2f}'
            if np.isfinite(r["profit_factor"])
            else "∞"
        )

        metrics[3].metric(
            "Maximum Drawdown",
            f'{r["max_drawdown"]:.2f}%'
        )

        metrics2 = st.columns(4)

        metrics2[0].metric(
            "Total Trades",
            r["trades"]
        )

        metrics2[1].metric(
            "Win Rate",
            f'{r["win_rate"]:.2f}%'
        )

        metrics2[2].metric(
            "Positive Years",
            f'{r["positive_years"]}/{r["total_years"]}'
        )

        metrics2[3].metric(
            "Average Trade P&L",
            f'₹{r["average_trade"]:,.2f}'
        )

        # Equity Curve

        st.subheader("📈 Equity Curve")

        equity_fig = go.Figure()

        equity_fig.add_trace(
            go.Scatter(
                x=r["equity"].index,
                y=r["equity"]["Equity"],
                mode="lines",
                name="Strategy Equity"
            )
        )

        equity_fig.add_hline(
            y=initial_capital,
            line_dash="dash",
            annotation_text="Starting Capital"
        )

        equity_fig.update_layout(
            yaxis_title="Capital (₹)",
            height=400
        )

        st.plotly_chart(
            equity_fig,
            use_container_width=True
        )

        # Drawdown

        st.subheader("📉 Drawdown")

        dd_fig = go.Figure()

        dd_fig.add_trace(
            go.Scatter(
                x=r["drawdown"].index,
                y=r["drawdown"].values,
                mode="lines",
                fill="tozeroy",
                name="Drawdown"
            )
        )

        dd_fig.update_layout(
            yaxis_title="Drawdown (%)",
            height=300
        )

        st.plotly_chart(
            dd_fig,
            use_container_width=True
        )

        # Trade History

        st.subheader("📋 Trade History")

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
                file_name=(
                    f"{selected}_{selected_strategy}_trades.csv"
                ),
                mime="text/csv"
            )

        else:

            st.info(
                "No completed trades for this stock and strategy."
            )

# ==========================================
# ERRORS
# ==========================================

if errors:

    st.divider()
    st.subheader("⚠️ Stocks with Data / Backtest Errors")

    for stock_name, message in errors.items():

        st.warning(
            f"{stock_name}: {message}"
        )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "KJ AI Trader 11.4 | Historical research and paper backtesting only. "
    "Backtested results do not predict future performance."
)
