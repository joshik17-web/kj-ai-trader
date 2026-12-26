
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go

st.set_page_config(page_title="KJ AI Trader 11.8", page_icon="📈", layout="wide")
st.title("📈 KJ AI Trader 11.8")
st.caption("Automated 4-Stock Historical Research | Stock Consistency + Year-wise Analysis + One-Click Copy Report")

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
    "10 Years": "10y"
}

STRATEGIES = ["OLD", "NEW", "HYBRID"]

st.sidebar.header("⚙️ Historical Backtest Settings")

period_name = st.sidebar.selectbox(
    "Historical Period", list(PERIODS), index=3
)

capital = st.sidebar.number_input(
    "Combined Starting Capital (₹)",
    10000, 10000000, 100000, 10000
)

risk_pct = st.sidebar.slider(
    "Risk Per Trade (%)", 0.25, 3.0, 1.0, 0.25
)

allocation_pct = st.sidebar.slider(
    "Maximum Allocation Per Stock (%)", 5, 50, 20, 5
)

cost_bps = st.sidebar.number_input(
    "Transaction Cost Per Side (BPS)", 0, 100, 10, 1
)

run_button = st.sidebar.button(
    "🚀 RUN COMPLETE 4-STOCK RESEARCH",
    type="primary",
    use_container_width=True
)

st.sidebar.caption(
    "Historical research only. No live orders or brokerage connection. "
    "Current-year results may be partial."
)


# ==========================================
# INDICATORS
# ==========================================

def calculate_indicators(df):

    df = df.copy()

    for span in (20, 50, 200):
        df[f"EMA{span}"] = df["Close"].ewm(
            span=span, adjust=False
        ).mean()

    delta = df["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1/14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI"] = 100 - 100 / (1 + rs)

    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - df["Close"].shift()).abs(),
        (df["Low"] - df["Close"].shift()).abs()
    ], axis=1).max(axis=1)

    df["ATR"] = tr.ewm(alpha=1/14, adjust=False).mean()

    volume_avg = df["Volume"].rolling(20).mean()
    df["VolumeRatio"] = df["Volume"] / volume_avg.replace(0, np.nan)

    up_move = df["High"].diff()
    down_move = -df["Low"].diff()

    plus_dm = up_move.where(
        (up_move > down_move) & (up_move > 0), 0.0
    )

    minus_dm = down_move.where(
        (down_move > up_move) & (down_move > 0), 0.0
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

    df["ADX"] = dx.ewm(alpha=1/14, adjust=False).mean()

    df["EMA50_Rising"] = df["EMA50"] > df["EMA50"].shift(5)

    return df.replace(
        [np.inf, -np.inf], np.nan
    ).dropna()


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

    required = ["Open", "High", "Low", "Close", "Volume"]

    if not all(col in df.columns for col in required):
        return pd.DataFrame()

    df = df[required].copy()

    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna()

    if len(df) < 220:
        return pd.DataFrame()

    return calculate_indicators(df)


# ==========================================
# STRATEGY SIGNALS
# ==========================================

def get_signals(df, strategy):

    below20 = df["Close"] < df["EMA20"]

    two_below20 = (
        below20 & below20.shift(1).fillna(False)
    )

    consistency_exit = (
        (df["Close"] < df["EMA50"]) |
        two_below20 |
        (df["RSI"] < 40)
    )

    if strategy == "OLD":

        buy = (
            (df["Close"] > df["EMA200"]) &
            (df["EMA20"] > df["EMA50"]) &
            (df["EMA50"] > df["EMA200"]) &
            df["RSI"].between(50, 68) &
            (df["VolumeRatio"] >= 0.8)
        )

        exit_signal = below20 | (df["RSI"] < 45)

    elif strategy == "NEW":

        buy = (
            (df["Close"] > df["EMA200"]) &
            (df["Close"] > df["EMA50"]) &
            (df["EMA20"] > df["EMA50"]) &
            (df["EMA50"] > df["EMA200"]) &
            df["EMA50_Rising"] &
            df["RSI"].between(52, 67) &
            (df["VolumeRatio"] >= 0.9) &
            (df["ADX"] >= 18)
        )

        exit_signal = two_below20 | (df["RSI"] < 42)

    else:

        buy = (
            (df["Close"] > df["EMA200"]) &
            (df["Close"] > df["EMA50"]) &
            (df["EMA20"] > df["EMA50"]) &
            (df["EMA50"] > df["EMA200"]) &
            df["EMA50_Rising"] &
            df["RSI"].between(52, 67) &
            (df["VolumeRatio"] >= 0.9) &
            (df["ADX"] >= 18)
        )

        exit_signal = consistency_exit

    return buy.fillna(False), exit_signal.fillna(False)


# ==========================================
# RESULT SUMMARY
# ==========================================

def summarize_backtest(
    equity, trades, starting_capital, buy_hold_return, yearly
):

    if equity.empty:
        return None

    final_equity = float(equity["Equity"].iloc[-1])

    total_return = (
        final_equity / starting_capital - 1
    ) * 100

    trade_df = pd.DataFrame(trades)

    if not trade_df.empty:

        wins = trade_df[trade_df["Net P&L"] > 0]
        losses = trade_df[trade_df["Net P&L"] < 0]

        win_rate = len(wins) / len(trade_df) * 100

        gross_profit = float(wins["Net P&L"].sum())
        gross_loss = abs(float(losses["Net P&L"].sum()))

        profit_factor = (
            gross_profit / gross_loss
            if gross_loss > 0
            else (float("inf") if gross_profit > 0 else 0.0)
        )

        avg_trade = float(trade_df["Net P&L"].mean())

    else:

        win_rate = 0.0
        profit_factor = 0.0
        avg_trade = 0.0

    drawdown = (
        equity["Equity"] / equity["Equity"].cummax() - 1
    ) * 100

    positive_years = (
        int((yearly["Return %"] > 0).sum())
        if not yearly.empty else 0
    )

    return {
        "final_capital": final_equity,
        "strategy_return": total_return,
        "buy_hold_return": buy_hold_return,
        "trades": len(trade_df),
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "max_drawdown": float(drawdown.min()),
        "average_trade": avg_trade,
        "positive_years": positive_years,
        "total_years": len(yearly),
        "yearly": yearly,
        "equity": equity,
        "drawdown": drawdown,
        "trade_history": trade_df,
    }


def make_yearly(equity, starting_capital):

    yearly_equity = equity["Equity"].resample("YE").last()

    yearly_returns = yearly_equity.pct_change() * 100

    if len(yearly_returns):
        yearly_returns.iloc[0] = (
            yearly_equity.iloc[0] / starting_capital - 1
        ) * 100

    return pd.DataFrame({
        "Year": yearly_returns.index.year,
        "Return %": yearly_returns.values
    }).dropna()


# ==========================================
# INDIVIDUAL STOCK BACKTEST
# ==========================================

def run_single_stock_backtest(
    df, strategy, starting_capital, risk, allocation, bps
):

    if df.empty or len(df) < 2:
        return None

    buy_signal, exit_signal = get_signals(df, strategy)

    cash = float(starting_capital)
    qty = 0

    entry_price = 0.0
    entry_fee = 0.0
    stop_price = 0.0
    target_price = 0.0
    highest_close = 0.0

    entry_date = None
    fee_rate = bps / 10000

    trades = []
    equity_rows = []

    trailing = strategy == "HYBRID"

    for i in range(1, len(df)):

        date, row = df.index[i], df.iloc[i]

        op, hi, lo, close, atr = map(
            float,
            [
                row["Open"],
                row["High"],
                row["Low"],
                row["Close"],
                row["ATR"]
            ]
        )

        previous_buy = bool(buy_signal.iloc[i - 1])
        current_exit = bool(exit_signal.iloc[i])

        closed_today = False

        if qty > 0:

            if trailing and i > 1:

                prev_close = float(df["Close"].iloc[i - 1])
                prev_atr = float(df["ATR"].iloc[i - 1])

                highest_close = max(highest_close, prev_close)

                stop_price = max(
                    stop_price,
                    highest_close - 3 * prev_atr
                )

            exit_price = None
            reason = None

            if lo <= stop_price:

                exit_price = min(op, stop_price)
                reason = "STOP / TRAILING STOP"

            elif not trailing and hi >= target_price:

                exit_price = max(op, target_price)
                reason = "TARGET"

            elif current_exit:

                exit_price = close
                reason = "SIGNAL EXIT"

            if exit_price is not None:

                proceeds = qty * exit_price
                exit_fee = proceeds * fee_rate

                cash += proceeds - exit_fee

                gross_pnl = (
                    exit_price - entry_price
                ) * qty

                net_pnl = (
                    gross_pnl - entry_fee - exit_fee
                )

                trades.append({
                    "Stock": "Individual",
                    "Entry Date": entry_date,
                    "Exit Date": date,
                    "Entry Price": round(entry_price, 2),
                    "Exit Price": round(exit_price, 2),
                    "Quantity": qty,
                    "Gross P&L": round(gross_pnl, 2),
                    "Net P&L": round(net_pnl, 2),
                    "Return %": round(
                        net_pnl / max(entry_price * qty, 1) * 100,
                        2
                    ),
                    "Exit Reason": reason,
                })

                qty = 0
                entry_price = 0.0
                entry_fee = 0.0
                stop_price = 0.0
                target_price = 0.0
                highest_close = 0.0
                entry_date = None

                closed_today = True

        if qty == 0 and not closed_today and previous_buy and atr > 0:

            entry = op
            stop_distance = (3 if trailing else 2) * atr

            risk_amount = cash * risk / 100

            risk_qty = (
                int(risk_amount / stop_distance)
                if stop_distance > 0 else 0
            )

            allocation_amount = cash * allocation / 100

            allocation_qty = (
                int(allocation_amount / (entry * (1 + fee_rate)))
                if entry > 0 else 0
            )

            new_qty = min(risk_qty, allocation_qty)

            if new_qty > 0:

                purchase_value = new_qty * entry
                buy_fee = purchase_value * fee_rate

                if purchase_value + buy_fee <= cash:

                    cash -= purchase_value + buy_fee

                    qty = new_qty
                    entry_price = entry
                    entry_fee = buy_fee
                    entry_date = date

                    stop_price = entry - stop_distance

                    target_price = (
                        entry + 2 * stop_distance
                        if not trailing else 0.0
                    )

                    highest_close = entry

        equity_rows.append({
            "Date": date,
            "Equity": cash + qty * close
        })

    if qty > 0:

        last_date = df.index[-1]
        last_close = float(df["Close"].iloc[-1])

        proceeds = qty * last_close
        exit_fee = proceeds * fee_rate

        cash += proceeds - exit_fee

        gross_pnl = (
            last_close - entry_price
        ) * qty

        net_pnl = (
            gross_pnl - entry_fee - exit_fee
        )

        trades.append({
            "Stock": "Individual",
            "Entry Date": entry_date,
            "Exit Date": last_date,
            "Entry Price": round(entry_price, 2),
            "Exit Price": round(last_close, 2),
            "Quantity": qty,
            "Gross P&L": round(gross_pnl, 2),
            "Net P&L": round(net_pnl, 2),
            "Return %": round(
                net_pnl / max(entry_price * qty, 1) * 100,
                2
            ),
            "Exit Reason": "END OF DATA",
        })

        if equity_rows:
            equity_rows[-1]["Equity"] = cash

    equity = pd.DataFrame(equity_rows)

    if equity.empty:
        return None

    equity["Date"] = pd.to_datetime(equity["Date"])
    equity = equity.set_index("Date")

    yearly = make_yearly(equity, starting_capital)

    buy_hold = (
        float(df["Close"].iloc[-1]) /
        float(df["Close"].iloc[0]) - 1
    ) * 100

    return summarize_backtest(
        equity, trades, starting_capital, buy_hold, yearly
    )


# ==========================================
# COMBINED PORTFOLIO BACKTEST
# ==========================================

def run_combined_portfolio(
    data_map, strategy, starting_capital, risk, allocation, bps
):

    if not data_map:
        return None

    prepared = {}
    all_dates = set()

    for stock, df in data_map.items():

        if df.empty or len(df) < 2:
            continue

        buy, sell = get_signals(df, strategy)

        prepared[stock] = {
            "df": df,
            "buy": buy,
            "sell": sell
        }

        all_dates.update(df.index[1:])

    dates = sorted(all_dates)

    if not dates:
        return None

    cash = float(starting_capital)
    positions = {}
    trades = []
    equity_rows = []

    fee_rate = bps / 10000
    max_positions = len(prepared)

    for date in dates:

        todays = {}

        for stock, item in prepared.items():

            df = item["df"]

            if date in df.index:

                idx = df.index.get_loc(date)

                if isinstance(idx, slice) or not isinstance(
                    idx, (int, np.integer)
                ):
                    continue

                todays[stock] = (idx, df.iloc[idx])

        closed_today = set()

        for stock in list(positions):

            if stock not in todays:
                continue

            idx, row = todays[stock]
            pos = positions[stock]

            op, hi, lo, close = map(
                float,
                [
                    row["Open"],
                    row["High"],
                    row["Low"],
                    row["Close"]
                ]
            )

            item = prepared[stock]
            sell_today = bool(item["sell"].iloc[idx])

            if pos["trailing"] and idx > 1:

                prev_close = float(
                    item["df"]["Close"].iloc[idx - 1]
                )

                prev_atr = float(
                    item["df"]["ATR"].iloc[idx - 1]
                )

                pos["highest_close"] = max(
                    pos["highest_close"], prev_close
                )

                pos["stop"] = max(
                    pos["stop"],
                    pos["highest_close"] - 3 * prev_atr
                )

            exit_price = None
            reason = None

            if lo <= pos["stop"]:

                exit_price = min(op, pos["stop"])
                reason = "STOP / TRAILING STOP"

            elif not pos["trailing"] and hi >= pos["target"]:

                exit_price = max(op, pos["target"])
                reason = "TARGET"

            elif sell_today:

                exit_price = close
                reason = "SIGNAL EXIT"

            if exit_price is not None:

                proceeds = pos["qty"] * exit_price
                exit_fee = proceeds * fee_rate

                cash += proceeds - exit_fee

                gross_pnl = (
                    exit_price - pos["entry_price"]
                ) * pos["qty"]

                net_pnl = (
                    gross_pnl - pos["entry_fee"] - exit_fee
                )

                trades.append({
                    "Stock": stock,
                    "Entry Date": pos["entry_date"],
                    "Exit Date": date,
                    "Entry Price": round(pos["entry_price"], 2),
                    "Exit Price": round(exit_price, 2),
                    "Quantity": pos["qty"],
                    "Gross P&L": round(gross_pnl, 2),
                    "Net P&L": round(net_pnl, 2),
                    "Return %": round(
                        net_pnl / max(
                            pos["entry_price"] * pos["qty"], 1
                        ) * 100,
                        2
                    ),
                    "Exit Reason": reason,
                })

                del positions[stock]
                closed_today.add(stock)

        for stock in prepared:

            if (
                stock in positions
                or stock in closed_today
                or stock not in todays
            ):
                continue

            idx, row = todays[stock]

            if idx < 1:
                continue

            item = prepared[stock]

            if not bool(item["buy"].iloc[idx - 1]):
                continue

            op = float(row["Open"])
            atr = float(row["ATR"])

            if (
                op <= 0 or atr <= 0 or cash <= 0
                or len(positions) >= max_positions
            ):
                continue

            trailing = strategy == "HYBRID"

            stop_distance = (3 if trailing else 2) * atr

            portfolio_equity = cash

            for held_stock, held_pos in positions.items():

                held_df = prepared[held_stock]["df"]

                if held_stock in todays:

                    held_idx = todays[held_stock][0]

                    held_close = float(
                        held_df["Close"].iloc[max(0, held_idx - 1)]
                    )

                else:

                    available = held_df.loc[:date, "Close"]

                    held_close = (
                        float(available.iloc[-1])
                        if not available.empty
                        else float(held_df["Close"].iloc[0])
                    )

                portfolio_equity += held_pos["qty"] * held_close

            risk_amount = portfolio_equity * risk / 100

            risk_qty = (
                int(risk_amount / stop_distance)
                if stop_distance > 0 else 0
            )

            allocation_amount = portfolio_equity * allocation / 100

            allocation_qty = int(
                allocation_amount / (op * (1 + fee_rate))
            )

            qty = min(risk_qty, allocation_qty)

            purchase_value = qty * op
            buy_fee = purchase_value * fee_rate

            if qty > 0 and purchase_value + buy_fee <= cash:

                cash -= purchase_value + buy_fee

                positions[stock] = {
                    "qty": qty,
                    "entry_price": op,
                    "entry_fee": buy_fee,
                    "entry_date": date,
                    "stop": op - stop_distance,
                    "target": (
                        op + 2 * stop_distance
                        if not trailing else 0.0
                    ),
                    "highest_close": op,
                    "trailing": trailing,
                }

        market_value = 0.0

        for stock, pos in positions.items():

            if stock in todays:

                mark = float(todays[stock][1]["Close"])

            else:

                mark = float(
                    prepared[stock]["df"]["Close"].loc[:date].iloc[-1]
                )

            market_value += pos["qty"] * mark

        equity_rows.append({
            "Date": date,
            "Equity": cash + market_value
        })

    for stock in list(positions):

        pos = positions[stock]
        df = prepared[stock]["df"]

        last_date = df.index[-1]
        last_close = float(df["Close"].iloc[-1])

        proceeds = pos["qty"] * last_close
        exit_fee = proceeds * fee_rate

        cash += proceeds - exit_fee

        gross_pnl = (
            last_close - pos["entry_price"]
        ) * pos["qty"]

        net_pnl = (
            gross_pnl - pos["entry_fee"] - exit_fee
        )

        trades.append({
            "Stock": stock,
            "Entry Date": pos["entry_date"],
            "Exit Date": last_date,
            "Entry Price": round(pos["entry_price"], 2),
            "Exit Price": round(last_close, 2),
            "Quantity": pos["qty"],
            "Gross P&L": round(gross_pnl, 2),
            "Net P&L": round(net_pnl, 2),
            "Return %": round(
                net_pnl / max(
                    pos["entry_price"] * pos["qty"], 1
                ) * 100,
                2
            ),
            "Exit Reason": "END OF DATA",
        })

    if equity_rows:
        equity_rows[-1]["Equity"] = cash

    equity = pd.DataFrame(equity_rows)

    if equity.empty:
        return None

    equity["Date"] = pd.to_datetime(equity["Date"])

    equity = (
        equity.drop_duplicates("Date")
        .set_index("Date")
        .sort_index()
    )

    yearly = make_yearly(equity, starting_capital)

    bh_returns = []

    for stock, item in prepared.items():

        df = item["df"]

        bh_returns.append(
            float(df["Close"].iloc[-1]) /
            float(df["Close"].iloc[0]) - 1
        )

    buy_hold = (
        float(np.mean(bh_returns) * 100)
        if bh_returns else 0.0
    )

    return summarize_backtest(
        equity, trades, starting_capital, buy_hold, yearly
    )


# ==========================================
# RESULT ROW
# ==========================================

def result_row(stock, strategy, result):

    return {
        "Stock": stock,
        "Strategy": strategy,
        "Return %": round(result["strategy_return"], 2),
        "Buy & Hold Reference %": round(
            result["buy_hold_return"], 2
        ),
        "Trades": result["trades"],
        "Win Rate %": round(result["win_rate"], 2),
        "Profit Factor": (
            round(result["profit_factor"], 2)
            if np.isfinite(result["profit_factor"])
            else "∞"
        ),
        "Max Drawdown %": round(result["max_drawdown"], 2),
        "Positive Years": (
            f'{result["positive_years"]}/{result["total_years"]}'
        ),
    }


# ==========================================
# RUN RESEARCH
# ==========================================

if run_button:

    st.session_state["kj118_results"] = {}
    st.session_state["kj118_errors"] = {}
    st.session_state["kj118_portfolios"] = {}

    st.session_state["kj118_period"] = period_name
    st.session_state["kj118_capital"] = capital
    st.session_state["kj118_risk"] = risk_pct
    st.session_state["kj118_allocation"] = allocation_pct
    st.session_state["kj118_cost"] = cost_bps

    progress = st.progress(0)
    status = st.empty()

    downloaded = {}
    errors = {}

    for number, (stock, symbol) in enumerate(
        STOCKS.items(), start=1
    ):

        status.write(
            f"Downloading historical data for {stock}..."
        )

        try:

            data = download_stock_data(
                symbol, PERIODS[period_name]
            )

            if data.empty:

                errors[stock] = (
                    "Insufficient or unavailable historical data"
                )

            else:

                downloaded[stock] = data

        except Exception as exc:

            errors[stock] = str(exc)

        progress.progress(number / len(STOCKS))

    stock_results = {}

    for stock, data in downloaded.items():

        stock_results[stock] = {
            strategy: run_single_stock_backtest(
                data,
                strategy,
                capital,
                risk_pct,
                allocation_pct,
                cost_bps
            )
            for strategy in STRATEGIES
        }

    portfolio_results = {
        strategy: run_combined_portfolio(
            downloaded,
            strategy,
            capital,
            risk_pct,
            allocation_pct,
            cost_bps
        )
        for strategy in STRATEGIES
    }

    st.session_state["kj118_results"] = stock_results
    st.session_state["kj118_portfolios"] = portfolio_results
    st.session_state["kj118_errors"] = errors

    status.success("Historical backtesting completed.")


# ==========================================
# LOAD RESULTS
# ==========================================

results = st.session_state.get("kj118_results", {})
portfolios = st.session_state.get("kj118_portfolios", {})
errors = st.session_state.get("kj118_errors", {})

if not results:

    st.info(
        "Choose a historical period and settings, "
        "then tap RUN COMPLETE 4-STOCK RESEARCH."
    )

else:

    capital = st.session_state.get("kj118_capital", capital)
    risk_pct = st.session_state.get("kj118_risk", risk_pct)
    allocation_pct = st.session_state.get(
        "kj118_allocation", allocation_pct
    )
    cost_bps = st.session_state.get("kj118_cost", cost_bps)

    st.divider()
    st.header("📊 Individual Stock Results")

    rows = []

    for stock, strategy_results in results.items():

        for strategy in STRATEGIES:

            result = strategy_results.get(strategy)

            if result is not None:

                rows.append(
                    result_row(stock, strategy, result)
                )

    summary = pd.DataFrame(rows)

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "📥 Download Individual Summary CSV",
        summary.to_csv(index=False).encode("utf-8-sig"),
        "kj_trader_11_8_individual_summary.csv",
        "text/csv",
    )

    # ==========================================
    # STOCK CONSISTENCY
    # ==========================================

    st.subheader(
        "🏅 Stock Consistency Overview — All Stocks Automatically"
    )

    consistency_rows = []
    stock_year_rows = []

    for stock, strategy_results in results.items():

        stock_positive = 0
        stock_total = 0

        stock_pfs = []
        stock_dds = []
        stock_returns = []

        for strategy in STRATEGIES:

            r = strategy_results.get(strategy)

            if r is None:
                continue

            stock_positive += int(r["positive_years"])
            stock_total += int(r["total_years"])

            if np.isfinite(r["profit_factor"]):
                stock_pfs.append(float(r["profit_factor"]))

            stock_dds.append(float(r["max_drawdown"]))
            stock_returns.append(float(r["strategy_return"]))

            if not r["yearly"].empty:

                for _, yr in r["yearly"].iterrows():

                    stock_year_rows.append({
                        "Stock": stock,
                        "Strategy": strategy,
                        "Year": int(yr["Year"]),
                        "Yearly Return %": round(
                            float(yr["Return %"]), 2
                        ),
                    })

        consistency_rows.append({

            "Stock": stock,

            "Positive Years Across Strategies": (
                f"{stock_positive}/{stock_total}"
            ),

            "Positive-Year Rate %": round(
                stock_positive / stock_total * 100, 1
            ) if stock_total else 0,

            "Average Strategy Return %": round(
                float(np.mean(stock_returns)), 2
            ) if stock_returns else 0,

            "Average Profit Factor": round(
                float(np.mean(stock_pfs)), 2
            ) if stock_pfs else 0,

            "Average Max Drawdown %": round(
                float(np.mean(stock_dds)), 2
            ) if stock_dds else 0,

            "Worst Max Drawdown %": round(
                float(min(stock_dds)), 2
            ) if stock_dds else 0,

        })

    consistency_df = pd.DataFrame(consistency_rows)

    if not consistency_df.empty:

        consistency_df = consistency_df.sort_values(
            [
                "Positive-Year Rate %",
                "Worst Max Drawdown %",
                "Average Profit Factor"
            ],
            ascending=[False, False, False]
        ).reset_index(drop=True)

        consistency_df.insert(
            0, "Research Order", range(1, len(consistency_df) + 1)
        )

        st.dataframe(
            consistency_df,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Research order is a descriptive sorting aid, not a prediction "
            "or investment recommendation. Positive-year rate pools the "
            "three tested strategies, so compare detailed rows too."
        )

    # ==========================================
    # STOCK YEAR-WISE RESULTS
    # ==========================================

    st.subheader("📅 All Stocks — Year-by-Year Results")

    stock_year_df = pd.DataFrame(stock_year_rows)

    if not stock_year_df.empty:

        st.dataframe(
            stock_year_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "📥 Download All Stock-Year Results CSV",
            stock_year_df.to_csv(index=False).encode("utf-8-sig"),
            "kj_trader_11_8_all_stock_year_results.csv",
            "text/csv",
        )

    # ==========================================
    # AVERAGE RETURNS
    # ==========================================

    st.subheader("📈 Average Individual Stock Returns")

    averages = (
        summary.groupby("Strategy")["Return %"]
        .mean()
        .reindex(STRATEGIES)
    )

    metric_cols = st.columns(3)

    for col, strategy in zip(metric_cols, STRATEGIES):

        col.metric(
            f"{strategy} Average",
            f"{averages.get(strategy, 0):.2f}%"
        )

    avg_fig = go.Figure(
        go.Bar(
            x=averages.index,
            y=averages.values,
            text=[
                f"{value:.2f}%"
                for value in averages.values
            ],
            textposition="outside"
        )
    )

    avg_fig.update_layout(
        title="Average Return Across Individual Stock Tests",
        yaxis_title="Return (%)",
        height=380
    )

    st.plotly_chart(avg_fig, use_container_width=True)

    # ==========================================
    # COMBINED PORTFOLIO
    # ==========================================

    st.divider()
    st.header("🧺 Combined Portfolio — Shared Capital")

    st.caption(
        "This section uses one shared virtual capital pool across "
        "all available stocks; it is not the sum of four separate "
        "full-capital tests."
    )

    portfolio_rows = []

    for strategy in STRATEGIES:

        result = portfolios.get(strategy)

        if result is not None:

            portfolio_rows.append({

                "Portfolio": "All 4 stocks",
                "Strategy": strategy,

                "Final Capital ₹": round(
                    result["final_capital"], 2
                ),

                "Return %": round(
                    result["strategy_return"], 2
                ),

                "Trades": result["trades"],

                "Win Rate %": round(
                    result["win_rate"], 2
                ),

                "Profit Factor": (
                    round(result["profit_factor"], 2)
                    if np.isfinite(result["profit_factor"])
                    else "∞"
                ),

                "Max Drawdown %": round(
                    result["max_drawdown"], 2
                ),

                "Positive Years": (
                    f'{result["positive_years"]}/'
                    f'{result["total_years"]}'
                ),

                "Equal-weight B&H Ref %": round(
                    result["buy_hold_return"], 2
                ),

            })

    portfolio_summary = pd.DataFrame(portfolio_rows)

    st.dataframe(
        portfolio_summary,
        use_container_width=True,
        hide_index=True
    )

    # ==========================================
    # CONSOLIDATED CSV
    # ==========================================

    consolidated_parts = []

    if not summary.empty:

        part = summary.copy()
        part.insert(0, "Record Type", "INDIVIDUAL_STOCK_STRATEGY")
        consolidated_parts.append(part)

    if not stock_year_df.empty:

        part = stock_year_df.copy()
        part.insert(0, "Record Type", "INDIVIDUAL_STOCK_YEAR")
        consolidated_parts.append(part)

    if not portfolio_summary.empty:

        part = portfolio_summary.copy()
        part.insert(0, "Record Type", "COMBINED_PORTFOLIO")
        consolidated_parts.append(part)

    if consolidated_parts:

        consolidated_report = pd.concat(
            consolidated_parts,
            ignore_index=True,
            sort=False
        )

        st.download_button(
            "📦 DOWNLOAD COMPLETE RESEARCH REPORT (ONE CSV)",
            consolidated_report.to_csv(
                index=False
            ).encode("utf-8-sig"),
            "kj_ai_trader_11_8_complete_research_report.csv",
            "text/csv",
            type="primary",
        )

    st.download_button(
        "📥 Download Combined Portfolio CSV",
        portfolio_summary.to_csv(
            index=False
        ).encode("utf-8-sig"),
        "kj_trader_11_8_combined_portfolio.csv",
        "text/csv",
    )

    # ==========================================
    # EQUITY CURVES
    # ==========================================

    st.subheader("📉 Combined Portfolio Equity Curves")

    equity_fig = go.Figure()

    for strategy in STRATEGIES:

        result = portfolios.get(strategy)

        if result is not None:

            equity_fig.add_trace(
                go.Scatter(
                    x=result["equity"].index,
                    y=result["equity"]["Equity"],
                    mode="lines",
                    name=strategy,
                )
            )

    equity_fig.add_hline(
        y=capital,
        line_dash="dash",
        annotation_text="Starting capital"
    )

    equity_fig.update_layout(
        yaxis_title="Portfolio Equity (₹)",
        height=430
    )

    st.plotly_chart(equity_fig, use_container_width=True)

    # ==========================================
    # PORTFOLIO YEAR-WISE RESULTS
    # ==========================================

    st.divider()
    st.header("📅 Year-wise Consistency")

    yearly_rows = []

    for strategy in STRATEGIES:

        result = portfolios.get(strategy)

        if result is not None and not result["yearly"].empty:

            for _, row in result["yearly"].iterrows():

                yearly_rows.append({

                    "Strategy": strategy,
                    "Year": int(row["Year"]),

                    "Portfolio Return %": round(
                        float(row["Return %"]), 2
                    ),

                })

    yearly_all = pd.DataFrame(yearly_rows)

    if not yearly_all.empty:

        selected_year_strategy = st.selectbox(
            "Select strategy for combined yearly results",
            STRATEGIES,
            key="kj118_year_strategy"
        )

        yearly_view = yearly_all[
            yearly_all["Strategy"] == selected_year_strategy
        ]

        st.dataframe(
            yearly_view,
            use_container_width=True,
            hide_index=True
        )

        yearly_fig = go.Figure(
            go.Bar(
                x=yearly_view["Year"].astype(str),
                y=yearly_view["Portfolio Return %"],
                text=[
                    f"{value:.2f}%"
                    for value in yearly_view["Portfolio Return %"]
                ],
                textposition="outside",
            )
        )

        yearly_fig.update_layout(
            title=(
                f"{selected_year_strategy} — "
                "Combined Portfolio Yearly Returns"
            ),
            yaxis_title="Return (%)",
            height=380
        )

        st.plotly_chart(
            yearly_fig,
            use_container_width=True
        )

    # ==========================================
    # ONE-CLICK COPY ALL RESULTS
    # ==========================================

    st.divider()
    st.header("📋 KJ AI Trader 11.8 — Copy All Results")

    st.caption(
        "Complete research report in one copyable text format. "
        "Copy the report and paste it directly into ChatGPT."
    )

    def make_copy_section(title, dataframe):

        if dataframe is None or dataframe.empty:

            return (
                f"\n===== {title} =====\n"
                "No data available\n"
            )

        return (
            f"\n===== {title} =====\n"
            + dataframe.to_string(index=False)
            + "\n"
        )

    copy_sections = [

        make_copy_section(
            "INDIVIDUAL STOCK RESULTS",
            summary
        ),

        make_copy_section(
            "STOCK CONSISTENCY RANKING",
            consistency_df
        ),

        make_copy_section(
            "ALL STOCK YEAR-WISE RETURNS",
            stock_year_df
        ),

        make_copy_section(
            "COMBINED PORTFOLIO RESULTS",
            portfolio_summary
        ),

        make_copy_section(
            "PORTFOLIO YEAR-WISE RETURNS",
            yearly_all
        ),

    ]

    trade_sections = []

    for stock, strategy_results in results.items():

        for strategy, r in strategy_results.items():

            if r is None or r["trade_history"].empty:
                continue

            trade_copy = r["trade_history"].copy()

            # FIX: Stock column already exists in trade history.
            # Update it instead of inserting a duplicate column.
            trade_copy["Stock"] = stock

            # Strategy column does not exist, so insert it.
            trade_copy.insert(0, "Strategy", strategy)

            trade_sections.append(
                make_copy_section(
                    f"{stock} - {strategy} TRADE HISTORY",
                    trade_copy
                )
            )

    copy_report = (
        "KJ AI TRADER 11.8 - COMPLETE RESEARCH REPORT\n"
        f"Historical Period: {st.session_state.get('kj118_period', 'Unknown')}\n"
        f"Starting Capital: ₹{capital:,.2f}\n"
        f"Risk Per Trade: {risk_pct}%\n"
        f"Maximum Allocation: {allocation_pct}%\n"
        f"Transaction Cost Per Side: {cost_bps} BPS\n"
        + "\n".join(copy_sections)
        + "\n".join(trade_sections)
    )

    if errors:

        copy_report += "\n===== DATA WARNINGS =====\n"

        for stock, message in errors.items():
            copy_report += f"{stock}: {message}\n"

    st.text_area(
        "COMPLETE REPORT — Select All and Copy",
        value=copy_report,
        height=450,
        key="kj118_copy_report"
    )

    st.caption(
        "On mobile, tap inside the report, choose Select All, "
        "then Copy. Paste the complete report into ChatGPT."
    )

    # ==========================================
    # INDIVIDUAL STOCK DEEP DIVE
    # ==========================================

    st.divider()
    st.header("🔍 Individual Stock Deep Dive")

    selected_stock = st.selectbox(
        "Select stock",
        list(results),
        key="kj118_stock"
    )

    selected_strategy = st.selectbox(
        "Select strategy",
        STRATEGIES,
        key="kj118_strategy"
    )

    result = results[selected_stock].get(selected_strategy)

    if result is not None:

        cols = st.columns(4)

        cols[0].metric(
            "Strategy Return",
            f'{result["strategy_return"]:.2f}%'
        )

        cols[1].metric(
            "Profit Factor",
            (
                f'{result["profit_factor"]:.2f}'
                if np.isfinite(result["profit_factor"])
                else "∞"
            )
        )

        cols[2].metric(
            "Max Drawdown",
            f'{result["max_drawdown"]:.2f}%'
        )

        cols[3].metric(
            "Win Rate",
            f'{result["win_rate"]:.2f}%'
        )

        st.write(
            f'Trades: **{result["trades"]}** | '
            f'Positive years: **{result["positive_years"]}/'
            f'{result["total_years"]}** | '
            f'Average trade P&L: **₹{result["average_trade"]:,.2f}**'
        )

        curve = go.Figure(
            go.Scatter(
                x=result["equity"].index,
                y=result["equity"]["Equity"],
                mode="lines",
                name="Individual test equity"
            )
        )

        curve.add_hline(
            y=capital,
            line_dash="dash",
            annotation_text="Starting capital"
        )

        curve.update_layout(
            title=f"{selected_stock} — {selected_strategy} equity",
            yaxis_title="Equity (₹)",
            height=350
        )

        st.plotly_chart(
            curve,
            use_container_width=True
        )

        history = result["trade_history"]

        st.subheader("Trade History")

        if not history.empty:

            st.dataframe(
                history,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "📥 Download Selected Trade History CSV",
                history.to_csv(
                    index=False
                ).encode("utf-8-sig"),
                f"{selected_stock}_{selected_strategy}_trades_11_8.csv",
                "text/csv",
            )

        else:

            st.info(
                "No completed trades for this stock and strategy."
            )


# ==========================================
# WARNINGS
# ==========================================

if errors:

    st.divider()
    st.subheader("⚠️ Data / Backtest Warnings")

    for stock, message in errors.items():
        st.warning(f"{stock}: {message}")


st.divider()

st.caption(
    "KJ AI Trader 11.8 | Historical educational backtesting only. "
    "Backtest results do not predict future performance. "
    "The combined portfolio simulation uses shared capital, "
    "previous-close sizing, fixed stock processing order, and "
    "simplified daily-bar assumptions. Current-year results may be partial."
)
