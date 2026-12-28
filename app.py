
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import math

st.set_page_config(
    page_title="KJ AI Trader V12",
    page_icon="📈",
    layout="wide"
)

# ==================================================
# SETTINGS
# ==================================================

CAPITAL = 100000.0
TRADE_SIZE = 25000.0
MAX_POSITIONS = 4
MAX_RISK = 1000.0
COST = 0.001

START = "2016-12-28"
END = "2026-12-29"

STOCKS = {
    "RELIANCE": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "INFY": "INFY.NS",
    "SBIN": "SBIN.NS",
    "LT": "LT.NS",
    "HDFCBANK": "HDFCBANK.NS",
    "SUNPHARMA": "SUNPHARMA.NS"
}

STRATEGIES = ["V10 BASELINE", "V11 NO EMA"]

st.title("📈 KJ AI Trader V12")
st.caption(
    "10-Year Daily Historical Research | "
    "Fib 78.6% | Risk capped at ₹1,000 | "
    "Full exit at Fib 100 | Virtual simulation only"
)

st.info(
    "V10 BASELINE: EMA9 > EMA21 filter. "
    "V11 NO EMA: no EMA filter. "
    "All other trading rules remain identical."
)


# ==================================================
# DATA DOWNLOAD
# ==================================================

@st.cache_data(ttl=3600, show_spinner=False)
def get_data(symbol):

    try:
        df = yf.download(
            symbol,
            start=START,
            end=END,
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=False
        )

        if df is None or df.empty:
            return pd.DataFrame()

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = df.loc[:, ~df.columns.duplicated()]

        required = ["Open", "High", "Low", "Close"]

        if not all(c in df.columns for c in required):
            return pd.DataFrame()

        df = df[required].copy()

        for col in required:
            df[col] = pd.to_numeric(
                df[col], errors="coerce"
            )

        df = df.dropna(subset=required)
        df = df.sort_index()

        return df

    except Exception:
        return pd.DataFrame()


# ==================================================
# INDICATORS
# ==================================================

def prepare_data(raw):

    df = raw.copy()

    df["EMA9"] = df["Close"].ewm(
        span=9, adjust=False
    ).mean()

    df["EMA21"] = df["Close"].ewm(
        span=21, adjust=False
    ).mean()

    # Use previous completed candle for EMA filter.
    # This avoids using today's closing information
    # to decide an entry during today's candle.

    df["EMA9_PREV"] = df["EMA9"].shift(1)
    df["EMA21_PREV"] = df["EMA21"].shift(1)

    return df


# ==================================================
# FIBONACCI SETUP
# ==================================================

def get_setup(df, i):

    if i < 25:
        return None

    previous = df.iloc[i-20:i]

    swing_high = float(previous["High"].max())
    swing_low = float(previous["Low"].min())

    difference = swing_high - swing_low

    if difference <= 0:
        return None

    buy = swing_high - difference * 0.786

    target = swing_high
    sl = swing_low * 0.995

    if sl >= buy:
        return None

    return {
        "high": swing_high,
        "low": swing_low,
        "buy": buy,
        "target": target,
        "sl": sl
    }


# ==================================================
# METRIC HELPERS
# ==================================================

def profit_factor(df):

    if df.empty:
        return np.nan

    wins = df.loc[df["P&L"] > 0, "P&L"].sum()
    losses = abs(
        df.loc[df["P&L"] < 0, "P&L"].sum()
    )

    if losses == 0:
        return np.inf if wins > 0 else np.nan

    return wins / losses


def max_losing_streak(df):

    if df.empty:
        return 0

    ordered = df.sort_values("Exit Date")

    current = 0
    maximum = 0

    for pnl in ordered["P&L"]:

        if pnl < 0:
            current += 1
            maximum = max(maximum, current)
        else:
            current = 0

    return maximum


def trade_metrics(df):

    if df.empty:
        return {
            "Closed Trades": 0,
            "Win Rate %": 0.0,
            "Gross Profit": 0.0,
            "Gross Loss": 0.0,
            "Profit Factor": np.nan,
            "Average Win": 0.0,
            "Average Loss": 0.0,
            "Win/Loss Ratio": np.nan,
            "Expectancy": 0.0,
            "Largest Win": 0.0,
            "Largest Loss": 0.0,
            "Max Losing Streak": 0
        }

    wins = df[df["P&L"] > 0]
    losses = df[df["P&L"] < 0]

    gross_profit = wins["P&L"].sum()
    gross_loss = abs(losses["P&L"].sum())

    avg_win = (
        wins["P&L"].mean() if not wins.empty else 0
    )

    avg_loss = (
        abs(losses["P&L"].mean())
        if not losses.empty else 0
    )

    ratio = (
        avg_win / avg_loss
        if avg_loss > 0 else np.nan
    )

    return {
        "Closed Trades": len(df),
        "Win Rate %": len(wins) / len(df) * 100,
        "Gross Profit": gross_profit,
        "Gross Loss": gross_loss,
        "Profit Factor": profit_factor(df),
        "Average Win": avg_win,
        "Average Loss": avg_loss,
        "Win/Loss Ratio": ratio,
        "Expectancy": df["P&L"].mean(),
        "Largest Win": (
            df["P&L"].max() if not df.empty else 0
        ),
        "Largest Loss": (
            df["P&L"].min() if not df.empty else 0
        ),
        "Max Losing Streak": max_losing_streak(df)
    }


# ==================================================
# STRATEGY BACKTEST
# ==================================================

def run_strategy(data_map, strategy):

    cash = CAPITAL
    positions = {}
    closed = []
    equity_history = []

    last_prices = {}

    events = {}

    for symbol, df in data_map.items():

        for i in range(25, len(df)):

            timestamp = df.index[i]

            events.setdefault(
                timestamp, []
            ).append((symbol, i))

    dates = sorted(events.keys())

    if dates:
        equity_history.append({
            "Date": pd.Timestamp(START),
            "Cash": CAPITAL,
            "Market Value": 0.0,
            "Exit Fee Reserve": 0.0,
            "Equity": CAPITAL
        })

    progress = st.progress(0)

    # Process all stocks chronologically.
    # Existing exits are processed before new entries.

    for date_number, timestamp in enumerate(dates):

        today = events[timestamp]

        for symbol, i in today:

            row = data_map[symbol].iloc[i]

            last_prices[symbol] = float(row["Close"])

        exited_today = set()

        # ------------------------------------------
        # FIRST: PROCESS EXISTING POSITION EXITS
        # ------------------------------------------

        for symbol, i in today:

            if symbol not in positions:
                continue

            row = data_map[symbol].iloc[i]
            pos = positions[symbol]

            low = float(row["Low"])
            high = float(row["High"])
            opening = float(row["Open"])

            sl_hit = low <= pos["sl"]
            target_hit = high >= pos["target"]

            # If both SL and target touched on same
            # daily candle, assume SL first.
            # OHLC data cannot reveal exact sequence.

            if sl_hit:

                exit_price = (
                    min(opening, pos["sl"])
                    if opening < pos["sl"]
                    else pos["sl"]
                )

                reason = "SWING LOW SL"

            elif target_hit:

                exit_price = (
                    max(opening, pos["target"])
                    if opening > pos["target"]
                    else pos["target"]
                )

                reason = "FIB 100 - FULL EXIT"

            else:
                continue

            qty = pos["qty"]

            exit_fee = exit_price * qty * COST

            gross = (
                exit_price - pos["entry"]
            ) * qty

            pnl = (
                gross
                - pos["entry_fee"]
                - exit_fee
            )

            cash += (
                exit_price * qty - exit_fee
            )

            closed.append({
                "Stock": symbol,
                "Entry Date": pos["date"],
                "Exit Date": timestamp,
                "Entry Price": pos["entry"],
                "Exit Price": exit_price,
                "Quantity": qty,
                "Entry Fee": pos["entry_fee"],
                "Exit Fee": exit_fee,
                "P&L": pnl,
                "Exit Reason": reason,
                "Initial Risk ₹": pos["risk"],
                "Initial Risk %": pos["risk_pct"],
                "Bars Held": i - pos["entry_index"],
                "SL & Target Same Candle": (
                    sl_hit and target_hit
                ),
                "Gap Through SL": (
                    reason == "SWING LOW SL"
                    and opening < pos["sl"]
                )
            })

            del positions[symbol]
            exited_today.add(symbol)

        # ------------------------------------------
        # SECOND: PROCESS NEW ENTRIES
        # ------------------------------------------

        for symbol, i in today:

            if symbol in positions:
                continue

            # Prevent exit and re-entry on same candle.
            if symbol in exited_today:
                continue

            if len(positions) >= MAX_POSITIONS:
                break

            df = data_map[symbol]
            row = df.iloc[i]

            setup = get_setup(df, i)

            if setup is None:
                continue

            # V10 EMA filter
            if strategy == "V10 BASELINE":

                ema9 = row["EMA9_PREV"]
                ema21 = row["EMA21_PREV"]

                if pd.isna(ema9) or pd.isna(ema21):
                    continue

                if float(ema9) <= float(ema21):
                    continue

            # V11 has no EMA filter.

            low = float(row["Low"])
            high = float(row["High"])
            opening = float(row["Open"])

            if low > setup["buy"]:
                continue

            if high < setup["buy"]:
                continue

            entry = min(opening, setup["buy"])

            risk_per_share = entry - setup["sl"]

            if risk_per_share <= 0:
                continue

            risk_qty = math.floor(
                MAX_RISK / risk_per_share
            )

            capital_qty = math.floor(
                TRADE_SIZE / entry
            )

            qty = min(risk_qty, capital_qty)

            if qty <= 0:
                continue

            investment = entry * qty
            entry_fee = investment * COST

            if investment + entry_fee > cash:
                continue

            initial_risk = risk_per_share * qty

            if initial_risk > MAX_RISK:
                continue

            cash -= investment + entry_fee

            positions[symbol] = {
                "date": timestamp,
                "entry_index": i,
                "entry": entry,
                "qty": qty,
                "sl": setup["sl"],
                "target": setup["target"],
                "entry_fee": entry_fee,
                "risk": initial_risk,
                "risk_pct": (
                    initial_risk / CAPITAL * 100
                )
            }

        # ------------------------------------------
        # THIRD: MARK PORTFOLIO TO MARKET
        # ------------------------------------------

        market_value = 0.0
        exit_fee_reserve = 0.0

        for symbol, pos in positions.items():

            if symbol not in last_prices:
                continue

            price = last_prices[symbol]

            market_value += price * pos["qty"]

            exit_fee_reserve += (
                price * pos["qty"] * COST
            )

        equity = (
            cash + market_value - exit_fee_reserve
        )

        equity_history.append({
            "Date": timestamp,
            "Cash": cash,
            "Market Value": market_value,
            "Exit Fee Reserve": exit_fee_reserve,
            "Equity": equity
        })

        progress.progress(
            (date_number + 1) / max(len(dates), 1)
        )

    # ==================================================
    # FINAL OPEN POSITIONS
    # ==================================================

    open_rows = []

    for symbol, pos in positions.items():

        price = last_prices.get(symbol)

        if price is None:
            continue

        exit_fee = price * pos["qty"] * COST

        unrealised = (
            (price - pos["entry"]) * pos["qty"]
            - pos["entry_fee"]
            - exit_fee
        )

        open_rows.append({
            "Stock": symbol,
            "Entry Date": pos["date"],
            "Entry Price": pos["entry"],
            "Last Price": price,
            "Quantity": pos["qty"],
            "Stop Loss": pos["sl"],
            "Target 1": pos["target"],
            "Initial Risk ₹": pos["risk"],
            "Estimated Exit Fee": exit_fee,
            "Unrealised P&L": unrealised
        })

    closed_df = pd.DataFrame(closed)
    open_df = pd.DataFrame(open_rows)
    equity_df = pd.DataFrame(equity_history)

    if not equity_df.empty:

        equity_df["Peak"] = equity_df["Equity"].cummax()

        equity_df["Drawdown %"] = (
            equity_df["Equity"]
            / equity_df["Peak"] - 1
        ) * 100

        max_dd = equity_df["Drawdown %"].min()

    else:
        max_dd = 0.0

    final_market_value = sum(
        last_prices[s] * p["qty"]
        for s, p in positions.items()
        if s in last_prices
    )

    final_exit_reserve = sum(
        last_prices[s] * p["qty"] * COST
        for s, p in positions.items()
        if s in last_prices
    )

    final_equity = (
        cash + final_market_value - final_exit_reserve
    )

    realised = (
        closed_df["P&L"].sum()
        if not closed_df.empty else 0.0
    )

    unrealised = (
        open_df["Unrealised P&L"].sum()
        if not open_df.empty else 0.0
    )

    metrics = trade_metrics(closed_df)

    summary = {
        "Strategy": strategy,
        "Initial Capital": CAPITAL,
        "Final Equity": final_equity,
        "Net Return %": (
            final_equity / CAPITAL - 1
        ) * 100,
        "Realised P&L": realised,
        "Unrealised P&L": unrealised,
        "Available Cash": cash,
        "Market Value": final_market_value,
        "Open Positions": len(open_df),
        "Maximum Drawdown %": max_dd,
        **metrics
    }

    # ==================================================
    # STOCK-WISE ANALYSIS
    # ==================================================

    stock_rows = []

    if not closed_df.empty:

        for symbol, group in closed_df.groupby("Stock"):

            m = trade_metrics(group)

            stock_rows.append({
                "Stock": symbol,
                **m,
                "Net P&L": group["P&L"].sum()
            })

    stock_df = pd.DataFrame(stock_rows)

    # ==================================================
    # YEAR-WISE ANALYSIS
    # ==================================================

    yearly_rows = []

    if not closed_df.empty:

        temp = closed_df.copy()

        temp["Year"] = pd.to_datetime(
            temp["Exit Date"]
        ).dt.year

        for year, group in temp.groupby("Year"):

            m = trade_metrics(group)

            yearly_rows.append({
                "Year": year,
                **m,
                "Net P&L": group["P&L"].sum()
            })

    yearly_df = pd.DataFrame(yearly_rows)

    return (
        summary,
        closed_df,
        open_df,
        equity_df,
        stock_df,
        yearly_df
    )


# ==================================================
# USER INTERFACE
# ==================================================

selected = st.multiselect(
    "Select stocks for both strategies",
    options=list(STOCKS.keys()),
    default=list(STOCKS.keys())
)

st.caption(
    "Both strategies use the same selected stocks, "
    "historical dates, capital, risk and transaction costs."
)

if st.button(
    "RUN V12 - 10 YEAR COMPARISON",
    type="primary",
    use_container_width=True
):

    if not selected:

        st.error("Select at least one stock.")

    else:

        data_map = {}
        errors = {}

        progress = st.progress(0)
        status = st.empty()

        for n, stock in enumerate(selected, 1):

            status.write(
                f"Downloading daily data: {stock} "
                f"({n}/{len(selected)})"
            )

            df = get_data(STOCKS[stock])

            if df.empty or len(df) < 30:

                errors[stock] = (
                    "No data or insufficient history"
                )

            else:

                data_map[stock] = prepare_data(df)

            progress.progress(n / len(selected))

        if not data_map:

            st.error("No usable stock data downloaded.")

        else:

            results = {}

            for strategy in STRATEGIES:

                status.write(
                    f"Running {strategy}..."
                )

                results[strategy] = run_strategy(
                    data_map, strategy
                )

            st.session_state["v12_results"] = results
            st.session_state["v12_errors"] = errors

            status.success("V12 comparison completed.")

if "v12_results" in st.session_state:

    results = st.session_state["v12_results"]
    errors = st.session_state["v12_errors"]

    # ==================================================
    # MAIN COMPARISON
    # ==================================================

    st.header("Strategy Comparison")

    comparison = pd.DataFrame([
        results[s][0] for s in STRATEGIES
    ])

    columns = [
        "Strategy",
        "Closed Trades",
        "Win Rate %",
        "Average Win",
        "Average Loss",
        "Win/Loss Ratio",
        "Gross Profit",
        "Gross Loss",
        "Profit Factor",
        "Expectancy",
        "Net Return %",
        "Maximum Drawdown %",
        "Max Losing Streak"
    ]

    st.dataframe(
        comparison[columns],
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Portfolio Results")

    portfolio_cols = [
        "Strategy",
        "Initial Capital",
        "Final Equity",
        "Net Return %",
        "Realised P&L",
        "Unrealised P&L",
        "Available Cash",
        "Market Value",
        "Open Positions"
    ]

    st.dataframe(
        comparison[portfolio_cols],
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Strategy Comparison CSV",
        comparison.to_csv(index=False).encode("utf-8-sig"),
        "v12_strategy_comparison.csv",
        "text/csv"
    )

    # ==================================================
    # INDIVIDUAL STRATEGY DETAILS
    # ==================================================

    for strategy in STRATEGIES:

        (
            summary,
            closed_df,
            open_df,
            equity_df,
            stock_df,
            yearly_df
        ) = results[strategy]

        st.divider()
        st.header(strategy)

        st.write("Closed Trades")
        st.dataframe(
            closed_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            f"Download {strategy} Trades",
            closed_df.to_csv(index=False).encode("utf-8-sig"),
            f"{strategy.replace(' ', '_').lower()}_trades.csv",
            "text/csv",
            key=f"{strategy}_trades"
        )

        with st.expander("Copy complete trade data"):
            st.code(
                closed_df.to_csv(index=False),
                language="text"
            )

        st.subheader("Stock-wise Results")
        st.dataframe(
            stock_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            f"Download {strategy} Stock Analysis",
            stock_df.to_csv(index=False).encode("utf-8-sig"),
            f"{strategy.replace(' ', '_').lower()}_stocks.csv",
            "text/csv",
            key=f"{strategy}_stocks"
        )

        st.subheader("Year-wise Results")
        st.dataframe(
            yearly_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            f"Download {strategy} Year Analysis",
            yearly_df.to_csv(index=False).encode("utf-8-sig"),
            f"{strategy.replace(' ', '_').lower()}_yearly.csv",
            "text/csv",
            key=f"{strategy}_yearly"
        )

        st.subheader("Open Positions")
        st.dataframe(
            open_df,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Equity History")
        st.line_chart(
            equity_df.set_index("Date")["Equity"]
            if not equity_df.empty else pd.Series(dtype=float)
        )

        st.download_button(
            f"Download {strategy} Equity History",
            equity_df.to_csv(index=False).encode("utf-8-sig"),
            f"{strategy.replace(' ', '_').lower()}_equity.csv",
            "text/csv",
            key=f"{strategy}_equity"
        )

    # ==================================================
    # DATA WARNINGS
    # ==================================================

    if errors:

        st.header("Data Warnings")

        for stock, message in errors.items():
            st.warning(f"{stock}: {message}")

    st.divider()

    st.caption(
        "KJ AI Trader V12 | Historical virtual research only. "
        "Daily candles cannot reveal intraday price sequence. "
        "When SL and target are both touched, SL is assumed first. "
        "Slippage, liquidity, taxes, corporate actions and data "
        "quality can differ from actual market conditions. "
        "Historical performance does not predict future results. "
        "No live trading."
    )
