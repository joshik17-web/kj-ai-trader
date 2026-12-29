
import streamlit as st
import pandas as pd
import numpy as np
import io
import zipfile
from datetime import date

st.set_page_config(page_title="KJ AI Trader 11.33", layout="wide")

st.title("KJ AI Trader 11.33")
st.subheader("5-Year Fibonacci Educational Paper Simulator")
st.warning("Synthetic data only. This is not a real-stock trading backtest.")

capital = st.number_input("Initial Balance (₹)", 250000, 2500000, 250000, 25000)
allocation = st.number_input("Allocation per position (₹)", 25000, 250000, 25000, 5000)
max_positions = st.number_input("Maximum simultaneous positions", 1, 20, 10)
seed = st.number_input("Simulation seed", 1, 99999, 1133)

stocks = [
    "SIM_STOCK_01", "SIM_STOCK_02", "SIM_STOCK_03",
    "SIM_STOCK_04", "SIM_STOCK_05", "SIM_STOCK_06",
    "SIM_STOCK_07", "SIM_STOCK_08", "SIM_STOCK_09",
    "SIM_STOCK_10", "SIM_STOCK_11", "SIM_STOCK_12",
    "SIM_STOCK_13", "SIM_STOCK_14", "SIM_STOCK_15"
]

dates = pd.bdate_range("2021-12-30", "2026-12-29")

def create_prices(rng, n):
    returns = rng.normal(0.00025, 0.018, n)
    prices = 100 * np.exp(np.cumsum(returns))
    return prices

def run_simulation():
    rng = np.random.default_rng(seed)
    data = {
        stock: create_prices(rng, len(dates))
        for stock in stocks
    }

    cash = float(capital)
    positions = {}
    entries, exits, equity = [], [], []
    skipped = []

    for i in range(12, len(dates)):
        today = dates[i]

        # Process target exits using today's synthetic closing prices.
        for stock in list(positions):
            pos = positions[stock]
            price = data[stock][i]

            if price >= pos["target"]:
                proceeds = pos["quantity"] * price
                pnl = proceeds - pos["cost"]
                cash += proceeds

                exits.append({
                    "Date": today,
                    "Stock": stock,
                    "Entry Date": pos["entry_date"],
                    "Entry Price": pos["entry"],
                    "Exit Price": price,
                    "Quantity": pos["quantity"],
                    "Booked P&L": pnl
                })
                del positions[stock]

        # Generate educational Fibonacci retracement events.
        for stock in stocks:
            if stock in positions:
                continue

            if len(positions) >= max_positions:
                break

            series = data[stock]
            window = series[i-10:i]
            low = float(np.min(window))
            high = float(np.max(window))

            if high <= low:
                continue

            fib_entry = high - 0.786 * (high - low)
            current = float(series[i])

            # Entry only when current price touches the retracement.
            if current <= fib_entry and current > low:
                quantity = int(allocation // current)
                if quantity < 1:
                    continue

                cost = quantity * current
                if cash < cost:
                    skipped.append({
                        "Date": today,
                        "Stock": stock,
                        "Reason": "Insufficient cash"
                    })
                    continue

                cash -= cost
                positions[stock] = {
                    "entry": current,
                    "entry_date": today,
                    "quantity": quantity,
                    "cost": cost,
                    "target": high
                }

                entries.append({
                    "Date": today,
                    "Stock": stock,
                    "Entry Price": current,
                    "Target": high,
                    "Quantity": quantity,
                    "Investment": cost
                })

        market_value = sum(
            pos["quantity"] * data[stock][i]
            for stock, pos in positions.items()
        )

        equity.append({
            "Date": today,
            "Cash": cash,
            "Open Market Value": market_value,
            "Portfolio Equity": cash + market_value,
            "Open Positions": len(positions)
        })

    final_date = dates[-1]
    open_rows = []
    for stock, pos in positions.items():
        price = float(data[stock][-1])
        value = pos["quantity"] * price
        open_rows.append({
            "Stock": stock,
            "Entry Date": pos["entry_date"],
            "Entry Price": pos["entry"],
            "Year End Price": price,
            "Quantity": pos["quantity"],
            "Investment": pos["cost"],
            "Market Value": value,
            "Running P&L": value - pos["cost"]
        })

    entries_df = pd.DataFrame(entries)
    exits_df = pd.DataFrame(exits)
    open_df = pd.DataFrame(open_rows)
    equity_df = pd.DataFrame(equity)
    skipped_df = pd.DataFrame(skipped)

    final_cash = cash
    open_value = open_df["Market Value"].sum() if not open_df.empty else 0
    booked = exits_df["Booked P&L"].sum() if not exits_df.empty else 0
    running = open_df["Running P&L"].sum() if not open_df.empty else 0
    final_equity = final_cash + open_value

    summary = pd.DataFrame([{
        "Start Date": dates[0].date(),
        "End Date": final_date.date(),
        "Initial Capital": capital,
        "Allocation Per Position": allocation,
        "Maximum Positions": max_positions,
        "Total Entries": len(entries_df),
        "Target Exits": len(exits_df),
        "Open Positions": len(open_df),
        "Final Cash": final_cash,
        "Open Market Value": open_value,
        "Booked P&L": booked,
        "Running P&L": running,
        "Final Portfolio Balance": final_equity,
        "Net P&L": final_equity - capital,
        "Return %": (final_equity / capital - 1) * 100
    }])

    yearly = equity_df.copy()
    yearly["Year"] = pd.to_datetime(yearly["Date"]).dt.year
    yearly = yearly.groupby("Year").tail(1).reset_index(drop=True)

    return summary, entries_df, exits_df, open_df, equity_df, skipped_df, yearly

if st.button("RUN 5-YEAR SIMULATION", type="primary"):
    (summary, entries, exits, open_positions,
     equity, skipped, yearly) = run_simulation()

    st.session_state["results"] = (
        summary, entries, exits, open_positions,
        equity, skipped, yearly
    )

if "results" in st.session_state:
    summary, entries, exits, open_positions, equity, skipped, yearly = st.session_state["results"]
    row = summary.iloc[0]

    st.header("Final Portfolio Results")
    c1, c2, c3 = st.columns(3)
    c1.metric("Initial Capital", f"₹{row['Initial Capital']:,.2f}")
    c2.metric("Final Balance", f"₹{row['Final Portfolio Balance']:,.2f}")
    c3.metric("Net P&L", f"₹{row['Net P&L']:,.2f}",
              f"{row['Return %']:.2f}%")

    st.subheader("Portfolio Breakdown")
    st.dataframe(summary, use_container_width=True)

    st.subheader("Year-wise Results")
    st.dataframe(yearly, use_container_width=True)

    st.subheader("Open Positions")
    st.dataframe(open_positions, use_container_width=True)

    st.subheader("Booked Exits")
    st.dataframe(exits, use_container_width=True)

    st.subheader("All Entries")
    st.dataframe(entries, use_container_width=True)

    st.subheader("Skipped Entries")
    st.dataframe(skipped, use_container_width=True)

    st.subheader("Portfolio Equity Curve")
    st.line_chart(equity.set_index("Date")["Portfolio Equity"])

    buffer = io.BytesIO()
    files = {
        "summary.csv": summary,
        "yearly_results.csv": yearly,
        "entries.csv": entries,
        "exits.csv": exits,
        "open_positions.csv": open_positions,
        "equity_curve.csv": equity,
        "skipped_signals.csv": skipped
    }

    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for filename, frame in files.items():
            z.writestr(filename, frame.to_csv(index=False))

        z.writestr(
            "README.txt",
            "KJ AI Trader 11.33\n"
            "Five-year synthetic educational simulation.\n"
            "Prices are randomly generated and are not market data.\n"
            "Results are illustrative, not real trading performance.\n"
        )

    st.download_button(
        "DOWNLOAD COMPLETE 5-YEAR REPORT ZIP",
        data=buffer.getvalue(),
        file_name="KJ_AI_Trader_11_33_5_Year_Report.zip",
        mime="application/zip"
    )
