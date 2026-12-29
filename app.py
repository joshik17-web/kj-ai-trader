import io
import zipfile
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="KJ AI Trader 11.34", layout="wide")
st.title("KJ AI Trader 11.34 — Loss Recovery Research")
st.warning(
    "Educational simulation only. Prices are randomly generated synthetic data, "
    "not historical or live market prices. This is not a real-stock trading system."
)

with st.sidebar:
    st.header("Simulation settings")
    initial_capital = st.number_input("Initial balance (₹)", min_value=25000, value=250000, step=25000)
    allocation = st.number_input("Allocation per position (₹)", min_value=1000, value=25000, step=1000)
    seed = st.number_input("Random seed", min_value=1, max_value=999999, value=1134, step=1)
    stock_count = st.number_input("Synthetic instruments", min_value=5, max_value=50, value=15, step=1)
    start_date = st.date_input("Start date", value=date(2021, 12, 30))
    end_date = st.date_input("End date", value=date(2026, 12, 29))

if start_date >= end_date:
    st.error("End date must be after start date.")
    st.stop()

dates = pd.bdate_range(start=start_date, end=end_date)
if len(dates) < 30:
    st.error("Choose a date range with at least 30 business days.")
    st.stop()

stocks = [f"SIM_STOCK_{i:02d}" for i in range(1, int(stock_count) + 1)]


def make_synthetic_prices(rng, count):
    # Independent synthetic random walks; deliberately not calibrated to any real asset.
    daily_returns = rng.normal(loc=0.00015, scale=0.018, size=count)
    return 100.0 * np.exp(np.cumsum(daily_returns))


def run_simulation():
    rng = np.random.default_rng(int(seed))
    price_data = {s: make_synthetic_prices(rng, len(dates)) for s in stocks}

    cash = float(initial_capital)
    positions = {}
    entries, exits, skipped, equity_rows = [], [], [], []
    # Each year-end losing position gets its own cohort record. The same holding
    # can appear in multiple year-end cohorts, which is intentional.
    recovery_cohorts = []
    cohort_id = 0

    year_end_indices = {}
    date_series = pd.Series(dates, index=range(len(dates)))
    for year, group in date_series.groupby(date_series.dt.year):
        year_end_indices[int(year)] = int(group.index[-1])

    for i, dt in enumerate(dates):
        # First process target exits at today's synthetic close.
        for stock in list(positions.keys()):
            pos = positions[stock]
            price = float(price_data[stock][i])

            # Update all year-end cohorts tracking this same holding.
            for cohort in recovery_cohorts:
                if cohort["Stock"] == stock and cohort["Target Exit Date"] is None:
                    if cohort["First Back Above Entry Date"] is None and price > cohort["Entry Price"]:
                        cohort["First Back Above Entry Date"] = dt.date()
                    if price >= cohort["Target Price"]:
                        cohort["Target Exit Date"] = dt.date()
                        cohort["Target Exit Price"] = price
                        cohort["Outcome"] = "Recovered and target booked"

            if price >= pos["target"]:
                proceeds = pos["quantity"] * price
                pnl = proceeds - pos["cost"]
                cash += proceeds
                exits.append({
                    "Exit Date": dt.date(),
                    "Stock": stock,
                    "Entry Date": pos["entry_date"],
                    "Entry Price": pos["entry"],
                    "Target Price": pos["target"],
                    "Exit Price": price,
                    "Quantity": pos["quantity"],
                    "Invested Amount": pos["cost"],
                    "Booked P&L": pnl,
                })
                del positions[stock]

        # New entries use only information up to the previous close.
        # The synthetic model uses the prior 10 observations to define a range.
        if i >= 10:
            for stock in stocks:
                if stock in positions:
                    continue
                series = price_data[stock]
                prior_window = series[i-10:i]
                swing_low = float(np.min(prior_window))
                swing_high = float(np.max(prior_window))
                if swing_high <= swing_low:
                    continue
                fib_level = swing_high - 0.786 * (swing_high - swing_low)
                price = float(series[i])

                if price <= fib_level and price > swing_low:
                    quantity = int(allocation // price)
                    if quantity < 1:
                        skipped.append({"Date": dt.date(), "Stock": stock, "Reason": "Price exceeds allocation"})
                        continue
                    cost = quantity * price
                    if cash < cost:
                        skipped.append({"Date": dt.date(), "Stock": stock, "Reason": "Insufficient cash"})
                        continue

                    cash -= cost
                    positions[stock] = {
                        "entry": price,
                        "entry_date": dt.date(),
                        "quantity": quantity,
                        "cost": cost,
                        "target": swing_high,
                    }
                    entries.append({
                        "Entry Date": dt.date(),
                        "Stock": stock,
                        "Entry Price": price,
                        "Target Price": swing_high,
                        "Quantity": quantity,
                        "Invested Amount": cost,
                        "Fib Entry Level": fib_level,
                    })

        # Mark to market after today's entries/exits.
        open_value = sum(
            p["quantity"] * float(price_data[s][i])
            for s, p in positions.items()
        )
        running_pnl = sum(
            p["quantity"] * float(price_data[s][i]) - p["cost"]
            for s, p in positions.items()
        )
        equity_rows.append({
            "Date": dt.date(),
            "Cash": cash,
            "Open Positions": len(positions),
            "Open Market Value": open_value,
            "Open Running P&L": running_pnl,
            "Portfolio Equity": cash + open_value,
        })

        # At each calendar year-end, capture all positions then open and losing.
        if i in year_end_indices.values():
            year = int(dt.year)
            for stock, pos in positions.items():
                price = float(price_data[stock][i])
                value = pos["quantity"] * price
                pnl = value - pos["cost"]
                if pnl < 0:
                    cohort_id += 1
                    recovery_cohorts.append({
                        "Cohort ID": cohort_id,
                        "Snapshot Year": year,
                        "Snapshot Date": dt.date(),
                        "Stock": stock,
                        "Original Entry Date": pos["entry_date"],
                        "Entry Price": pos["entry"],
                        "Snapshot Price": price,
                        "Snapshot Running P&L": pnl,
                        "Snapshot Running P&L %": (price / pos["entry"] - 1) * 100,
                        "Target Price": pos["target"],
                        "First Back Above Entry Date": None,
                        "Target Exit Date": None,
                        "Target Exit Price": None,
                        "Outcome": "Still open / not yet recovered",
                    })

    final_index = len(dates) - 1
    open_rows = []
    for stock, pos in positions.items():
        price = float(price_data[stock][final_index])
        value = pos["quantity"] * price
        open_rows.append({
            "Stock": stock,
            "Entry Date": pos["entry_date"],
            "Entry Price": pos["entry"],
            "Final Price": price,
            "Target Price": pos["target"],
            "Quantity": pos["quantity"],
            "Invested Amount": pos["cost"],
            "Market Value": value,
            "Running P&L": value - pos["cost"],
            "Running P&L %": (price / pos["entry"] - 1) * 100,
        })

    entries_df = pd.DataFrame(entries)
    exits_df = pd.DataFrame(exits)
    open_df = pd.DataFrame(open_rows)
    equity_df = pd.DataFrame(equity_rows)
    skipped_df = pd.DataFrame(skipped)
    recovery_df = pd.DataFrame(recovery_cohorts)

    final_cash = cash
    open_value = open_df["Market Value"].sum() if not open_df.empty else 0.0
    booked_pnl = exits_df["Booked P&L"].sum() if not exits_df.empty else 0.0
    running_pnl = open_df["Running P&L"].sum() if not open_df.empty else 0.0
    final_equity = final_cash + open_value

    summary_df = pd.DataFrame([{
        "Start Date": dates[0].date(),
        "End Date": dates[-1].date(),
        "Initial Balance": initial_capital,
        "Allocation Per Position": allocation,
        "Synthetic Instruments": stock_count,
        "Total Entries": len(entries_df),
        "Target Exits": len(exits_df),
        "Year-End Open Positions": len(open_df),
        "Final Cash": final_cash,
        "Open Market Value": open_value,
        "Booked P&L": booked_pnl,
        "Open Running P&L": running_pnl,
        "Final Portfolio Balance": final_equity,
        "Net P&L": final_equity - initial_capital,
        "Return %": (final_equity / initial_capital - 1) * 100,
        "Maximum Simultaneous Positions": int(equity_df["Open Positions"].max()),
    }])

    yearly_rows = []
    for year, idx in year_end_indices.items():
        row = equity_df.iloc[idx]
        yearly_rows.append({
            "Year": year,
            "Snapshot Date": row["Date"],
            "Year-End Cash": row["Cash"],
            "Year-End Open Positions": row["Open Positions"],
            "Open Market Value": row["Open Market Value"],
            "Open Running P&L": row["Open Running P&L"],
            "Portfolio Equity": row["Portfolio Equity"],
        })
    yearly_df = pd.DataFrame(yearly_rows)

    if not recovery_df.empty:
        recovery_df["Days From Snapshot To Breakeven"] = recovery_df.apply(
            lambda r: (
                (pd.Timestamp(r["First Back Above Entry Date"]) - pd.Timestamp(r["Snapshot Date"])).days
                if pd.notna(r["First Back Above Entry Date"]) else np.nan
            ), axis=1
        )
        recovery_df["Days From Snapshot To Target Exit"] = recovery_df.apply(
            lambda r: (
                (pd.Timestamp(r["Target Exit Date"]) - pd.Timestamp(r["Snapshot Date"])).days
                if pd.notna(r["Target Exit Date"]) else np.nan
            ), axis=1
        )
    recovery_summary_rows = []
    if not recovery_df.empty:
        for year, group in recovery_df.groupby("Snapshot Year"):
            recovery_summary_rows.append({
                "Snapshot Year": year,
                "Loss-Making Open Positions At Year-End": len(group),
                "Later Crossed Above Entry": int(group["First Back Above Entry Date"].notna().sum()),
                "Later Reached Target And Booked": int(group["Target Exit Date"].notna().sum()),
                "Still Open Or Not Yet Targeted": int(group["Target Exit Date"].isna().sum()),
                "Recovery Rate To Target %": (
                    group["Target Exit Date"].notna().mean() * 100
                ),
            })
    recovery_summary_df = pd.DataFrame(recovery_summary_rows)

    return (
        summary_df, yearly_df, entries_df, exits_df, open_df,
        equity_df, skipped_df, recovery_df, recovery_summary_df
    )


if st.button("RUN 5-YEAR SYNTHETIC SIMULATION", type="primary"):
    with st.spinner("Running synthetic simulation and tracking year-end loss cohorts..."):
        st.session_state["results_1134"] = run_simulation()

if "results_1134" in st.session_state:
    (
        summary, yearly, entries, exits, open_positions,
        equity, skipped, recovery, recovery_summary
    ) = st.session_state["results_1134"]

    r = summary.iloc[0]
    st.header("Portfolio Summary")
    a, b, c = st.columns(3)
    a.metric("Initial Balance", f"₹{r['Initial Balance']:,.2f}")
    b.metric("Final Balance", f"₹{r['Final Portfolio Balance']:,.2f}")
    c.metric("Net P&L", f"₹{r['Net P&L']:,.2f}", f"{r['Return %']:.2f}%")
    st.dataframe(summary, use_container_width=True)

    st.header("Year-by-Year Portfolio")
    st.dataframe(yearly, use_container_width=True)

    st.header("Loss Recovery Analysis")
    st.caption(
        "Each row in the detailed recovery file represents a position that was open "
        "and loss-making at a year-end snapshot. A holding can appear in more than "
        "one year's cohort if it remains open and loss-making across multiple year-ends."
    )
    if recovery_summary.empty:
        st.info("No year-end loss-making open positions were found in this simulation.")
    else:
        st.dataframe(recovery_summary, use_container_width=True)
    st.subheader("Detailed Year-End Loss Cohorts")
    st.dataframe(recovery, use_container_width=True)

    st.header("Current Open Positions")
    st.dataframe(open_positions, use_container_width=True)
    st.header("Booked Exits")
    st.dataframe(exits, use_container_width=True)
    st.header("All Entries")
    st.dataframe(entries, use_container_width=True)
    st.header("Skipped Signals")
    st.dataframe(skipped, use_container_width=True)
    st.header("Portfolio Equity Curve")
    st.line_chart(equity.set_index("Date")["Portfolio Equity"])

    output = io.BytesIO()
    csv_files = {
        "portfolio_summary.csv": summary,
        "yearly_portfolio.csv": yearly,
        "entries.csv": entries,
        "booked_exits.csv": exits,
        "year_end_open_positions.csv": open_positions,
        "equity_curve.csv": equity,
        "skipped_signals.csv": skipped,
        "loss_recovery_detail.csv": recovery,
        "loss_recovery_yearly_summary.csv": recovery_summary,
    }
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as zf:
        for filename, frame in csv_files.items():
            zf.writestr(filename, frame.to_csv(index=False))
        zf.writestr(
            "README.txt",
            "KJ AI Trader 11.34 - Educational synthetic simulation only.\n"
            "All price series are randomly generated and are not real market data.\n"
            "Loss recovery cohorts capture each year-end open position with negative P&L.\n"
            "Crossed above entry means price later traded above the original entry price.\n"
            "Target booked means the synthetic price later reached the stored target.\n"
            "A holding can be counted in more than one year-end cohort.\n"
        )

    st.download_button(
        "DOWNLOAD COMPLETE 11.34 REPORT ZIP",
        data=output.getvalue(),
        file_name="KJ_AI_Trader_11_34_Loss_Recovery_Report.zip",
        mime="application/zip",
    )
