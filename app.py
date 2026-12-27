import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
import io
import zipfile

# KJ AI Trader 11.23 — aggregate risk and exposure controlled swing research
# Historical virtual simulation only. No broker connection or live orders.

st.set_page_config(page_title="KJ AI Trader 11.23", page_icon="📈", layout="wide")
st.title("📈 KJ AI Trader 11.23 — Risk-Controlled Multi-Position Swing Research")
st.caption("Daily OHLCV swing research | Independent positions | Aggregate stock/portfolio caps | No live orders")

TEST_START = pd.Timestamp("2026-11-01")
TEST_END = pd.Timestamp("2026-11-30")

STOCKS = {
    "RELIANCE": "RELIANCE.NS",
    "SBI": "SBIN.NS",
    "BHARTI AIRTEL": "BHARTIARTL.NS",
    "SUN PHARMA": "SUNPHARMA.NS",
}

TESTS = {
    "OLD BASELINE": ("OLD", "old"),
    "OLD 2-CLOSE": ("OLD", "old_2close"),
    "OLD EMA50": ("OLD", "old_ema50"),
    "NEW BASELINE": ("NEW", "new"),
    "NEW EMA50": ("NEW", "new_ema50"),
    "HYBRID BASELINE": ("HYBRID", "hybrid"),
    "MOMENTUM BREAKOUT": ("BREAKOUT", "new_ema50"),
    "PULLBACK CONTINUATION": ("PULLBACK", "new_ema50"),
    "TREND MOMENTUM": ("MOMENTUM", "new_ema50"),
}

def show_table(title, df):
    st.subheader(title)
    if df is None or df.empty:
        st.info("No records.")
    else:
        st.dataframe(df, use_container_width=True, hide_index=True)
        with st.expander("Copy table as text"):
            st.code(df.to_string(index=False), language=None)

def fmt_pf(x):
    if not np.isfinite(x):
        return "∞"
    return f"{x:.2f}"

def indicators(raw):
    d = raw.copy()
    for n in (20, 50, 200):
        d[f"EMA{n}"] = d.Close.ewm(span=n, adjust=False).mean()
    delta = d.Close.diff()
    up, down = delta.clip(lower=0), -delta.clip(upper=0)
    au = up.ewm(alpha=1/14, adjust=False).mean()
    ad = down.ewm(alpha=1/14, adjust=False).mean().replace(0, np.nan)
    d["RSI"] = 100 - 100 / (1 + au / ad)
    tr = pd.concat([
        d.High - d.Low,
        (d.High - d.Close.shift()).abs(),
        (d.Low - d.Close.shift()).abs()
    ], axis=1).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1/14, adjust=False).mean()
    d["VolumeRatio"] = d.Volume / d.Volume.rolling(20).mean().replace(0, np.nan)
    d["EMA50_Rising"] = d.EMA50 > d.EMA50.shift(5)
    d["Prior20High"] = d.High.rolling(20).max().shift(1)
    d["Return63"] = d.Close.pct_change(63)
    return d.replace([np.inf, -np.inf], np.nan).dropna()

@st.cache_data(ttl=3600)
def load_data(symbol):
    d = yf.download(symbol, period="10y", interval="1d",
                    auto_adjust=True, progress=False, threads=False)
    if d is None or d.empty:
        return pd.DataFrame()
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    cols = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in d.columns for c in cols):
        return pd.DataFrame()
    d = d[cols].apply(pd.to_numeric, errors="coerce").dropna()
    d.index = pd.to_datetime(d.index)
    if getattr(d.index, "tz", None) is not None:
        d.index = d.index.tz_localize(None)
    return indicators(d) if len(d) > 260 else pd.DataFrame()

def make_signals(d, family, exit_mode):
    below20 = d.Close < d.EMA20
    old_checks = {
        "Close > EMA200": d.Close > d.EMA200,
        "EMA20 > EMA50": d.EMA20 > d.EMA50,
        "EMA50 > EMA200": d.EMA50 > d.EMA200,
        "RSI 50-68": d.RSI.between(50, 68),
        "VolumeRatio >= 0.8": d.VolumeRatio >= 0.8,
    }
    new_checks = {
        "Close > EMA200": d.Close > d.EMA200,
        "Close > EMA50": d.Close > d.EMA50,
        "EMA20 > EMA50": d.EMA20 > d.EMA50,
        "EMA50 > EMA200": d.EMA50 > d.EMA200,
        "EMA50 Rising": d.EMA50_Rising,
        "RSI 52-67": d.RSI.between(52, 67),
        "VolumeRatio >= 0.9": d.VolumeRatio >= 0.9,
    }
    if family == "OLD":
        checks = old_checks
    elif family in ("NEW", "HYBRID"):
        checks = new_checks
    elif family == "BREAKOUT":
        checks = {
            "Close > EMA200": d.Close > d.EMA200,
            "EMA50 > EMA200": d.EMA50 > d.EMA200,
            "EMA50 Rising": d.EMA50_Rising,
            "Close > Prior 20-Day High": d.Close > d.Prior20High,
            "RSI 55-75": d.RSI.between(55, 75),
            "VolumeRatio >= 1.0": d.VolumeRatio >= 1.0,
        }
    elif family == "PULLBACK":
        checks = {
            "Close > EMA200": d.Close > d.EMA200,
            "EMA50 > EMA200": d.EMA50 > d.EMA200,
            "EMA50 Rising": d.EMA50_Rising,
            "Low <= EMA20": d.Low <= d.EMA20,
            "Close > EMA20": d.Close > d.EMA20,
            "RSI 50-68": d.RSI.between(50, 68),
        }
    else:
        checks = {
            "Close > EMA200": d.Close > d.EMA200,
            "EMA50 > EMA200": d.EMA50 > d.EMA200,
            "EMA50 Rising": d.EMA50_Rising,
            "63-Day Return > 0": d.Return63 > 0,
            "RSI 50-72": d.RSI.between(50, 72),
            "VolumeRatio >= 0.8": d.VolumeRatio >= 0.8,
        }
    buy = pd.Series(True, index=d.index)
    for c in checks.values():
        buy &= c
    if exit_mode == "old":
        sell = below20 | (d.RSI < 45)
    elif exit_mode == "old_2close":
        sell = (below20 & below20.shift(1).fillna(False)) | (d.RSI < 45)
    elif exit_mode == "old_ema50":
        sell = (d.Close < d.EMA50) | (d.RSI < 45)
    elif exit_mode == "new":
        sell = (below20 & below20.shift(1).fillna(False)) | (d.RSI < 42)
    elif exit_mode == "new_ema50":
        sell = (d.Close < d.EMA50) | (d.RSI < 42)
    else:
        sell = (d.Close < d.EMA50) | (below20 & below20.shift(1).fillna(False)) | (d.RSI < 40)
    return buy.fillna(False), sell.fillna(False), checks

def run_test(data_map, name, capital, risk_pct, position_alloc_pct,
             stock_cap_pct, portfolio_cap_pct, aggregate_risk_pct,
             bps, stop_mult=2.0, max_per_stock=5, max_total=12):
    family, exit_mode = TESTS[name]
    usable = {k:v for k,v in data_map.items() if v is not None and not v.empty}
    if not usable:
        return None
    sig = {}
    all_dates = sorted(set().union(*[set(x.index) for x in usable.values()]))
    dates = [x for x in all_dates if TEST_START <= pd.Timestamp(x) <= TEST_END]
    if not dates:
        return None
    for stock, df in usable.items():
        b, s, checks = make_signals(df, family, exit_mode)
        sig[stock] = {"df":df, "buy":b, "sell":s, "checks":checks}

    fee = bps / 10000.0
    cash = float(capital)
    positions = []
    trades, audit, filters, equity_rows, exposure_rows = [], [], [], [], []
    next_id = 1

    def marked_equity(date):
        value = cash
        for pos in positions:
            frame = sig[pos["stock"]]["df"]
            eligible = frame.loc[frame.index <= date]
            if not eligible.empty:
                value += pos["qty"] * float(eligible.iloc[-1].Close)
        return value

    def current_stock_value(stock, date, price=None):
        total = 0.0
        for pos in positions:
            if pos["stock"] != stock:
                continue
            frame = sig[stock]["df"]
            if price is not None:
                mark = price
            else:
                eligible = frame.loc[frame.index <= date]
                mark = float(eligible.iloc[-1].Close) if not eligible.empty else pos["entry"]
            total += pos["qty"] * mark
        return total

    def current_total_exposure(date, override_stock=None, override_price=None):
        total = 0.0
        for pos in positions:
            frame = sig[pos["stock"]]["df"]
            if pos["stock"] == override_stock and override_price is not None:
                mark = override_price
            else:
                eligible = frame.loc[frame.index <= date]
                mark = float(eligible.iloc[-1].Close) if not eligible.empty else pos["entry"]
            total += pos["qty"] * mark
        return total

    def current_open_risk():
        return sum(max(0.0, (p["entry"] - p["stop"]) * p["qty"]) for p in positions)

    def close_pos(pos, date, price, reason):
        nonlocal cash, positions
        exit_fee = pos["qty"] * price * fee
        cash += pos["qty"] * price - exit_fee
        gross = (price - pos["entry"]) * pos["qty"]
        net = gross - pos["entry_fee"] - exit_fee
        trades.append({
            "Position ID":pos["id"], "Test":name, "Stock":pos["stock"],
            "Entry Date":pos["entry_date"].date(), "Exit Date":pd.Timestamp(date).date(),
            "Entry Price ₹":round(pos["entry"],2), "Exit Price ₹":round(price,2),
            "Quantity":pos["qty"], "Invested ₹":round(pos["entry"]*pos["qty"],2),
            "Planned Risk ₹":round(pos["planned_risk"],2),
            "Gross P&L ₹":round(gross,2), "Entry Fee ₹":round(pos["entry_fee"],2),
            "Exit Fee ₹":round(exit_fee,2), "Net P&L ₹":round(net,2),
            "Return %":round(net/max(pos["entry"]*pos["qty"],1)*100,2),
            "Exit Reason":reason
        })
        positions = [x for x in positions if x["id"] != pos["id"]]

    for date in dates:
        todays = {stock: sig[stock]["df"].index.get_loc(date)
                  for stock in sorted(usable) if date in sig[stock]["df"].index}

        # Exit management: prior completed-bar signal, then current-day OHLC stop/target.
        for pos in list(positions):
            stock = pos["stock"]
            if stock not in todays:
                continue
            i = todays[stock]
            if i <= 0:
                continue
            frame = sig[stock]["df"]
            row, prev = frame.iloc[i], frame.iloc[i-1]
            op, hi, lo = float(row.Open), float(row.High), float(row.Low)
            if bool(sig[stock]["sell"].iloc[i-1]):
                close_pos(pos, date, op, "NEXT-OPEN SIGNAL EXIT")
                continue
            if family == "HYBRID":
                pos["highclose"] = max(pos["highclose"], float(prev.Close))
                pos["stop"] = max(pos["stop"], pos["highclose"] - 3*float(prev.ATR))
            px, reason = None, None
            # Conservative assumption: if stop and target both trade in one daily bar, stop wins.
            if op <= pos["stop"]:
                px, reason = op, "STOP GAP"
            elif lo <= pos["stop"]:
                px, reason = pos["stop"], "STOP"
            elif np.isfinite(pos["target"]) and op >= pos["target"]:
                px, reason = op, "TARGET GAP"
            elif np.isfinite(pos["target"]) and hi >= pos["target"]:
                px, reason = pos["target"], "TARGET"
            if px is not None:
                close_pos(pos, date, px, reason)

        # Entry management: all limits are aggregate, not per-position-only.
        for stock in sorted(usable):
            if stock not in todays:
                continue
            i = todays[stock]
            if i <= 0:
                continue
            frame = sig[stock]["df"]
            prev = frame.iloc[i-1]
            checks = sig[stock]["checks"]
            failed = [label for label, values in checks.items() if not bool(values.iloc[i-1])]
            signal_date = pd.Timestamp(frame.index[i-1]).date()
            is_buy = bool(sig[stock]["buy"].iloc[i-1])
            filters.append({
                "Test":name, "Stock":stock, "Signal Date":signal_date,
                "BUY Signal":is_buy,
                "Failed Active Filters":", ".join(failed) if failed else "NONE — BUY SIGNAL"
            })
            if not is_buy:
                continue

            op = float(frame.iloc[i].Open)
            same_stock = [p for p in positions if p["stock"] == stock]
            eq_now = marked_equity(date)
            stock_value = current_stock_value(stock, date, price=op)
            total_exposure = current_total_exposure(date, override_stock=stock, override_price=op)
            open_risk = current_open_risk()
            stock_cap = eq_now * stock_cap_pct / 100
            portfolio_cap = eq_now * portfolio_cap_pct / 100
            total_risk_cap = eq_now * aggregate_risk_pct / 100
            base_audit = {
                "Test":name, "Stock":stock, "Signal Date":signal_date,
                "Entry Date":pd.Timestamp(date).date(), "Signal Close ₹":round(float(prev.Close),2),
                "Next Open ₹":round(op,2), "Open Positions In Stock":len(same_stock),
                "Cash Before Entry ₹":round(cash,2), "Marked Equity ₹":round(eq_now,2),
                "Existing Stock Exposure ₹":round(stock_value,2),
                "Existing Portfolio Exposure ₹":round(total_exposure,2),
                "Existing Open Risk ₹":round(open_risk,2)
            }
            if len(positions) >= max_total:
                audit.append({**base_audit,"Position ID":"","Quantity":0,
                              "Status":"SKIPPED — MAX PORTFOLIO POSITIONS"})
                continue
            if len(same_stock) >= max_per_stock:
                audit.append({**base_audit,"Position ID":"","Quantity":0,
                              "Status":"SKIPPED — MAX POSITIONS IN STOCK"})
                continue
            atr = float(prev.ATR)
            if not np.isfinite(atr) or atr <= 0 or not np.isfinite(op) or op <= 0:
                audit.append({**base_audit,"Position ID":"","Quantity":0,
                              "Status":"REJECTED — INVALID ATR / OPEN"})
                continue

            stop_dist = (3.0 if family == "HYBRID" else stop_mult) * atr
            risk_remaining = max(0.0, total_risk_cap - open_risk)
            risk_budget = min(eq_now * risk_pct / 100, risk_remaining)
            position_cap = eq_now * position_alloc_pct / 100
            stock_remaining = max(0.0, stock_cap - stock_value)
            portfolio_remaining = max(0.0, portfolio_cap - total_exposure)
            allowed_allocation = min(position_cap, stock_remaining, portfolio_remaining)
            per_share_cost = op * (1 + fee)
            q_risk = int(risk_budget / stop_dist) if stop_dist > 0 else 0
            q_position = int(position_cap / per_share_cost) if per_share_cost > 0 else 0
            q_stock = int(stock_remaining / per_share_cost) if per_share_cost > 0 else 0
            q_portfolio = int(portfolio_remaining / per_share_cost) if per_share_cost > 0 else 0
            q_cash = int(cash / per_share_cost) if per_share_cost > 0 else 0
            qty = min(q_risk, q_position, q_stock, q_portfolio, q_cash)

            audit_row = {
                **base_audit, "Risk Budget Available ₹":round(risk_budget,2),
                "Position Allocation Cap ₹":round(position_cap,2),
                "Stock Allocation Cap ₹":round(stock_cap,2),
                "Remaining Stock Allocation ₹":round(stock_remaining,2),
                "Portfolio Exposure Cap ₹":round(portfolio_cap,2),
                "Remaining Portfolio Exposure ₹":round(portfolio_remaining,2),
                "Aggregate Open Risk Cap ₹":round(total_risk_cap,2),
                "Qty by Risk":q_risk, "Qty by Position Cap":q_position,
                "Qty by Stock Cap":q_stock, "Qty by Portfolio Cap":q_portfolio,
                "Qty by Cash":q_cash, "Quantity":qty
            }
            if qty <= 0:
                reasons = []
                if risk_budget <= 0: reasons.append("aggregate risk cap")
                if stock_remaining <= 0: reasons.append("stock allocation cap")
                if portfolio_remaining <= 0: reasons.append("portfolio exposure cap")
                if cash <= 0: reasons.append("cash")
                why = ", ".join(reasons) if reasons else "position sizing limits"
                audit.append({**audit_row,"Status":f"SKIPPED — ZERO SIZE ({why})"})
                continue

            entry_fee = qty * op * fee
            total_cost = qty * op + entry_fee
            if total_cost > cash + 1e-8:
                audit.append({**audit_row,"Status":"REJECTED — INSUFFICIENT CASH"})
                continue

            pos_id = f"P{next_id:05d}"
            pos = {
                "id":pos_id, "stock":stock, "qty":qty, "entry":op,
                "entry_fee":entry_fee, "entry_date":pd.Timestamp(date),
                "stop":op-stop_dist,
                "target":op+2*stop_dist if family != "HYBRID" else float("inf"),
                "highclose":op, "planned_risk":qty*stop_dist
            }
            next_id += 1
            cash -= total_cost
            positions.append(pos)
            audit.append({**audit_row,"Position ID":pos_id,"Status":"EXECUTED"})

            # Conservative entry-day handling. If both levels touched, stop is assumed first.
            lo, hi = float(frame.iloc[i].Low), float(frame.iloc[i].High)
            if lo <= pos["stop"]:
                close_pos(pos,date,min(op,pos["stop"]),"ENTRY-DAY STOP")
            elif np.isfinite(pos["target"]) and hi >= pos["target"]:
                close_pos(pos,date,max(op,pos["target"]),"ENTRY-DAY TARGET")

        marked = marked_equity(date)
        stock_exp = {}
        for pos in positions:
            frame = sig[pos["stock"]]["df"]
            eligible = frame.loc[frame.index <= date]
            mark = float(eligible.iloc[-1].Close) if not eligible.empty else pos["entry"]
            stock_exp[pos["stock"]] = stock_exp.get(pos["stock"],0.0) + pos["qty"]*mark
        exposure_rows.append({
            "Date":date, "Equity ₹":round(marked,2),
            "Cash ₹":round(cash,2), "Open Positions":len(positions),
            "Total Exposure ₹":round(sum(stock_exp.values()),2),
            "Open Risk ₹":round(current_open_risk(),2),
            "Stock Exposure Breakdown": " | ".join(f"{k}: ₹{v:.0f}" for k,v in sorted(stock_exp.items()))
        })
        equity_rows.append({"Date":date,"Equity ₹":marked,"Open Positions":len(positions)})

    final_date = dates[-1]
    open_rows = []
    for pos in positions:
        frame = sig[pos["stock"]]["df"]
        eligible = frame.loc[frame.index <= final_date]
        if eligible.empty:
            continue
        last = eligible.iloc[-1]
        mark = float(last.Close)
        exit_fee = pos["qty"] * mark * fee
        gross = (mark-pos["entry"]) * pos["qty"]
        net = gross-pos["entry_fee"]-exit_fee
        open_rows.append({
            "Position ID":pos["id"],"Test":name,"Stock":pos["stock"],
            "Entry Date":pos["entry_date"].date(),"Entry Price ₹":round(pos["entry"],2),
            "Quantity":pos["qty"],"Invested ₹":round(pos["entry"]*pos["qty"],2),
            "Month-End Close ₹":round(mark,2),"Market Value ₹":round(mark*pos["qty"],2),
            "Gross Unrealised P&L ₹":round(gross,2),
            "Entry Fee ₹":round(pos["entry_fee"],2),"Estimated Exit Fee ₹":round(exit_fee,2),
            "Net Unrealised P&L ₹":round(net,2),"Stop ₹":round(pos["stop"],2),
            "Target ₹":round(pos["target"],2) if np.isfinite(pos["target"]) else "TRAILING"
        })

    trade_df = pd.DataFrame(trades)
    open_df = pd.DataFrame(open_rows)
    eq = pd.DataFrame(equity_rows)
    if not eq.empty:
        eq = eq.drop_duplicates("Date",keep="last").set_index("Date").sort_index()
    realised = float(trade_df["Net P&L ₹"].sum()) if not trade_df.empty else 0.0
    unreal = float(open_df["Net Unrealised P&L ₹"].sum()) if not open_df.empty else 0.0
    wins = trade_df[trade_df["Net P&L ₹"] > 0] if not trade_df.empty else pd.DataFrame()
    losses = trade_df[trade_df["Net P&L ₹"] < 0] if not trade_df.empty else pd.DataFrame()
    gross_profit = float(wins["Net P&L ₹"].sum()) if not wins.empty else 0.0
    gross_loss = abs(float(losses["Net P&L ₹"].sum())) if not losses.empty else 0.0
    pf = gross_profit/gross_loss if gross_loss > 0 else (float("inf") if gross_profit > 0 else 0.0)
    win_rate = len(wins)/len(trade_df)*100 if not trade_df.empty else 0.0
    gross_equity = float(eq["Equity ₹"].iloc[-1]) if not eq.empty else capital
    estimated_exit_fees = float(open_df["Estimated Exit Fee ₹"].sum()) if not open_df.empty else 0.0
    net_equity = gross_equity-estimated_exit_fees
    dd = float((eq["Equity ₹"]/eq["Equity ₹"].cummax()-1).min()*100) if not eq.empty else 0.0
    expectancy = float(trade_df["Net P&L ₹"].mean()) if not trade_df.empty else np.nan
    summary = {
        "Test":name,"Entry Family":family,"Cost BPS/side":bps,
        "Final Net Equity ₹":round(net_equity,2),
        "Realised P&L ₹":round(realised,2),"Unrealised P&L ₹":round(unreal,2),
        "Open Positions":len(open_df),"Return %":round((net_equity/capital-1)*100,2),
        "Closed Trades":len(trade_df),"Win Rate %":round(win_rate,2),
        "Profit Factor":fmt_pf(pf),
        "Expectancy / Closed Trade ₹":round(expectancy,2) if np.isfinite(expectancy) else "N/A",
        "Max Drawdown %":round(dd,2),
        "Portfolio Exposure %":round((sum(x["qty"]*float(sig[x["stock"]]["df"].loc[sig[x["stock"]]["df"].index <= final_date].iloc[-1].Close) for x in positions)/max(gross_equity,1))*100,2) if positions else 0.0,
        "Open Risk ₹":round(current_open_risk(),2)
    }
    return {"summary":summary,"trades":trade_df,"open":open_df,
            "audit":pd.DataFrame(audit),"filters":pd.DataFrame(filters),
            "equity":eq,"exposure":pd.DataFrame(exposure_rows),"positions":positions}

def make_zip(reports):
    mem=io.BytesIO()
    with zipfile.ZipFile(mem,"w",zipfile.ZIP_DEFLATED) as archive:
        for name,df in reports.items():
            archive.writestr(f"11_23_{name}.csv",df.to_csv(index=False).encode("utf-8"))
        archive.writestr("README.txt",
            "KJ AI Trader 11.23. Daily OHLCV swing research only. "
            "Independent positions have unique IDs and individual stop/target/exit records. "
            "Per-stock allocation, total portfolio exposure, aggregate open risk, cash, "
            "per-position allocation and max-position limits are applied before entry. "
            "Signals use prior completed daily bar and entries use next session open. "
            "Daily OHLC ambiguity is resolved conservatively: stop assumed before target. "
            "Month-end open positions are marked, not counted as closed trades. "
            "This is a historical virtual simulation, not a live trading system.")
    mem.seek(0)
    return mem.getvalue()

st.sidebar.header("11.23 Research Settings")
st.sidebar.info("Fixed historical test window: 01-Nov-2026 to 30-Nov-2026")
capital=st.sidebar.number_input("Starting virtual capital (₹)",10000,10000000,100000,10000)
risk=st.sidebar.slider("Risk budget per new entry (%)",0.25,3.0,1.0,0.25)
position_alloc=st.sidebar.slider("Maximum allocation per position (%)",5,50,20,5)
stock_cap=st.sidebar.slider("Maximum combined allocation per stock (%)",5,50,20,5)
portfolio_cap=st.sidebar.slider("Maximum total portfolio exposure (%)",20,100,80,5)
aggregate_risk=st.sidebar.slider("Maximum aggregate open risk (%)",1.0,10.0,3.0,0.5)
cost=st.sidebar.number_input("Transaction cost per side (BPS)",0,100,10,1)
max_stock=st.sidebar.slider("Maximum simultaneous positions per stock",1,10,5,1)
max_total=st.sidebar.slider("Maximum simultaneous portfolio positions",1,30,12,1)
stop_mult=st.sidebar.selectbox("Base ATR stop multiplier",[1.5,2.0,2.5],index=1)
run=st.sidebar.button("RUN 11.23 RESEARCH",type="primary",use_container_width=True)

st.info("11.23 adds combined per-stock allocation, total portfolio exposure and aggregate open-risk caps. Each entry remains an independent position. The same four stocks and November 2026 window are retained. Daily swing research only; not intraday validation.")

if run:
    data_map,errors={},{}
    progress=st.progress(0)
    status=st.empty()
    for n,(stock,symbol) in enumerate(STOCKS.items(),1):
        status.write(f"Loading {stock} — 10 years daily data...")
        try:
            frame=load_data(symbol)
            if frame.empty:
                errors[stock]="Data unavailable or insufficient history."
            else:
                data_map[stock]=frame
        except Exception as exc:
            errors[stock]=str(exc)[:200]
        progress.progress(n/len(STOCKS))
    if not data_map:
        st.error("No stock data could be loaded. Try again later.")
    else:
        results={}
        for n,name in enumerate(TESTS,1):
            status.write(f"Running {name}...")
            results[name]=run_test(
                data_map,name,capital,risk,position_alloc,stock_cap,
                portfolio_cap,aggregate_risk,cost,stop_mult,max_stock,max_total
            )
            progress.progress((len(STOCKS)+n)/(len(STOCKS)+len(TESTS)))
        valid=[x for x in results.values() if x]
        reports={
            "strategy_comparison":pd.DataFrame([x["summary"] for x in valid]),
            "closed_trades":pd.concat([x["trades"] for x in valid if not x["trades"].empty],ignore_index=True) if any(not x["trades"].empty for x in valid) else pd.DataFrame(),
            "open_positions":pd.concat([x["open"] for x in valid if not x["open"].empty],ignore_index=True) if any(not x["open"].empty for x in valid) else pd.DataFrame(),
            "signal_entry_audit":pd.concat([x["audit"] for x in valid if not x["audit"].empty],ignore_index=True) if any(not x["audit"].empty for x in valid) else pd.DataFrame(),
            "filter_diagnostics":pd.concat([x["filters"] for x in valid if not x["filters"].empty],ignore_index=True) if any(not x["filters"].empty for x in valid) else pd.DataFrame(),
            "daily_equity":pd.concat([x["equity"].assign(Test=name).reset_index() for name,x in results.items() if x and not x["equity"].empty],ignore_index=True) if any(x and not x["equity"].empty for x in results.values()) else pd.DataFrame(),
            "exposure_history":pd.concat([x["exposure"].assign(Test=name) for name,x in results.items() if x and not x["exposure"].empty],ignore_index=True) if any(x and not x["exposure"].empty for x in results.values()) else pd.DataFrame(),
            "data_warnings":pd.DataFrame([{"Stock":k,"Warning":v} for k,v in errors.items()])
        }
        st.session_state["kj1123"]={
            "results":results,"reports":reports,"errors":errors,
            "settings":{
                "Version":"11.23","Test Window":"2026-11-01 to 2026-11-30",
                "Data":"10 years daily OHLCV; daily swing only","Capital ₹":capital,
                "Risk per new entry %":risk,"Allocation per position %":position_alloc,
                "Combined stock allocation cap %":stock_cap,
                "Total portfolio exposure cap %":portfolio_cap,
                "Aggregate open risk cap %":aggregate_risk,
                "Cost BPS/side":cost,"Max positions/stock":max_stock,
                "Max portfolio positions":max_total,"ATR stop multiplier":stop_mult
            }
        }
        progress.progress(1.0)
        status.success("11.23 research completed.")

state=st.session_state.get("kj1123")
if state:
    st.divider()
    st.header("1. Research Settings")
    st.json(state["settings"])
    reports=state["reports"]
    show_table("2. Strategy comparison",reports["strategy_comparison"])
    show_table("3. Closed trade ledger — unique Position IDs",reports["closed_trades"])
    show_table("4. Open positions — each position independent",reports["open_positions"])
    show_table("5. Signal and execution audit — includes all caps",reports["signal_entry_audit"])
    show_table("6. Entry filter diagnostics",reports["filter_diagnostics"])
    show_table("7. Daily equity",reports["daily_equity"])
    show_table("8. Exposure and aggregate risk history",reports["exposure_history"])
    if not reports["strategy_comparison"].empty:
        st.header("9. Equity curves")
        for name,result in state["results"].items():
            if not result or result["equity"].empty:
                continue
            fig=go.Figure()
            fig.add_trace(go.Scatter(x=result["equity"].index,y=result["equity"]["Equity ₹"],
                                     mode="lines",name=name))
            fig.add_hline(y=state["settings"]["Capital ₹"],line_dash="dash")
            fig.update_layout(title=name,height=280,yaxis_title="₹")
            st.plotly_chart(fig,use_container_width=True)
    st.header("10. Download reports")
    for name,df in reports.items():
        st.download_button(
            f"Download {name.replace('_',' ').title()}",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name=f"11_23_{name}.csv",mime="text/csv",
            use_container_width=True
        )
    st.download_button(
        "📦 DOWNLOAD ALL 11.23 REPORTS — ZIP",
        data=make_zip(reports),file_name="KJ_AI_Trader_11_23_Reports.zip",
        mime="application/zip",type="primary",use_container_width=True
    )
    if state["errors"]:
        st.subheader("Data warnings")
        for stock,message in state["errors"].items():
            st.warning(f"{stock}: {message}")
else:
    st.info("Settings check karke RUN 11.23 RESEARCH dabayein.")

st.divider()
st.caption(
    "KJ AI Trader 11.23 — educational historical simulation only. "
    "Signals use prior completed daily bars; entries use next available daily open. "
    "Stock-level allocation, portfolio exposure, aggregate open risk, cash and position-count limits "
    "are checked before each entry. Each position has an independent stop/target/exit. "
    "If a daily candle touches both stop and target, stop-first is assumed conservatively. "
    "Open month-end positions remain unrealised. Slippage, taxes, liquidity, corporate actions "
    "and data quality may differ from real markets. No broker connection or live orders; "
    "no future profit is guaranteed."
)
