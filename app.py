import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
import io
import zipfile

# KJ AI Trader 11.22 — multi-position swing research engine
# Historical virtual simulation only. No broker connection or live orders.

st.set_page_config(page_title="KJ AI Trader 11.22", page_icon="📈", layout="wide")
st.title("📈 KJ AI Trader 11.22 — Multi-Position Swing Research")
st.caption("Daily OHLCV swing research | Independent positions | No broker connection or live orders")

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
    two_below20 = below20 & below20.shift(1).fillna(False)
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
    return buy.fillna(False), sell.fillna(False), checks, old_checks, new_checks

def run_test(data_map, name, capital, risk_pct, alloc_pct, bps,
             stop_mult=2.0, max_per_stock=5, max_total=12):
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
        b, s, checks, oldc, newc = make_signals(df, family, exit_mode)
        sig[stock] = {"df":df, "buy":b, "sell":s, "checks":checks,
                      "old":oldc, "new":newc}

    fee = bps / 10000.0
    cash = float(capital)
    positions = []  # Each entry is an independent position dictionary.
    trades, audit, filters, equity_rows = [], [], [], []
    next_id = 1

    def close_pos(p, date, price, reason):
        nonlocal cash, positions
        exit_fee = p["qty"] * price * fee
        cash += p["qty"] * price - exit_fee
        gross = (price - p["entry"]) * p["qty"]
        net = gross - p["entry_fee"] - exit_fee
        trades.append({
            "Position ID":p["id"], "Test":name, "Stock":p["stock"],
            "Entry Date":p["entry_date"].date(), "Exit Date":pd.Timestamp(date).date(),
            "Entry Price ₹":round(p["entry"],2), "Exit Price ₹":round(price,2),
            "Quantity":p["qty"], "Invested ₹":round(p["entry"]*p["qty"],2),
            "Planned Risk ₹":round(p["planned_risk"],2),
            "Gross P&L ₹":round(gross,2), "Entry Fee ₹":round(p["entry_fee"],2),
            "Exit Fee ₹":round(exit_fee,2), "Net P&L ₹":round(net,2),
            "Return %":round(net/max(p["entry"]*p["qty"],1)*100,2),
            "Exit Reason":reason
        })
        positions = [x for x in positions if x["id"] != p["id"]]

    for date in dates:
        todays = {s: sig[s]["df"].index.get_loc(date)
                  for s in sorted(usable) if date in sig[s]["df"].index}

        # 1) Manage every open position independently. Exit signal uses prior close.
        for p in list(positions):
            stock = p["stock"]
            if stock not in todays:
                continue
            i = todays[stock]
            if i <= 0:
                continue
            df = sig[stock]["df"]
            row, prev = df.iloc[i], df.iloc[i-1]
            op, hi, lo = float(row.Open), float(row.High), float(row.Low)
            if bool(sig[stock]["sell"].iloc[i-1]):
                close_pos(p, date, op, "NEXT-OPEN SIGNAL EXIT")
                continue
            if family == "HYBRID":
                p["highclose"] = max(p["highclose"], float(prev.Close))
                p["stop"] = max(p["stop"], p["highclose"] - 3*float(prev.ATR))
            px, reason = None, None
            if op <= p["stop"]:
                px, reason = op, "STOP GAP"
            elif lo <= p["stop"]:
                px, reason = p["stop"], "STOP"
            elif p["target"] < float("inf") and op >= p["target"]:
                px, reason = op, "TARGET GAP"
            elif p["target"] < float("inf") and hi >= p["target"]:
                px, reason = p["target"], "TARGET"
            if px is not None:
                close_pos(p, date, px, reason)

        # 2) Process fresh signals; do not block just because same stock has another position.
        for stock in sorted(usable):
            if stock not in todays:
                continue
            i = todays[stock]
            if i <= 0:
                continue
            df = sig[stock]["df"]
            prev = df.iloc[i-1]
            checks = sig[stock]["checks"]
            failed = [k for k,v in checks.items() if not bool(v.iloc[i-1])]
            filters.append({
                "Test":name, "Stock":stock, "Signal Date":pd.Timestamp(df.index[i-1]).date(),
                "BUY Signal":bool(sig[stock]["buy"].iloc[i-1]),
                "Failed Active Filters":", ".join(failed) if failed else "NONE — BUY SIGNAL"
            })
            if not bool(sig[stock]["buy"].iloc[i-1]):
                continue

            op = float(df.iloc[i].Open)
            same_stock = [p for p in positions if p["stock"] == stock]
            base_audit = {
                "Test":name, "Stock":stock,
                "Signal Date":pd.Timestamp(df.index[i-1]).date(),
                "Entry Date":pd.Timestamp(date).date(),
                "Signal Close ₹":round(float(prev.Close),2),
                "Next Open ₹":round(op,2),
                "Open Positions In Stock":len(same_stock),
                "Cash Before Entry ₹":round(cash,2),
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

            marked_equity = cash
            for p in positions:
                hdf = sig[p["stock"]]["df"]
                if date in hdf.index:
                    marked_equity += p["qty"] * float(hdf.loc[date,"Open"])
            risk_cash = max(0.0, marked_equity*risk_pct/100)
            alloc_cash = max(0.0, marked_equity*alloc_pct/100)
            stop_dist = (3.0 if family == "HYBRID" else stop_mult)*atr
            per_share = op*(1+fee)
            q_risk = int(risk_cash/stop_dist) if stop_dist > 0 else 0
            q_alloc = int(alloc_cash/per_share) if per_share > 0 else 0
            q_cash = int(cash/per_share) if per_share > 0 else 0
            qty = min(q_risk,q_alloc,q_cash)
            audit_row = {
                **base_audit, "Position ID":f"P{next_id:04d}",
                "Risk Budget ₹":round(risk_cash,2), "Allocation Cap ₹":round(alloc_cash,2),
                "Stop Distance ₹":round(stop_dist,2), "Qty by Risk":q_risk,
                "Qty by Allocation":q_alloc, "Qty by Cash":q_cash,
                "Quantity":qty
            }
            if qty <= 0:
                audit.append({**audit_row,"Status":"REJECTED — ZERO QUANTITY"})
                continue
            entry_fee = qty*op*fee
            total_cost = qty*op+entry_fee
            if total_cost > cash:
                audit.append({**audit_row,"Status":"REJECTED — INSUFFICIENT CASH"})
                continue

            p = {
                "id":f"P{next_id:04d}", "stock":stock, "qty":qty,
                "entry":op, "entry_fee":entry_fee, "entry_date":pd.Timestamp(date),
                "stop":op-stop_dist,
                "target":op+2*stop_dist if family != "HYBRID" else float("inf"),
                "highclose":op, "planned_risk":qty*stop_dist
            }
            next_id += 1
            cash -= total_cost
            positions.append(p)
            audit.append({**audit_row,"Status":"EXECUTED"})

            # Conservative same-day stop-first rule.
            lo, hi = float(df.iloc[i].Low), float(df.iloc[i].High)
            if lo <= p["stop"]:
                close_pos(p,date,min(op,p["stop"]),"ENTRY-DAY STOP")
            elif p["target"] < float("inf") and hi >= p["target"]:
                close_pos(p,date,max(op,p["target"]),"ENTRY-DAY TARGET")

        # 3) Mark all open positions to daily close.
        marked = cash
        for p in positions:
            df = sig[p["stock"]]["df"]
            if date in df.index:
                marked += p["qty"]*float(df.loc[date,"Close"])
        equity_rows.append({"Date":date,"Equity ₹":marked,"Open Positions":len(positions)})

    final_date = dates[-1]
    open_rows = []
    for p in positions:
        df = sig[p["stock"]]["df"]
        last = df[df.index <= final_date].iloc[-1]
        mark = float(last.Close)
        exit_fee = p["qty"]*mark*fee
        gross = (mark-p["entry"])*p["qty"]
        net = gross-p["entry_fee"]-exit_fee
        open_rows.append({
            "Position ID":p["id"],"Test":name,"Stock":p["stock"],
            "Entry Date":p["entry_date"].date(),"Entry Price ₹":round(p["entry"],2),
            "Quantity":p["qty"],"Invested ₹":round(p["entry"]*p["qty"],2),
            "Month-End Close ₹":round(mark,2),"Market Value ₹":round(mark*p["qty"],2),
            "Gross Unrealised P&L ₹":round(gross,2),
            "Entry Fee ₹":round(p["entry_fee"],2),"Estimated Exit Fee ₹":round(exit_fee,2),
            "Net Unrealised P&L ₹":round(net,2),"Stop ₹":round(p["stop"],2),
            "Target ₹":round(p["target"],2) if np.isfinite(p["target"]) else "TRAILING"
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
    gp = float(wins["Net P&L ₹"].sum()) if not wins.empty else 0.0
    gl = abs(float(losses["Net P&L ₹"].sum())) if not losses.empty else 0.0
    pf = gp/gl if gl > 0 else (float("inf") if gp > 0 else 0.0)
    win_rate = len(wins)/len(trade_df)*100 if not trade_df.empty else 0.0
    gross_equity = float(eq["Equity ₹"].iloc[-1]) if not eq.empty else capital
    est_exit = float(open_df["Estimated Exit Fee ₹"].sum()) if not open_df.empty else 0.0
    net_equity = gross_equity-est_exit
    dd = float((eq["Equity ₹"]/eq["Equity ₹"].cummax()-1).min()*100) if not eq.empty else 0.0
    expectancy = float(trade_df["Net P&L ₹"].mean()) if not trade_df.empty else np.nan

    summary = {
        "Test":name,"Entry Family":family,"Cost BPS/side":bps,
        "Final Net Equity ₹":round(net_equity,2),
        "Realised P&L ₹":round(realised,2),"Unrealised P&L ₹":round(unreal,2),
        "Open Positions":len(open_df),"Return %":round((net_equity/capital-1)*100,2),
        "Closed Trades":len(trade_df),"Win Rate %":round(win_rate,2),
        "Profit Factor":fmt_pf(pf),"Expectancy / Trade ₹":round(expectancy,2) if np.isfinite(expectancy) else "N/A",
        "Max Drawdown %":round(dd,2)
    }
    return {"summary":summary,"trades":trade_df,"open":open_df,
            "audit":pd.DataFrame(audit),"filters":pd.DataFrame(filters),
            "equity":eq,"positions":positions}

def make_zip(reports):
    mem=io.BytesIO()
    with zipfile.ZipFile(mem,"w",zipfile.ZIP_DEFLATED) as z:
        for name,df in reports.items():
            z.writestr(f"11_22_{name}.csv",df.to_csv(index=False).encode("utf-8"))
        z.writestr("README.txt",
            "KJ AI Trader 11.22. Daily OHLCV swing research only. "
            "Each open position has a unique Position ID and independent stop/target/exit. "
            "Same-stock re-entries are permitted up to configured caps. "
            "Entries use prior completed daily signal and next session open. "
            "Month-end open positions are marked, not counted as closed trades. "
            "Historical simulation only; no live orders; not a guarantee of future results.")
    mem.seek(0)
    return mem.getvalue()

st.sidebar.header("11.22 Research Settings")
st.sidebar.info("Fixed historical test window: 01-Nov-2026 to 30-Nov-2026")
capital=st.sidebar.number_input("Starting virtual capital (₹)",10000,10000000,100000,10000)
risk=st.sidebar.slider("Risk budget per entry (%)",0.25,3.0,1.0,0.25)
allocation=st.sidebar.slider("Maximum allocation per position (%)",5,50,20,5)
cost=st.sidebar.number_input("Transaction cost per side (BPS)",0,100,10,1)
max_stock=st.sidebar.slider("Maximum simultaneous positions per stock",1,10,5,1)
max_total=st.sidebar.slider("Maximum simultaneous portfolio positions",1,30,12,1)
stop_mult=st.sidebar.selectbox("Base ATR stop multiplier",[1.5,2.0,2.5],index=1)
run=st.sidebar.button("RUN 11.22 RESEARCH",type="primary",use_container_width=True)

st.info("11.22 fixes the one-position-per-stock restriction. Every entry receives a unique Position ID and its own quantity, stop, target, fees and exit record. The same four stocks and November 2026 window are retained for comparison. This is daily swing research, not intraday validation.")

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
        except Exception as e:
            errors[stock]=str(e)[:200]
        progress.progress(n/len(STOCKS))
    if not data_map:
        st.error("No stock data could be loaded. Try again later.")
    else:
        results={}
        for n,name in enumerate(TESTS,1):
            status.write(f"Running {name}...")
            results[name]=run_test(data_map,name,capital,risk,allocation,cost,
                                   stop_mult,max_stock,max_total)
            progress.progress((len(STOCKS)+n)/(len(STOCKS)+len(TESTS)))
        reports={
            "strategy_comparison":pd.DataFrame([x["summary"] for x in results.values() if x]),
            "closed_trades":pd.concat([x["trades"] for x in results.values() if x and not x["trades"].empty],ignore_index=True) if any(x and not x["trades"].empty for x in results.values()) else pd.DataFrame(),
            "open_positions":pd.concat([x["open"] for x in results.values() if x and not x["open"].empty],ignore_index=True) if any(x and not x["open"].empty for x in results.values()) else pd.DataFrame(),
            "signal_entry_audit":pd.concat([x["audit"] for x in results.values() if x and not x["audit"].empty],ignore_index=True) if any(x and not x["audit"].empty for x in results.values()) else pd.DataFrame(),
            "filter_diagnostics":pd.concat([x["filters"] for x in results.values() if x and not x["filters"].empty],ignore_index=True) if any(x and not x["filters"].empty for x in results.values()) else pd.DataFrame(),
            "daily_equity":pd.concat([x["equity"].assign(Test=name).reset_index() for name,x in results.items() if x and not x["equity"].empty],ignore_index=True) if any(x and not x["equity"].empty for x in results.values()) else pd.DataFrame(),
            "data_warnings":pd.DataFrame([{"Stock":k,"Warning":v} for k,v in errors.items()])
        }
        st.session_state["kj1122"]={"results":results,"reports":reports,"errors":errors,
            "settings":{"Version":"11.22","Test Window":"2026-11-01 to 2026-11-30",
            "Data":"10 years daily OHLCV; daily swing only","Capital ₹":capital,
            "Risk per entry %":risk,"Allocation per position %":allocation,
            "Cost BPS/side":cost,"Max positions/stock":max_stock,
            "Max portfolio positions":max_total,"ATR stop multiplier":stop_mult}}
        progress.progress(1.0)
        status.success("11.22 research completed.")

state=st.session_state.get("kj1122")
if state:
    st.divider()
    st.header("1. Research Settings")
    st.json(state["settings"])
    r=state["reports"]
    show_table("2. Strategy comparison",r["strategy_comparison"])
    show_table("3. Closed trade ledger — unique Position IDs",r["closed_trades"])
    show_table("4. Open positions — each position independent",r["open_positions"])
    show_table("5. Signal and execution audit",r["signal_entry_audit"])
    show_table("6. Entry filter diagnostics",r["filter_diagnostics"])
    show_table("7. Daily equity",r["daily_equity"])
    if not r["strategy_comparison"].empty:
        st.header("8. Equity curves")
        for name,res in state["results"].items():
            if not res or res["equity"].empty:
                continue
            fig=go.Figure()
            fig.add_trace(go.Scatter(x=res["equity"].index,y=res["equity"]["Equity ₹"],
                                     mode="lines",name=name))
            fig.add_hline(y=state["settings"]["Capital ₹"],line_dash="dash")
            fig.update_layout(title=name,height=280,yaxis_title="₹")
            st.plotly_chart(fig,use_container_width=True)
    st.header("9. Download reports")
    for name,df in r.items():
        st.download_button(f"Download {name.replace('_',' ').title()}",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name=f"11_22_{name}.csv",mime="text/csv",use_container_width=True)
    st.download_button("📦 DOWNLOAD ALL 11.22 REPORTS — ZIP",data=make_zip(r),
        file_name="KJ_AI_Trader_11_22_Reports.zip",mime="application/zip",
        type="primary",use_container_width=True)
    if state["errors"]:
        st.subheader("Data warnings")
        for k,v in state["errors"].items():
            st.warning(f"{k}: {v}")
else:
    st.info("Settings check karke RUN 11.22 RESEARCH dabayein.")

st.divider()
st.caption("KJ AI Trader 11.22 — Educational historical simulation only. "
"Daily prior completed bar generates signals; next available daily open is used for entries. "
"Each position has independent management. Multiple entries in one stock are permitted within configured limits. "
"Cash is reserved including entry fees. Position allocation is capped individually; total exposure is also limited by available cash. "
"Same-day stop-first assumption is used. Slippage, taxes, liquidity, corporate actions and data errors may differ from real markets. "
"No broker connection or live orders. No future profit is guaranteed.")
