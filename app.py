import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
import io
import zipfile

st.set_page_config(page_title="KJ AI Trader 11.19", page_icon="📈", layout="wide")
st.title("📈 KJ AI Trader 11.19 — November Window Test")
st.caption("November 2026 Portfolio Replay | OLD BASELINE vs NEW EMA50 ATR | Historical Virtual Simulation Only")

TEST_START_DATE = pd.Timestamp("2026-11-01")
TEST_END_DATE = pd.Timestamp("2026-11-30")

STOCKS = {
    "RELIANCE": "RELIANCE.NS",
    "SBI": "SBIN.NS",
    "BHARTI AIRTEL": "BHARTIARTL.NS",
    "SUN PHARMA": "SUNPHARMA.NS"
}
PERIODS = {"1 Year": "1y", "2 Years": "2y", "5 Years": "5y", "10 Years": "10y"}
BASE_STRATEGIES = ["OLD", "NEW", "HYBRID"]
COSTS = [10, 20, 30]
RISK_LEVELS = [0.5, 1.0, 1.5, 2.0]

# Each test changes only the signal-exit rule. Entry rules and risk mechanics remain fixed.
TESTS = {
    "OLD BASELINE": ("OLD", "old"),
    "OLD 2-CLOSE": ("OLD", "old_2close"),
    "OLD EMA50": ("OLD", "old_ema50"),
    "NEW BASELINE": ("NEW", "new"),
    "NEW EMA50": ("NEW", "new_ema50"),
    "HYBRID BASELINE": ("HYBRID", "hybrid")
}


def show_table(title, frame):
    st.subheader(title)
    if frame is None or frame.empty:
        st.info("No data available.")
        return
    st.dataframe(frame, use_container_width=True, hide_index=True)
    with st.expander("Copy table as text"):
        st.code(frame.to_string(index=False), language=None)


def pf_text(value):
    if not np.isfinite(value):
        return "∞"
    return f"{value:.2f}"


def indicators(raw):
    d = raw.copy()
    for n in (20, 50, 200):
        d[f"EMA{n}"] = d.Close.ewm(span=n, adjust=False).mean()
    delta = d.Close.diff()
    up, down = delta.clip(lower=0), -delta.clip(upper=0)
    avg_up = up.ewm(alpha=1/14, adjust=False).mean()
    avg_down = down.ewm(alpha=1/14, adjust=False).mean().replace(0, np.nan)
    d["RSI"] = 100 - 100 / (1 + avg_up / avg_down)
    tr = pd.concat([d.High-d.Low, (d.High-d.Close.shift()).abs(),
                    (d.Low-d.Close.shift()).abs()], axis=1).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1/14, adjust=False).mean()
    d["VolumeRatio"] = d.Volume / d.Volume.rolling(20).mean().replace(0, np.nan)
    d["EMA50_Rising"] = d.EMA50 > d.EMA50.shift(5)
    return d.replace([np.inf, -np.inf], np.nan).dropna()


@st.cache_data(ttl=3600)
def load_data(symbol, period):
    d = yf.download(symbol, period=period, interval="1d", auto_adjust=True, progress=False)
    if d is None or d.empty:
        return pd.DataFrame()
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    cols = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in d.columns for c in cols):
        return pd.DataFrame()
    d = d[cols].apply(pd.to_numeric, errors="coerce").dropna()
    return indicators(d) if len(d) > 220 else pd.DataFrame()


def make_signals(d, entry_strategy, exit_mode):
    below20 = d.Close < d.EMA20
    two_below20 = below20 & below20.shift(1).fillna(False)
    trend = (
        (d.Close > d.EMA200) & (d.Close > d.EMA50)
        & (d.EMA20 > d.EMA50) & (d.EMA50 > d.EMA200)
        & d.EMA50_Rising & d.RSI.between(52, 67)
        & (d.VolumeRatio >= 0.9)
    )
    if entry_strategy == "OLD":
        buy = (
            (d.Close > d.EMA200) & (d.EMA20 > d.EMA50)
            & (d.EMA50 > d.EMA200) & d.RSI.between(50, 68)
            & (d.VolumeRatio >= 0.8)
        )
    else:
        buy = trend & d.RSI.notna()

    if exit_mode == "old":
        sell = below20 | (d.RSI < 45)
    elif exit_mode == "old_2close":
        sell = two_below20 | (d.RSI < 45)
    elif exit_mode == "old_ema50":
        sell = (d.Close < d.EMA50) | (d.RSI < 45)
    elif exit_mode == "new":
        sell = two_below20 | (d.RSI < 42)
    elif exit_mode == "new_ema50":
        sell = (d.Close < d.EMA50) | (d.RSI < 42)
    else:  # Existing HYBRID logic
        sell = (d.Close < d.EMA50) | two_below20 | (d.RSI < 40)
    return buy.fillna(False), sell.fillna(False)


def trade_stats(trades):
    t = pd.DataFrame(trades)
    if t.empty:
        return t, 0, 0.0, 0.0
    wins, losses = t[t["Net P&L"] > 0], t[t["Net P&L"] < 0]
    gp = float(wins["Net P&L"].sum()) if not wins.empty else 0.0
    gl = abs(float(losses["Net P&L"].sum())) if not losses.empty else 0.0
    pf = gp/gl if gl > 0 else (float("inf") if gp > 0 else 0.0)
    return t, len(t), len(wins)/len(t)*100, pf


def yearly_table(equity, starting_capital):
    if equity.empty:
        return pd.DataFrame(columns=["Year", "Return %"])
    annual = equity["Equity"].resample("YE").last()
    returns = annual.pct_change() * 100
    returns.iloc[0] = (annual.iloc[0] / starting_capital - 1) * 100
    return pd.DataFrame({"Year": annual.index.year.astype(int), "Return %": returns.values})


def run_portfolio(data_map, test_name, starting_capital, risk_pct, allocation_pct, bps, stop_atr_multiplier=2.0):
    entry_strategy, exit_mode = TESTS[test_name]
    usable = {k:v for k,v in data_map.items() if v is not None and not v.empty}
    if not usable:
        return None
    calendars = sorted(set().union(*[set(df.index) for df in usable.values()]))
    calendars = [d for d in calendars if TEST_START_DATE <= pd.Timestamp(d) <= TEST_END_DATE]
    if len(calendars) < 2:
        return None
    sig = {}
    for stock, df in usable.items():
        buy, sell = make_signals(df, entry_strategy, exit_mode)
        sig[stock] = {"buy":buy, "sell":sell, "data":df}

    fee_rate = bps / 10000.0
    trailing_mode = entry_strategy == "HYBRID"
    cash, positions, trades, equity_rows = float(starting_capital), {}, [], []
    stock_order = sorted(usable)  # deterministic alphabetical tie-break for simultaneous signals

    def close_position(stock, date, price, reason):
        nonlocal cash
        p = positions.pop(stock)
        qty = p["qty"]
        exit_fee = qty * price * fee_rate
        cash += qty * price - exit_fee
        gross = (price - p["entry"]) * qty
        net = gross - p["entry_fee"] - exit_fee
        trades.append({
            "Stock":stock, "Entry Date":p["entry_date"], "Exit Date":date,
            "Entry Price":round(p["entry"],2), "Exit Price":round(price,2),
            "Quantity":qty, "Allocation ₹":round(p["entry"]*qty,2),
            "Planned Risk ₹":round(p["planned_risk"],2), "Gross P&L":round(gross,2),
            "Entry Fee ₹":round(p["entry_fee"],2), "Exit Fee ₹":round(exit_fee,2),
            "Net P&L":round(net,2),
            "Return %":round(net/max(p["entry"]*qty,1)*100,2),
            "Exit Reason":reason, "Strategy":test_name
        })

    for date in calendars:
        todays = {s:sig[s]["data"].index.get_loc(date) for s in stock_order if date in sig[s]["data"].index}

        # Process exits before new entries. Signals use the prior completed daily bar.
        for stock in stock_order:
            if stock not in positions or stock not in todays:
                continue
            i = todays[stock]
            if i == 0:
                continue
            df = sig[stock]["data"]
            row, prev = df.iloc[i], df.iloc[i-1]
            op, hi, lo, atr = float(row.Open), float(row.High), float(row.Low), float(prev.ATR)
            if bool(sig[stock]["sell"].iloc[i-1]):
                close_position(stock, date, op, "NEXT-OPEN SIGNAL EXIT")
                continue
            p = positions[stock]
            if trailing_mode:
                p["highclose"] = max(p["highclose"], float(prev.Close))
                p["stop"] = max(p["stop"], p["highclose"] - 3*atr)
            px, reason = None, None
            if op <= p["stop"]:
                px, reason = op, "STOP GAP"
            elif lo <= p["stop"]:
                px, reason = p["stop"], "STOP"
            elif not trailing_mode and op >= p["target"]:
                px, reason = op, "TARGET GAP"
            elif not trailing_mode and hi >= p["target"]:
                px, reason = p["target"], "TARGET"
            if px is not None:
                close_position(stock, date, px, reason)

        # Process entries
        for stock in stock_order:
            if stock in positions or stock not in todays:
                continue
            i = todays[stock]
            if i == 0 or not bool(sig[stock]["buy"].iloc[i-1]):
                continue
            df = sig[stock]["data"]
            prev_atr, op = float(df.ATR.iloc[i-1]), float(df.Open.iloc[i])
            if not np.isfinite(prev_atr) or prev_atr <= 0 or op <= 0:
                continue
            marked_equity = cash
            for held, pos in positions.items():
                hdf = sig[held]["data"]
                if date in hdf.index:
                    # Entry sizing occurs at today's open; do not use today's future close.
                    marked_equity += pos["qty"] * float(hdf.loc[date,"Open"])
            risk_cash = max(0.0, marked_equity*risk_pct/100)
            allocation_cash = max(0.0, marked_equity*allocation_pct/100)
            stop_distance = (3 if trailing_mode else stop_atr_multiplier)*prev_atr
            qty = min(int(risk_cash/stop_distance),
                      int(allocation_cash/(op*(1+fee_rate))),
                      int(cash/(op*(1+fee_rate))))
            if qty <= 0:
                continue
            entry_fee = qty*op*fee_rate
            total_cost = qty*op+entry_fee
            if total_cost > cash:
                continue
            cash -= total_cost
            positions[stock] = {
                "qty":qty, "entry":op, "entry_fee":entry_fee, "entry_date":date,
                "stop":op-stop_distance,
                "target":op+2*stop_distance if not trailing_mode else float("inf"),
                "highclose":op, "planned_risk":qty*stop_distance
            }
            # Conservative same-day assumption: stop is checked before target.
            p = positions.get(stock)
            lo, hi = float(df.iloc[i].Low), float(df.iloc[i].High)
            if p is not None and lo <= p["stop"]:
                close_position(stock, date, min(op,p["stop"]), "ENTRY-DAY STOP")
            elif p is not None and not trailing_mode and hi >= p["target"]:
                close_position(stock, date, max(op,p["target"]), "ENTRY-DAY TARGET")

        marked = cash
        for stock,p in positions.items():
            df = sig[stock]["data"]
            if date in df.index:
                marked += p["qty"]*float(df.loc[date,"Close"])
            else:
                prior = df[df.index < date]
                if not prior.empty:
                    marked += p["qty"]*float(prior.Close.iloc[-1])
        equity_rows.append((date,marked,len(positions)))

    final_date = calendars[-1]
    for stock in list(positions):
        df = sig[stock]["data"]
        available = df[df.index <= final_date]
        if not available.empty:
            close_position(stock,final_date,float(available.Close.iloc[-1]),"NOVEMBER MONTH-END LIQUIDATION")
    if equity_rows:
        equity_rows[-1] = (final_date,cash,0)
    equity = pd.DataFrame(equity_rows,columns=["Date","Equity","Open Positions"])
    equity = equity.drop_duplicates("Date",keep="last").set_index("Date").sort_index()
    trade_df,count,win_rate,pf = trade_stats(trades)
    dd = (equity.Equity/equity.Equity.cummax()-1).min()*100
    final = float(equity.Equity.iloc[-1])
    yearly = yearly_table(equity,starting_capital)
    return {
        "Test":test_name, "Entry Strategy":entry_strategy, "Exit Mode":exit_mode,
        "Final Capital ₹":final, "Return %":(final/starting_capital-1)*100,
        "Trades":count, "Win Rate %":win_rate, "Profit Factor":pf,
        "Max Drawdown %":float(dd),
        "Positive Years":int((yearly["Return %"]>0).sum()) if not yearly.empty else 0,
        "Total Years":len(yearly), "Yearly":yearly, "Equity":equity,
        "Trades DF":trade_df
    }


def trade_diagnostics(trades, group_columns):
    cols = list(group_columns)
    summary_cols = cols+["Closed Trades","Winning Trades","Losing Trades",
        "Average Winning Trade ₹","Average Losing Trade ₹","Largest Win ₹",
        "Largest Loss ₹","Max Consecutive Losing Trades"]
    exit_cols = cols+["Exit Reason","Trades","Winning Trades","Win Rate %","Net P&L ₹","Average P&L ₹"]
    month_cols = cols+["Month","Closed Trades","Winning Trades","Monthly Win Rate %","Net P&L ₹"]
    if trades is None or trades.empty:
        return pd.DataFrame(columns=summary_cols),pd.DataFrame(columns=exit_cols),pd.DataFrame(columns=month_cols)
    t=trades.copy()
    t["Net P&L"]=pd.to_numeric(t["Net P&L"],errors="coerce").fillna(0)
    t["Exit Date"]=pd.to_datetime(t["Exit Date"],errors="coerce")
    summary_rows=[]
    groups=t.groupby(cols,dropna=False) if cols else [((),t)]
    for key,part in groups:
        if not isinstance(key,tuple): key=(key,)
        part=part.sort_values(["Exit Date","Entry Date"])
        wins=part.loc[part["Net P&L"]>0,"Net P&L"]
        losses=part.loc[part["Net P&L"]<0,"Net P&L"]
        streak=max_streak=0
        for pnl in part["Net P&L"]:
            if pnl<0:
                streak+=1
                max_streak=max(max_streak,streak)
            else: streak=0
        row=dict(zip(cols,key))
        row.update({"Closed Trades":len(part),"Winning Trades":int((part["Net P&L"]>0).sum()),
            "Losing Trades":int((part["Net P&L"]<0).sum()),
            "Average Winning Trade ₹":wins.mean() if len(wins) else 0,
            "Average Losing Trade ₹":losses.mean() if len(losses) else 0,
            "Largest Win ₹":wins.max() if len(wins) else 0,
            "Largest Loss ₹":losses.min() if len(losses) else 0,
            "Max Consecutive Losing Trades":max_streak})
        summary_rows.append(row)
    exit_rows=[]
    for key,part in t.groupby(cols+["Exit Reason"],dropna=False):
        if not isinstance(key,tuple): key=(key,)
        row=dict(zip(cols+["Exit Reason"],key))
        row.update({"Trades":len(part),"Winning Trades":int((part["Net P&L"]>0).sum()),
            "Win Rate %":(part["Net P&L"]>0).mean()*100,
            "Net P&L ₹":part["Net P&L"].sum(),"Average P&L ₹":part["Net P&L"].mean()})
        exit_rows.append(row)
    mt=t.dropna(subset=["Exit Date"]).copy()
    mt["Month"]=mt["Exit Date"].dt.to_period("M").astype(str)
    month_rows=[]
    for key,part in mt.groupby(cols+["Month"],dropna=False):
        if not isinstance(key,tuple): key=(key,)
        row=dict(zip(cols+["Month"],key))
        row.update({"Closed Trades":len(part),"Winning Trades":int((part["Net P&L"]>0).sum()),
            "Monthly Win Rate %":(part["Net P&L"]>0).mean()*100,"Net P&L ₹":part["Net P&L"].sum()})
        month_rows.append(row)
    frames=[pd.DataFrame(summary_rows,columns=summary_cols),
            pd.DataFrame(exit_rows,columns=exit_cols),pd.DataFrame(month_rows,columns=month_cols)]
    for f in frames:
        n=f.select_dtypes(include="number").columns
        f[n]=f[n].round(2)
    return tuple(frames)


def quality_score(result):
    if result is None or result["Total Years"]<=0: return 0.0
    positive=result["Positive Years"]/result["Total Years"]
    pf=result["Profit Factor"]
    pfs=1.0 if not np.isfinite(pf) else min(max(pf,0),2)/2
    dds=max(0,1-abs(result["Max Drawdown %"])/25)
    rs=min(max(result["Return %"],0),50)/50
    return round(positive*40+pfs*30+dds*20+rs*10,2)


def monthly_equity_report(result, starting_capital):
    eq=result["Equity"]
    if eq.empty: return pd.DataFrame()
    m=eq.resample("ME").last()
    prev=m["Equity"].shift(1)
    prev.iloc[0]=starting_capital
    out=pd.DataFrame({
        "Month":m.index.strftime("%Y-%m"),
        "Starting Capital ₹":prev.values,
        "Ending Capital ₹":m["Equity"].values,
        "Net P&L ₹":m["Equity"].values-prev.values,
        "Open Positions":m["Open Positions"].fillna(0).values
    })
    out["Return %"]=out["Net P&L ₹"]/out["Starting Capital ₹"].replace(0,np.nan)*100
    t=result["Trades DF"].copy()
    if not t.empty:
        t["Exit Date"]=pd.to_datetime(t["Exit Date"])
        t["Month"]=t["Exit Date"].dt.strftime("%Y-%m")
        g=t.groupby("Month").agg(**{"Closed Trades":("Net P&L","count"),
            "Winning Trades":("Net P&L",lambda x:int((x>0).sum())),
            "Trade Net P&L ₹":("Net P&L","sum")})
        g["Monthly Win Rate %"]=g["Winning Trades"]/g["Closed Trades"]*100
        out=out.join(g,on="Month")
    else:
        for c in ["Closed Trades","Winning Trades","Trade Net P&L ₹","Monthly Win Rate %"]: out[c]=0
    return out.round(2)


def result_row(test,result,cost):
    return {"Test":test,"Cost BPS/side":cost,"Final Capital ₹":round(result["Final Capital ₹"],2),
        "Return %":round(result["Return %"],2),"Trades":result["Trades"],
        "Win Rate %":round(result["Win Rate %"],2),"Profit Factor":pf_text(result["Profit Factor"]),
        "Max Drawdown %":round(result["Max Drawdown %"],2),
        "Positive Years":f'{result["Positive Years"]}/{result["Total Years"]}',
        "Quality Score":quality_score(result)}


def losing_streak_reports(trades):
    """Return global streak sequence and stock/year loss diagnostics for NEW EMA50."""
    if trades is None or trades.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    t=trades.copy()
    t["Exit Date"]=pd.to_datetime(t["Exit Date"],errors="coerce")
    t["Net P&L"]=pd.to_numeric(t["Net P&L"],errors="coerce").fillna(0)
    t=t.sort_values(["Exit Date","Entry Date","Stock"]).reset_index(drop=True)
    t["Exit Year"]=t["Exit Date"].dt.year
    streak_rows=[]
    streak_id=0
    current=[]
    for _,row in t.iterrows():
        if row["Net P&L"] < 0:
            current.append(row)
        else:
            if current:
                streak_id+=1
                streak_rows.append({"Streak ID":streak_id,"Losing Trades":len(current),
                    "Start Exit Date":current[0]["Exit Date"].date(),"End Exit Date":current[-1]["Exit Date"].date(),
                    "Total Loss ₹":round(sum(x["Net P&L"] for x in current),2),
                    "Stocks":", ".join(str(x["Stock"]) for x in current),
                    "Trade Sequence":" | ".join(f'{x["Stock"]} {x["Exit Date"].date()} ₹{x["Net P&L"]:.0f}' for x in current)})
                current=[]
    if current:
        streak_id+=1
        streak_rows.append({"Streak ID":streak_id,"Losing Trades":len(current),
            "Start Exit Date":current[0]["Exit Date"].date(),"End Exit Date":current[-1]["Exit Date"].date(),
            "Total Loss ₹":round(sum(x["Net P&L"] for x in current),2),
            "Stocks":", ".join(str(x["Stock"]) for x in current),
            "Trade Sequence":" | ".join(f'{x["Stock"]} {x["Exit Date"].date()} ₹{x["Net P&L"]:.0f}' for x in current)})
    streaks=pd.DataFrame(streak_rows)
    if not streaks.empty:
        streaks=streaks.sort_values(["Losing Trades","Total Loss ₹"],ascending=[False,True]).reset_index(drop=True)
    stock_rows=[]
    for stock,part in t.groupby("Stock"):
        part=part.sort_values(["Exit Date","Entry Date"])
        run=best=0
        for pnl in part["Net P&L"]:
            run=run+1 if pnl<0 else 0
            best=max(best,run)
        stock_rows.append({"Stock":stock,"Closed Trades":len(part),"Wins":int((part["Net P&L"]>0).sum()),
            "Losses":int((part["Net P&L"]<0).sum()),"Net P&L ₹":round(part["Net P&L"].sum(),2),
            "Average Loss ₹":round(part.loc[part["Net P&L"]<0,"Net P&L"].mean(),2) if (part["Net P&L"]<0).any() else 0,
            "Max Consecutive Losses":best})
    year_rows=[]
    for year,part in t.groupby("Exit Year",dropna=True):
        part=part.sort_values(["Exit Date","Entry Date","Stock"])
        run=best=0
        for pnl in part["Net P&L"]:
            run=run+1 if pnl<0 else 0
            best=max(best,run)
        year_rows.append({"Year":int(year),"Closed Trades":len(part),"Wins":int((part["Net P&L"]>0).sum()),
            "Losses":int((part["Net P&L"]<0).sum()),"Net P&L ₹":round(part["Net P&L"].sum(),2),
            "Max Consecutive Losses":best})
    return streaks,pd.DataFrame(stock_rows),pd.DataFrame(year_rows)


def create_zip(state):
    mem=io.BytesIO()
    with zipfile.ZipFile(mem,"w",zipfile.ZIP_DEFLATED) as z:
        for key,frame in state["reports"].items():
            if isinstance(frame,pd.DataFrame) and not frame.empty:
                z.writestr(f"11_19_{key}.csv",frame.to_csv(index=False).encode("utf-8"))
        z.writestr("README.txt",
            "KJ AI Trader 11.19 — November 2026\nHistorical virtual simulation only. No broker connection or live orders.\n"
            "11.17 exit tests are retained. NEW EMA50 stop variants change ATR stop distance to 1.5x, 2.0x and 2.5x; target remains 2R. Results depend on data and simulation assumptions.")
    mem.seek(0)
    return mem.getvalue()


# SIDEBAR
st.sidebar.header("11.19 November Test Settings")
period_label = "10 Years (indicator warm-up)"
st.sidebar.info("Test window: 01-Nov-2026 to 30-Nov-2026")
st.sidebar.caption("10-year daily history is loaded so EMA200 and other indicators have sufficient pre-test warm-up data.")
capital=st.sidebar.number_input("Starting virtual capital (₹)",10000,10000000,100000,10000)
risk=st.sidebar.slider("Selected risk budget per trade (%)",0.25,3.0,1.0,0.25)
allocation=st.sidebar.slider("Maximum allocation per stock (%)",5,50,20,5)
base_cost=st.sidebar.number_input("Transaction cost per side (BPS)",0,100,10,1)
run=st.sidebar.button("RUN NOVEMBER 2026 TEST",type="primary",use_container_width=True)
st.sidebar.caption("Historical virtual simulation only. No broker connection or live orders.")
st.info("11.19 runs only 01-Nov-2026 through 30-Nov-2026, using 10 years of daily data for indicator warm-up. It preserves all six 11.17 exit configurations and adds NEW EMA50 ATR stop tests, losing-streak analysis and stock-level OLD vs NEW EMA50 comparison. Entry conditions, ATR stop mechanics, target mechanics, risk, allocation and costs remain unchanged within each matching strategy family.")

if run:
    data_map,errors={},{}
    progress=st.progress(0)
    status=st.empty()
    for n,(stock,symbol) in enumerate(STOCKS.items(),1):
        status.write(f"Loading {stock}...")
        try:
            frame=load_data(symbol,"10y")
            if frame.empty: errors[stock]="Data unavailable or insufficient history."
            else: data_map[stock]=frame
        except Exception as exc: errors[stock]=str(exc)[:180]
        progress.progress(n/len(STOCKS))

    if not data_map:
        st.error("No stock data could be loaded. Try again later.")
    else:
        # Preserve the six 11.17 tests, then add three NEW EMA50 ATR-stop variants.
        portfolio_results={}
        portfolio_rows=[]
        yearly_rows=[]
        monthly_rows=[]
        all_portfolio_trades=[]
        diagnostics_rows=[]
        exit_rows=[]
        monthly_trade_rows=[]
        status.write("Running six baseline exit tests...")
        for test in TESTS:
            result=run_portfolio(data_map,test,capital,risk,allocation,base_cost)
            portfolio_results[test]=result
            if result is None: continue
            portfolio_rows.append(result_row(test,result,base_cost))
            for _,yr in result["Yearly"].iterrows():
                yearly_rows.append({"Test":test,"Year":int(yr.Year),"Return %":round(yr["Return %"],2)})
            mon=monthly_equity_report(result,capital)
            if not mon.empty:
                mon.insert(0,"Test",test)
                monthly_rows.extend(mon.to_dict("records"))
            if not result["Trades DF"].empty:
                all_portfolio_trades.extend(result["Trades DF"].to_dict("records"))
            diag,exits,months=trade_diagnostics(result["Trades DF"],["Test"] if "Test" in result["Trades DF"].columns else ["Strategy"])
            diagnostics_rows.extend(diag.to_dict("records"))
            exit_rows.extend(exits.to_dict("records"))
            monthly_trade_rows.extend(months.to_dict("records"))

        stop_variant_results={}
        stop_variant_rows=[]
        stop_variant_year_rows=[]
        stop_variant_trade_rows=[]
        status.write("Testing NEW EMA50 ATR stop distances: 1.5x / 2.0x / 2.5x...")
        for mult in [1.5,2.0,2.5]:
            label=f"NEW EMA50 STOP {mult:.1f} ATR"
            r=run_portfolio(data_map,"NEW EMA50",capital,risk,allocation,base_cost,stop_atr_multiplier=mult)
            stop_variant_results[label]=r
            if r is None: continue
            stop_variant_rows.append({"Test":label,"Stop ATR":mult,"Target":f"2R (based on {mult:.1f} ATR stop)",**result_row(label,r,base_cost)})
            for _,yr in r["Yearly"].iterrows():
                stop_variant_year_rows.append({"Test":label,"Stop ATR":mult,"Year":int(yr.Year),"Return %":round(yr["Return %"],2)})
            if not r["Trades DF"].empty:
                tmp=r["Trades DF"].copy(); tmp["Test"]=label; tmp["Stop ATR"]=mult
                stop_variant_trade_rows.extend(tmp.to_dict("records"))
        stop_variant_summary=pd.DataFrame(stop_variant_rows)
        stop_variant_yearly=pd.DataFrame(stop_variant_year_rows)
        stop_variant_trades=pd.DataFrame(stop_variant_trade_rows)

        portfolio_summary=pd.DataFrame(portfolio_rows)
        portfolio_yearly=pd.DataFrame(yearly_rows)
        portfolio_monthly=pd.DataFrame(monthly_rows)
        portfolio_trades=pd.DataFrame(all_portfolio_trades)
        # Diagnostics are split by test name from the Strategy column for easy comparison.
        if not portfolio_trades.empty:
            portfolio_trades["Test"]=portfolio_trades["Strategy"]
        portfolio_trade_diag,portfolio_exit,portfolio_month_trade=trade_diagnostics(portfolio_trades,["Test"])

        # Individual stock baseline tests and stock rankings retained from 11.16.
        individual_rows=[]
        individual_year_rows=[]
        individual_trade_rows=[]
        individual_cost_rows=[]
        individual_results={}
        status.write("Running individual stock baseline tests and cost checks...")
        for stock,frame in data_map.items():
            for test in ["OLD BASELINE","NEW BASELINE","HYBRID BASELINE"]:
                r=run_portfolio({stock:frame},test,capital,risk,allocation,base_cost)
                individual_results[(stock,test)]=r
                if r is None: continue
                individual_rows.append({"Stock":stock,**result_row(test,r,base_cost)})
                for _,yr in r["Yearly"].iterrows():
                    individual_year_rows.append({"Stock":stock,"Test":test,"Year":int(yr.Year),"Return %":round(yr["Return %"],2)})
                if not r["Trades DF"].empty:
                    individual_trade_rows.extend(r["Trades DF"].to_dict("records"))
                for cost in COSTS:
                    cr=run_portfolio({stock:frame},test,capital,risk,allocation,cost)
                    if cr:
                        individual_cost_rows.append({"Stock":stock,**result_row(test,cr,cost)})

        individual_summary=pd.DataFrame(individual_rows)
        individual_yearly=pd.DataFrame(individual_year_rows)
        individual_trades=pd.DataFrame(individual_trade_rows)
        individual_costs=pd.DataFrame(individual_cost_rows)
        if not individual_trades.empty:
            individual_trades["Test"]=individual_trades["Strategy"]
        individual_diag,individual_exit,individual_month_trade=trade_diagnostics(individual_trades,["Stock","Test"])

        # Direct per-stock comparison: OLD BASELINE versus NEW EMA50 (same capital/settings).
        stock_comparison_rows=[]
        for stock,frame in data_map.items():
            for test in ["OLD BASELINE","NEW EMA50"]:
                rr=run_portfolio({stock:frame},test,capital,risk,allocation,base_cost)
                if rr is not None:
                    # A stock may have zero closed trades during the selected month.
                    # In that case Trades DF is empty and has no columns; treat its averages as zero.
                    trades_for_stock = rr.get("Trades DF", pd.DataFrame())
                    pnl_for_stock = (trades_for_stock["Net P&L"]
                                     if "Net P&L" in trades_for_stock.columns
                                     else pd.Series(dtype=float))
                    winning_pnl = pnl_for_stock[pnl_for_stock > 0]
                    losing_pnl = pnl_for_stock[pnl_for_stock < 0]
                    stock_comparison_rows.append({"Stock":stock,**result_row(test,rr,base_cost),
                        "Average Win ₹":round(winning_pnl.mean(),2) if not winning_pnl.empty else 0,
                        "Average Loss ₹":round(losing_pnl.mean(),2) if not losing_pnl.empty else 0})
        stock_comparison=pd.DataFrame(stock_comparison_rows)

        # ATR-specific losing-streak reports: never mix 1.5x, 2.0x and 2.5x trades.
        atr_streak_sequence_frames=[]
        atr_streak_stock_frames=[]
        atr_streak_year_frames=[]
        for mult, label in [(1.5, "NEW EMA50 STOP 1.5 ATR"),
                            (2.0, "NEW EMA50 STOP 2.0 ATR"),
                            (2.5, "NEW EMA50 STOP 2.5 ATR")]:
            variant=stop_variant_results.get(label)
            variant_trades=(variant.get("Trades DF",pd.DataFrame()) if variant else pd.DataFrame())
            seq,by_stock,by_year=losing_streak_reports(variant_trades)
            for frame in (seq,by_stock,by_year):
                if not frame.empty:
                    frame.insert(0,"Stop ATR",mult)
                    frame.insert(0,"Test",label)
            if not seq.empty: atr_streak_sequence_frames.append(seq)
            if not by_stock.empty: atr_streak_stock_frames.append(by_stock)
            if not by_year.empty: atr_streak_year_frames.append(by_year)
        streak_sequences=(pd.concat(atr_streak_sequence_frames,ignore_index=True)
                          if atr_streak_sequence_frames else pd.DataFrame())
        streak_by_stock=(pd.concat(atr_streak_stock_frames,ignore_index=True)
                         if atr_streak_stock_frames else pd.DataFrame())
        streak_by_year=(pd.concat(atr_streak_year_frames,ignore_index=True)
                        if atr_streak_year_frames else pd.DataFrame())

        # Signal-exit impact isolates the net contribution of NEXT-OPEN SIGNAL EXIT trades.
        signal_impact=[]
        for test in TESTS:
            r=portfolio_results.get(test)
            if r is None or r["Trades DF"].empty: continue
            t=r["Trades DF"]
            sig=t[t["Exit Reason"]=="NEXT-OPEN SIGNAL EXIT"]
            signal_impact.append({
                "Test":test,"Signal Exit Trades":len(sig),
                "Signal Exit Wins":int((sig["Net P&L"]>0).sum()),
                "Signal Exit Win Rate %":round((sig["Net P&L"]>0).mean()*100,2) if len(sig) else 0,
                "Signal Exit Net P&L ₹":round(sig["Net P&L"].sum(),2),
                "Signal Exit Average P&L ₹":round(sig["Net P&L"].mean(),2) if len(sig) else 0,
                "All Trades Net P&L ₹":round(t["Net P&L"].sum(),2)
            })
        signal_impact=pd.DataFrame(signal_impact)

        # Rank the four stocks by 11.16-style baseline quality score, separately by entry family.
        ranking_rows=[]
        for stock in data_map:
            for test in ["OLD BASELINE","NEW BASELINE","HYBRID BASELINE"]:
                r=individual_results.get((stock,test))
                if r is not None:
                    ranking_rows.append({"Stock":stock,"Test":test,"Return %":round(r["Return %"],2),
                        "Win Rate %":round(r["Win Rate %"],2),"Profit Factor":pf_text(r["Profit Factor"]),
                        "Max Drawdown %":round(r["Max Drawdown %"],2),
                        "Positive Years":f'{r["Positive Years"]}/{r["Total Years"]}',
                        "Quality Score":quality_score(r)})
        stock_ranking=pd.DataFrame(ranking_rows)
        if not stock_ranking.empty:
            stock_ranking=stock_ranking.sort_values(["Test","Quality Score"],ascending=[True,False]).reset_index(drop=True)
            stock_ranking.insert(0,"Rank",stock_ranking.groupby("Test").cumcount()+1)

        settings={"Version":"11.19","Test Window":"2026-11-01 to 2026-11-30","Warm-up History":"10y","Starting capital ₹":capital,
            "Selected risk %":risk,"Maximum allocation %":allocation,
            "Transaction cost BPS/side":base_cost,"Loaded stocks":", ".join(data_map)}
        reports={
            "portfolio_exit_comparison":portfolio_summary,
            "portfolio_yearly":portfolio_yearly,
            "portfolio_monthly_equity":portfolio_monthly,
            "signal_exit_impact":signal_impact,
            "portfolio_trade_diagnostics":portfolio_trade_diag,
            "portfolio_exit_reason_analysis":portfolio_exit,
            "portfolio_monthly_trade_analysis":portfolio_month_trade,
            "portfolio_trades":portfolio_trades,
            "individual_baseline_summary":individual_summary,
            "individual_yearly":individual_yearly,
            "individual_cost_stress":individual_costs,
            "individual_stock_ranking":stock_ranking,
            "individual_trade_diagnostics":individual_diag,
            "individual_exit_reason_analysis":individual_exit,
            "individual_monthly_trade_analysis":individual_month_trade,
            "individual_trades":individual_trades,
            "new_ema50_atr_stop_comparison":stop_variant_summary,
            "new_ema50_atr_stop_yearly":stop_variant_yearly,
            "new_ema50_atr_stop_trades":stop_variant_trades,
            "old_vs_new_ema50_stock_comparison":stock_comparison,
            "atr_wise_losing_streak_sequences":streak_sequences,
            "atr_wise_losing_streak_by_stock":streak_by_stock,
            "atr_wise_losing_streak_by_year":streak_by_year
        }
        state={"settings":settings,"errors":errors,"portfolio_results":portfolio_results,
            "portfolio_summary":portfolio_summary,"portfolio_yearly":portfolio_yearly,
            "portfolio_monthly":portfolio_monthly,"signal_impact":signal_impact,
            "portfolio_trade_diag":portfolio_trade_diag,"portfolio_exit":portfolio_exit,
            "portfolio_month_trade":portfolio_month_trade,"portfolio_trades":portfolio_trades,
            "individual_summary":individual_summary,"individual_yearly":individual_yearly,
            "individual_costs":individual_costs,"individual_ranking":stock_ranking,
            "individual_diag":individual_diag,"individual_exit":individual_exit,
            "individual_month_trade":individual_month_trade,"individual_trades":individual_trades,
            "stop_variant_results":stop_variant_results,"stop_variant_summary":stop_variant_summary,
            "stop_variant_yearly":stop_variant_yearly,"stop_variant_trades":stop_variant_trades,
            "stock_comparison":stock_comparison,"streak_sequences":streak_sequences,
            "streak_by_stock":streak_by_stock,"streak_by_year":streak_by_year,
            "reports":reports}
        st.session_state["r1118"]=state
        progress.progress(1.0)
        status.success("NOVEMBER 2026 TEST COMPLETED.")

state=st.session_state.get("r1118")
if state:
    st.divider()
    st.header("1. Research Settings")
    st.json(state["settings"])

    st.header("2. Six Exit Configurations — Shared Capital Portfolio")
    show_table("Exit optimization comparison",state["portfolio_summary"])
    st.caption("OLD 2-CLOSE and OLD EMA50 reuse OLD entries. NEW EMA50 reuses NEW entries. HYBRID BASELINE retains the existing HYBRID rules.")

    st.header("3. Signal Exit Impact")
    show_table("NEXT-OPEN SIGNAL EXIT contribution",state["signal_impact"])
    st.caption("Negative Signal Exit Net P&L means these exits collectively reduced historical trade P&L; this table is diagnostic, not a standalone rule-selection metric.")

    st.header("4. Portfolio Year-by-Year Consistency")
    show_table("Annual returns by test",state["portfolio_yearly"])

    st.header("5. Monthly Portfolio Equity Replay")
    st.warning("Historical monthly replay only. Month-end equity includes open-position market value; closed-trade statistics are assigned to exit month.")
    show_table("Monthly equity report",state["portfolio_monthly"])

    st.header("6. Portfolio Equity Curves")
    for test,r in state["portfolio_results"].items():
        if r is None: continue
        st.subheader(test)
        c=st.columns(4)
        c[0].metric("Return",f'{r["Return %"]:.2f}%')
        c[1].metric("Profit Factor",pf_text(r["Profit Factor"]))
        c[2].metric("Max Drawdown",f'{r["Max Drawdown %"]:.2f}%')
        c[3].metric("Positive Years",f'{r["Positive Years"]}/{r["Total Years"]}')
        fig=go.Figure()
        fig.add_trace(go.Scatter(x=r["Equity"].index,y=r["Equity"]["Equity"],mode="lines",name=test))
        fig.add_hline(y=state["settings"]["Starting capital ₹"],line_dash="dash",annotation_text="Starting Capital")
        fig.update_layout(title=f"{test} — Equity Curve",yaxis_title="Portfolio Equity (₹)",height=320)
        st.plotly_chart(fig,use_container_width=True)

    st.header("7. NEW EMA50 ATR Stop Equity Curves")
    for test,r in state["stop_variant_results"].items():
        if r is None: continue
        st.subheader(test)
        c=st.columns(4)
        c[0].metric("Return",f'{r["Return %"]:.2f}%')
        c[1].metric("Profit Factor",pf_text(r["Profit Factor"]))
        c[2].metric("Max Drawdown",f'{r["Max Drawdown %"]:.2f}%')
        c[3].metric("Positive Years",f'{r["Positive Years"]}/{r["Total Years"]}')
        fig=go.Figure(); fig.add_trace(go.Scatter(x=r["Equity"].index,y=r["Equity"]["Equity"],mode="lines",name=test))
        fig.add_hline(y=state["settings"]["Starting capital ₹"],line_dash="dash",annotation_text="Starting Capital")
        fig.update_layout(title=f"{test} — Equity Curve",yaxis_title="Portfolio Equity (₹)",height=300)
        st.plotly_chart(fig,use_container_width=True)

    st.header("8. Individual Stock Baseline Results")
    show_table("OLD / NEW / HYBRID baseline by stock",state["individual_summary"])
    st.header("9. Individual Stock Quality Ranking")
    st.caption("Heuristic score: Positive years 40%, PF 30%, Drawdown 20%, Return 10%.")
    show_table("Stock ranking",state["individual_ranking"])
    st.header("10. Individual Stock Yearly Results")
    show_table("Annual returns",state["individual_yearly"])
    st.header("11. Individual Stock Cost Stress Test")
    show_table("10 / 20 / 30 BPS per side",state["individual_costs"])

    st.header("12. Portfolio Trade Diagnostics")
    show_table("Average win/loss and maximum losing streak",state["portfolio_trade_diag"])
    show_table("Exit reason analysis",state["portfolio_exit"])
    show_table("Monthly closed-trade analysis",state["portfolio_month_trade"])
    st.header("13. Individual Trade Diagnostics")
    show_table("Stock-level average win/loss and losing streak",state["individual_diag"])
    show_table("Stock-level exit reason analysis",state["individual_exit"])
    show_table("Stock-level monthly closed-trade analysis",state["individual_month_trade"])

    st.header("14. Complete Trade History")
    show_table("Portfolio trades across all six tests",state["portfolio_trades"])
    show_table("Individual stock baseline trades",state["individual_trades"])

    st.header("15. ATR-Wise NEW EMA50 Losing-Streak Investigation")
    st.caption("Har table mein Test aur Stop ATR diya hai. 1.5, 2.0 aur 2.5 ATR ke trades alag-alag calculate kiye gaye hain; inhe aapas mein mix nahi kiya gaya.")
    show_table("ATR-wise longest portfolio losing sequences",state["streak_sequences"])
    show_table("ATR-wise stock-level losses and maximum losing streak",state["streak_by_stock"])
    show_table("ATR-wise year-level losses and maximum losing streak",state["streak_by_year"])

    st.header("16. OLD BASELINE vs NEW EMA50 — Individual Stocks")
    show_table("Stock-by-stock comparison",state["stock_comparison"])

    st.header("17. Download Reports")
    for key,frame in state["reports"].items():
        if frame is not None:
            st.download_button(f"Download {key.replace('_',' ').title()}",
                data=frame.to_csv(index=False).encode("utf-8"),
                file_name=f"11_19_{key}.csv",mime="text/csv",use_container_width=True)
    st.download_button("📦 DOWNLOAD ALL 11.19 REPORTS — ZIP",
        data=create_zip(state),file_name="KJ_AI_Trader_11_19_November_2026_Reports.zip",
        mime="application/zip",type="primary",use_container_width=True)
    if state["errors"]:
        st.header("Data Warnings")
        for stock,msg in state["errors"].items(): st.warning(f"{stock}: {msg}")
else:
    st.info("Settings check karke RUN NOVEMBER 2026 TEST dabayein.")

st.divider()
st.caption("KJ AI Trader 11.19 — Educational historical simulation only. No broker connection or live orders. Signals use the previous completed daily bar and entries use the next available open. Simultaneous entries are processed alphabetically; cash is reserved sequentially and cannot be allocated twice. Stop-first assumption applies when daily OHLC touches both stop and target. Costs are fixed BPS per side. Slippage, taxes, liquidity, corporate actions, data errors and actual execution may differ.")
