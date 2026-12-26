import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go

st.set_page_config(page_title="KJ AI Trader 11.11", page_icon="📈", layout="wide")
st.title("📈 KJ AI Trader 11.11")
st.caption("Historical research only | No broker connection or live orders")

STOCKS = {"RELIANCE":"RELIANCE.NS","SBI":"SBIN.NS","BHARTI AIRTEL":"BHARTIARTL.NS","SUN PHARMA":"SUNPHARMA.NS"}
PERIODS = {"1 Year":"1y","2 Years":"2y","5 Years":"5y","10 Years":"10y"}
STRATEGIES = ["OLD","NEW","HYBRID"]
COSTS = [10,20,30]

def copy_table(title, frame):
    st.subheader(title)
    st.dataframe(frame, use_container_width=True, hide_index=True)
    st.code(frame.to_string(index=False) if not frame.empty else "No data", language=None)

def indicators(raw):
    d = raw.copy()
    for n in (20,50,200):
        d[f"EMA{n}"] = d.Close.ewm(span=n, adjust=False).mean()
    delta = d.Close.diff()
    up, down = delta.clip(lower=0), -delta.clip(upper=0)
    rs = up.ewm(alpha=1/14, adjust=False).mean() / down.ewm(alpha=1/14, adjust=False).mean().replace(0,np.nan)
    d["RSI"] = 100 - 100/(1+rs)
    tr = pd.concat([d.High-d.Low,(d.High-d.Close.shift()).abs(),(d.Low-d.Close.shift()).abs()],axis=1).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1/14,adjust=False).mean()
    d["VolumeRatio"] = d.Volume/d.Volume.rolling(20).mean().replace(0,np.nan)
    d["EMA50_Rising"] = d.EMA50 > d.EMA50.shift(5)
    return d.replace([np.inf,-np.inf],np.nan).dropna()

@st.cache_data(ttl=3600)
def load_data(symbol, period):
    d = yf.download(symbol, period=period, interval="1d", auto_adjust=True, progress=False)
    if d is None or d.empty: return pd.DataFrame()
    if isinstance(d.columns,pd.MultiIndex): d.columns=d.columns.get_level_values(0)
    cols=["Open","High","Low","Close","Volume"]
    if not all(c in d.columns for c in cols): return pd.DataFrame()
    d=d[cols].apply(pd.to_numeric,errors="coerce").dropna()
    return indicators(d) if len(d)>220 else pd.DataFrame()

def make_signals(d, strat):
    below=d.Close<d.EMA20
    two=below & below.shift(1).fillna(False)
    trend=(d.Close>d.EMA200)&(d.Close>d.EMA50)&(d.EMA20>d.EMA50)&(d.EMA50>d.EMA200)&d.EMA50_Rising&d.RSI.between(52,67)&(d.VolumeRatio>=.9)
    if strat=="OLD":
        buy=(d.Close>d.EMA200)&(d.EMA20>d.EMA50)&(d.EMA50>d.EMA200)&d.RSI.between(50,68)&(d.VolumeRatio>=.8)
        sell=below|(d.RSI<45)
    elif strat=="NEW":
        buy=trend&(d.RSI.notna())
        sell=two|(d.RSI<42)
    else:
        buy=trend&(d.RSI.notna())
        sell=(d.Close<d.EMA50)|two|(d.RSI<40)
    return buy.fillna(False),sell.fillna(False)

def run_backtest(d, strat, capital, risk_pct, alloc_pct, bps):
    if d.empty or len(d)<2: return None
    buy,sell=make_signals(d,strat)
    cash=float(capital); qty=0; entry=stop=target=entry_fee=0.; entry_date=None
    fee=bps/10000; trail=strat=="HYBRID"; highclose=0.; trades=[]
    eq=[(d.index[0],cash)]
    def close_pos(date,price,reason):
        nonlocal cash,qty,entry,stop,target,entry_fee,entry_date,highclose
        exitfee=qty*price*fee; cash+=qty*price-exitfee
        gross=(price-entry)*qty; net=gross-entry_fee-exitfee
        trades.append({"Entry Date":entry_date,"Exit Date":date,"Entry Price":round(entry,2),
          "Exit Price":round(price,2),"Quantity":qty,"Gross P&L":round(gross,2),
          "Net P&L":round(net,2),"Return %":round(net/max(entry*qty,1)*100,2),"Exit Reason":reason})
        qty=0; entry=stop=target=entry_fee=highclose=0.; entry_date=None
    for i in range(1,len(d)):
        date=d.index[i]; row=d.iloc[i]
        op,hi,lo,cl=map(float,[row.Open,row.High,row.Low,row.Close])
        atr=float(d.ATR.iloc[i-1]); exit_due=bool(sell.iloc[i-1])
        if qty and exit_due: close_pos(date,op,"NEXT-OPEN SIGNAL EXIT")
        if qty and trail:
            highclose=max(highclose,float(d.Close.iloc[i-1]))
            stop=max(stop,highclose-3*atr)
        if qty:
            px=reason=None
            if op<=stop: px,reason=op,"STOP GAP"
            elif lo<=stop: px,reason=stop,"STOP"
            elif not trail and op>=target: px,reason=op,"TARGET GAP"
            elif not trail and hi>=target: px,reason=target,"TARGET"
            if px is not None: close_pos(date,px,reason)
        if qty==0 and not exit_due and bool(buy.iloc[i-1]) and atr>0 and op>0:
            dist=(3 if trail else 2)*atr
            q=min(int((cash*risk_pct/100)/dist),int((cash*alloc_pct/100)/(op*(1+fee))))
            cost=q*op; buyfee=cost*fee
            if q>0 and cost+buyfee<=cash:
                cash-=cost+buyfee; qty=q; entry=op; entry_fee=buyfee; entry_date=date
                stop=op-dist; target=op+2*dist if not trail else 0.; highclose=op
                if lo<=stop: close_pos(date,min(op,stop),"ENTRY-DAY STOP")
                elif not trail and hi>=target: close_pos(date,max(op,target),"ENTRY-DAY TARGET")
        eq.append((date,cash+qty*cl))
    if qty: close_pos(d.index[-1],float(d.Close.iloc[-1]),"END OF DATA"); eq[-1]=(eq[-1][0],cash)
    equity=pd.DataFrame(eq,columns=["Date","Equity"]).drop_duplicates("Date",keep="last").set_index("Date")
    t=pd.DataFrame(trades); dd=(equity.Equity/equity.Equity.cummax()-1).min()*100
    wins=t[t["Net P&L"]>0] if len(t) else pd.DataFrame()
    losses=t[t["Net P&L"]<0] if len(t) else pd.DataFrame()
    gp=wins["Net P&L"].sum() if len(wins) else 0.; gl=abs(losses["Net P&L"].sum()) if len(losses) else 0.
    pf=gp/gl if gl else (float("inf") if gp else 0.)
    ye=equity.Equity.resample("YE").last(); yr=ye.pct_change()*100
    if len(yr): yr.iloc[0]=(ye.iloc[0]/capital-1)*100
    yearly=pd.DataFrame({"Year":yr.index.year,"Return %":yr.values}).dropna()
    final=float(equity.Equity.iloc[-1])
    return {"Final Capital ₹":final,"Return %":(final/capital-1)*100,"Trades":len(t),
      "Win Rate %":len(wins)/len(t)*100 if len(t) else 0.,"Profit Factor":pf,
      "Max Drawdown %":dd,"Positive Years":int((yearly["Return %"]>0).sum()),
      "Total Years":len(yearly),"Yearly":yearly,"Equity":equity,"Trades DF":t}

def pf_text(x): return "∞" if not np.isfinite(x) else f"{x:.2f}"

st.sidebar.header("Research settings")
period_label=st.sidebar.selectbox("Historical period",list(PERIODS),index=3)
capital=st.sidebar.number_input("Virtual starting capital (₹)",10000,10000000,100000,10000)
risk=st.sidebar.slider("Risk budget per trade (%)",.25,3.,1.,.25)
allocation=st.sidebar.slider("Maximum allocation per stock (%)",5,50,20,5)
base_cost=st.sidebar.number_input("Transaction cost per side (BPS)",0,100,10,1)
run=st.sidebar.button("RUN 11.11 RESEARCH",type="primary",use_container_width=True)
st.sidebar.caption("Virtual historical analysis only. No real-money trading.")

if run:
    dm={}; errors={}
    bar=st.progress(0); msg=st.empty()
    for i,(name,symbol) in enumerate(STOCKS.items(),1):
        msg.write(f"Loading {name}…")
        try:
            d=load_data(symbol,PERIODS[period_label])
            if d.empty: errors[name]="Yahoo Finance data unavailable or insufficient."
            else: dm[name]=d
        except Exception as e: errors[name]=str(e)[:160]
        bar.progress(i/len(STOCKS))
    results={}; rows=[]; yearly=[]; costs=[]; splits=[]
    for stock,d in dm.items():
        results[stock]={}
        mid=d.index.min()+(d.index.max()-d.index.min())/2
        for strat in STRATEGIES:
            r=run_backtest(d,strat,capital,risk,allocation,base_cost); results[stock][strat]=r
            if r:
                rows.append({"Stock":stock,"Strategy":strat,"Final Capital ₹":round(r["Final Capital ₹"],2),
                  "Return %":round(r["Return %"],2),"Trades":r["Trades"],"Win Rate %":round(r["Win Rate %"],2),
                  "Profit Factor":pf_text(r["Profit Factor"]),"Max Drawdown %":round(r["Max Drawdown %"],2),
                  "Positive Years":f'{r["Positive Years"]}/{r["Total Years"]}'})
                for _,y in r["Yearly"].iterrows():
                    yearly.append({"Stock":stock,"Strategy":strat,"Year":int(y.Year),"Return %":round(y["Return %"],2)})
                for c in COSTS:
                    cr=run_backtest(d,strat,capital,risk,allocation,c)
                    if cr: costs.append({"Stock":stock,"Strategy":strat,"Cost BPS/side":c,
                      "Return %":round(cr["Return %"],2),"Profit Factor":pf_text(cr["Profit Factor"]),
                      "Max Drawdown %":round(cr["Max Drawdown %"],2),"Trades":cr["Trades"]})
            for label,part in [("Earlier half",d[d.index<=mid]),("Later half",d[d.index>mid])]:
                if len(part)>220:
                    sr=run_backtest(part,strat,capital,risk,allocation,base_cost)
                    if sr: splits.append({"Stock":stock,"Period":label,"Strategy":strat,
                      "Start":part.index.min().date(),"End":part.index.max().date(),
                      "Return %":round(sr["Return %"],2),"Profit Factor":pf_text(sr["Profit Factor"]),
                      "Max Drawdown %":round(sr["Max Drawdown %"],2),
                      "Positive Years":f'{sr["Positive Years"]}/{sr["Total Years"]}'})
    st.session_state["r1111"]={"results":results,"summary":pd.DataFrame(rows),"yearly":pd.DataFrame(yearly),
      "cost":pd.DataFrame(costs),"split":pd.DataFrame(splits),"errors":errors,
      "settings":{"Period":period_label,"Capital":capital,"Risk %":risk,"Allocation %":allocation,"Cost BPS/side":base_cost}}
    msg.success("11.11 research completed.")

state=st.session_state.get("r1111")
if state:
    summary,yearly,cost,split=state["summary"],state["yearly"],state["cost"],state["split"]
    copy_table("Individual stock results — copy icon on code block",summary)
    copy_table("Year-by-year results",yearly)
    copy_table("Individual transaction-cost sensitivity",cost)
    copy_table("Earlier vs later period split",split)
    st.header("Individual stock deep dive")
    stock=st.selectbox("Stock",list(state["results"]))
    strat=st.selectbox("Strategy",STRATEGIES)
    r=state["results"][stock][strat]
    if r:
        st.columns(4)[0].metric("Return",f'{r["Return %"]:.2f}%')
        st.columns(4)[1].metric("Profit factor",pf_text(r["Profit Factor"]))
        st.columns(4)[2].metric("Max drawdown",f'{r["Max Drawdown %"]:.2f}%')
        st.columns(4)[3].metric("Positive years",f'{r["Positive Years"]}/{r["Total Years"]}')
        fig=go.Figure(go.Scatter(x=r["Equity"].index,y=r["Equity"].Equity,mode="lines"))
        fig.add_hline(y=capital,line_dash="dash",annotation_text="Starting capital")
        st.plotly_chart(fig,use_container_width=True)
        copy_table(f"{stock} {strat} trade history",r["Trades DF"])
    # One-click-copy consolidated report includes every table.
    report=("KJ AI TRADER 11.11 — HISTORICAL RESEARCH\n"+str(state["settings"])+"\n\n"
      "INDIVIDUAL RESULTS\n"+summary.to_string(index=False)+"\n\n"
      "YEARLY RESULTS\n"+yearly.to_string(index=False)+"\n\n"
      "COST SENSITIVITY\n"+cost.to_string(index=False)+"\n\n"
      "PERIOD SPLIT\n"+split.to_string(index=False))
    if state["errors"]: report+="\n\nDATA WARNINGS\n"+str(state["errors"])
    st.header("Complete research report — copy icon")
    st.code(report,language=None)
    if state["errors"]:
        st.subheader("Data warnings")
        for k,v in state["errors"].items(): st.warning(f"{k}: {v}")
else:
    st.info("Choose research settings and press RUN 11.11 RESEARCH.")

st.divider()
st.caption("Historical educational backtesting only. Daily bars cannot establish the exact order of intraday stop/target touches; stop-first is assumed. Costs, slippage, liquidity, data quality and corporate actions may differ from reality. Past results do not predict future outcomes.")
