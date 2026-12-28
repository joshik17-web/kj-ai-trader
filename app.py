import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go

st.set_page_config(page_title='KJ AI Trader 11.28', page_icon='📊', layout='wide')
st.title('📊 KJ AI Trader 11.28 – One-Year Strategy Research')
st.caption('Fixed 1-year daily historical simulation | Seven-stock universe | Educational paper research only')

STOCKS = {
    'RELIANCE': 'RELIANCE.NS', 'LT': 'LT.NS', 'HDFCBANK': 'HDFCBANK.NS',
    'SBIN': 'SBIN.NS', 'TCS': 'TCS.NS', 'BHARTIARTL': 'BHARTIARTL.NS',
    'SUNPHARMA': 'SUNPHARMA.NS'
}
DATA_PERIOD = '2y'  # extra history is only for indicator warm-up; simulation remains 1 year
INITIAL_CAPITAL = 100000.0
RISK_PCT = 0.01
MAX_ALLOCATION_PCT = 0.20
MAX_POSITIONS = 4
COST_PER_SIDE = 0.001  # approximate 10 bps per side; not a broker contract-note calculation

@st.cache_data(ttl=1800, show_spinner=False)
def download_data(symbol):
    try:
        d = yf.download(symbol, period=DATA_PERIOD, interval='1d', auto_adjust=True,
                        progress=False, threads=False)
        if d is None or d.empty:
            return pd.DataFrame()
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        if not all(c in d.columns for c in cols):
            return pd.DataFrame()
        d = d[cols].apply(pd.to_numeric, errors='coerce').dropna(subset=['Open','High','Low','Close'])
        return d[~d.index.duplicated(keep='last')].sort_index()
    except Exception:
        return pd.DataFrame()


def add_indicators(raw, nifty=None):
    d = raw.copy()
    c, h, l, v = d.Close, d.High, d.Low, d.Volume
    for n in (20, 50, 200):
        d[f'EMA{n}'] = c.ewm(span=n, adjust=False).mean()
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    d['RSI'] = 100 - 100/(1+rs)
    d.loc[(loss == 0) & (gain > 0), 'RSI'] = 100
    prev = c.shift(1)
    tr = pd.concat([(h-l), (h-prev).abs(), (l-prev).abs()], axis=1).max(axis=1)
    d['ATR'] = tr.ewm(alpha=1/14, adjust=False).mean()
    d['ATR_PCT'] = 100*d.ATR/c
    d['RVOL'] = v/v.rolling(20).mean().replace(0, np.nan)
    up_move, down_move = h.diff(), -l.diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0), index=d.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0), index=d.index)
    plus_di = 100*plus_dm.ewm(alpha=1/14, adjust=False).mean()/d.ATR.replace(0,np.nan)
    minus_di = 100*minus_dm.ewm(alpha=1/14, adjust=False).mean()/d.ATR.replace(0,np.nan)
    dx = 100*(plus_di-minus_di).abs()/(plus_di+minus_di).replace(0,np.nan)
    d['ADX'] = dx.ewm(alpha=1/14, adjust=False).mean()
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    d['BB_WIDTH'] = 100*(4*sd)/mid.replace(0,np.nan)
    d['BB_EXPANSION'] = d.BB_WIDTH > d.BB_WIDTH.shift(1)
    typical = (h+l+c)/3
    d['VWAP20'] = (typical*v).rolling(20).sum()/v.rolling(20).sum().replace(0,np.nan)
    d['PRIOR20_HIGH'] = h.shift(1).rolling(20).max()
    if nifty is not None and not nifty.empty:
        b = nifty.Close.reindex(d.index).ffill()
        d['RS_NIFTY'] = 100*((c/c.shift(20)-1)-(b/b.shift(20)-1))
    else:
        d['RS_NIFTY'] = np.nan
    # Weighted research score. It is a rule score, not a probability.
    conditions = {
        'Trend': (c > d.EMA200) & (d.EMA50 > d.EMA200),
        'EMA50 rising': d.EMA50 > d.EMA50.shift(5),
        'Momentum': d.RSI.between(50, 70),
        'Relative strength': d.RS_NIFTY > 0,
        'Relative volume': d.RVOL >= 1.2,
        'VWAP proxy': c > d.VWAP20,
        'ADX': d.ADX >= 18,
        'BB expansion': d.BB_EXPANSION,
        '20D breakout': c > d.PRIOR20_HIGH,
    }
    weights = {'Trend':20, 'EMA50 rising':10, 'Momentum':12, 'Relative strength':12,
               'Relative volume':10, 'VWAP proxy':10, 'ADX':10, 'BB expansion':6, '20D breakout':10}
    d['SCORE'] = sum(conditions[k].fillna(False).astype(int)*w for k,w in weights.items())
    # Entry is evaluated on today's close; execution is next session's open.
    d['ENTRY_SIGNAL'] = (d.SCORE >= 65) & (c > d.EMA50) & (d.RSI.between(50,70)) & (d.ADX >= 18)
    d['EXIT_SIGNAL'] = (c < d.EMA20)
    return d.replace([np.inf,-np.inf], np.nan)


def run_portfolio(data_map):
    all_dates = sorted(set().union(*[set(x.index) for x in data_map.values()]))
    test_start = max(all_dates) - pd.DateOffset(years=1)
    dates = [day for day in all_dates if day >= test_start]
    cash = INITIAL_CAPITAL
    positions = {}
    trades, equity_rows = [], []
    for i, day in enumerate(dates):
        # Process exits first. Stop is checked before target if both are touched (conservative assumption).
        for stock in list(positions):
            d = data_map[stock]
            if day not in d.index:
                continue
            row = d.loc[day]
            p = positions[stock]
            exit_price, reason = None, None
            if row.Low <= p['stop']:
                exit_price, reason = p['stop'], 'Stop-loss'
            elif row.High >= p['target']:
                exit_price, reason = p['target'], 'Target'
            elif bool(row.EXIT_SIGNAL):
                exit_price, reason = float(row.Close), 'Close below EMA20'
            elif (day - p['entry_date']).days >= 30:
                exit_price, reason = float(row.Close), 'Time exit (30 calendar days)'
            if exit_price is not None:
                gross = (exit_price-p['entry'])*p['qty']
                charges = (p['entry']*p['qty'] + exit_price*p['qty'])*COST_PER_SIDE
                net = gross-charges
                cash += p['entry']*p['qty'] + gross - exit_price*p['qty']*COST_PER_SIDE
                trades.append({'Stock':stock,'Entry date':p['entry_date'].date(),'Exit date':day.date(),
                               'Entry price':p['entry'],'Exit price':round(exit_price,2),'Qty':p['qty'],
                               'Gross P&L':round(gross,2),'Estimated charges':round(charges,2),
                               'Net P&L':round(net,2),'Return %':round(100*net/(p['entry']*p['qty']),2),
                               'Exit reason':reason})
                del positions[stock]
        # New entries use yesterday's completed signal and today's open.
        for stock, d in data_map.items():
            if len(positions) >= MAX_POSITIONS:
                break
            if stock in positions or day not in d.index:
                continue
            loc = d.index.get_loc(day)
            if not isinstance(loc, (int, np.integer)) or loc == 0:
                continue
            prev = d.iloc[loc-1]
            row = d.iloc[loc]
            if not bool(prev.ENTRY_SIGNAL) or pd.isna(row.Open) or pd.isna(prev.ATR):
                continue
            entry = float(row.Open)
            stop_dist = 2.0*float(prev.ATR)
            if stop_dist <= 0 or entry <= stop_dist:
                continue
            risk_budget = cash*RISK_PCT
            qty_risk = int(risk_budget/stop_dist)
            qty_alloc = int(min(cash, INITIAL_CAPITAL*MAX_ALLOCATION_PCT)/entry)
            qty = min(qty_risk, qty_alloc)
            if qty <= 0:
                continue
            required = entry*qty*(1+COST_PER_SIDE)
            if required > cash:
                qty = int(cash/(entry*(1+COST_PER_SIDE)))
                required = entry*qty*(1+COST_PER_SIDE)
            if qty <= 0:
                continue
            cash -= required
            positions[stock] = {'entry':entry,'qty':qty,'entry_date':day,
                                'stop':entry-stop_dist,'target':entry+3*stop_dist}
        # Mark open positions to market.
        market_value = 0.0
        for stock,p in positions.items():
            d=data_map[stock]
            if day in d.index:
                market_value += float(d.loc[day].Close)*p['qty']
            else:
                market_value += p['entry']*p['qty']
        equity_rows.append({'Date':day,'Equity':cash+market_value,'Cash':cash,'Open positions':len(positions)})
    # Close any remaining positions at the final available close.
    if dates:
        last_day = dates[-1]
        for stock,p in list(positions.items()):
            d=data_map[stock]
            eligible=d.loc[:last_day]
            if eligible.empty: continue
            exit_price=float(eligible.iloc[-1].Close)
            gross=(exit_price-p['entry'])*p['qty']
            charges=(p['entry']*p['qty']+exit_price*p['qty'])*COST_PER_SIDE
            net=gross-charges
            cash += p['entry']*p['qty']+gross-exit_price*p['qty']*COST_PER_SIDE
            trades.append({'Stock':stock,'Entry date':p['entry_date'].date(),'Exit date':eligible.index[-1].date(),
                           'Entry price':p['entry'],'Exit price':round(exit_price,2),'Qty':p['qty'],
                           'Gross P&L':round(gross,2),'Estimated charges':round(charges,2),
                           'Net P&L':round(net,2),'Return %':round(100*net/(p['entry']*p['qty']),2),
                           'Exit reason':'End of test period'})
        positions.clear()
        if equity_rows:
            equity_rows[-1]['Equity']=cash
            equity_rows[-1]['Cash']=cash
            equity_rows[-1]['Open positions']=0
    return pd.DataFrame(trades), pd.DataFrame(equity_rows)


st.sidebar.header('Simulation settings')
st.sidebar.info('Backtest window: latest 1 year (fixed)')
st.sidebar.write(f'Initial simulated capital: ₹{INITIAL_CAPITAL:,.0f}')
st.sidebar.write('Risk per trade: 1% | Max allocation: 20% | Max open positions: 4')
st.sidebar.write('Entry: next day Open | Stop: 2 ATR | Target: 3 ATR')
st.sidebar.write('Exit: stop / target / Close below EMA20 / 30-day time exit')
if st.sidebar.button('REFRESH DATA'):
    st.cache_data.clear()

with st.spinner('Downloading data with indicator warm-up for seven stocks and NIFTY...'):
    nifty=download_data('^NSEI')
    market, errors={},{}
    for name,symbol in STOCKS.items():
        raw=download_data(symbol)
        if raw.empty:
            errors[name]='Data unavailable'
        else:
            market[name]=add_indicators(raw,nifty)

if not market:
    st.error('Market data could not be loaded. Please retry later.')
    st.stop()
st.success(f"Loaded {len(market)} of 7 stocks. Data is limited to the latest one-year daily backtest window (prior data is used only to warm up indicators).")

trades,equity=run_portfolio(market)
final_equity=float(equity.Equity.iloc[-1]) if not equity.empty else INITIAL_CAPITAL
net_total=final_equity-INITIAL_CAPITAL
peak=equity.Equity.cummax() if not equity.empty else pd.Series(dtype=float)
dd=(equity.Equity/peak-1)*100 if not equity.empty else pd.Series(dtype=float)
max_dd=float(dd.min()) if not dd.empty else 0.0
wins=trades[trades['Net P&L']>0] if not trades.empty else pd.DataFrame()
losses=trades[trades['Net P&L']<=0] if not trades.empty else pd.DataFrame()
win_rate=100*len(wins)/len(trades) if len(trades) else 0.0
gross_profit=float(wins['Net P&L'].sum()) if len(wins) else 0.0
gross_loss=abs(float(losses['Net P&L'].sum())) if len(losses) else 0.0
profit_factor=gross_profit/gross_loss if gross_loss>0 else (float('inf') if gross_profit>0 else 0.0)
expectancy=float(trades['Net P&L'].mean()) if len(trades) else 0.0
avg_win=float(wins['Net P&L'].mean()) if len(wins) else 0.0
avg_loss=float(losses['Net P&L'].mean()) if len(losses) else 0.0

st.header('1. One-year portfolio result')
c1,c2,c3,c4=st.columns(4)
c1.metric('Initial capital',f'₹{INITIAL_CAPITAL:,.0f}')
c2.metric('Final equity',f'₹{final_equity:,.2f}',f'{net_total/INITIAL_CAPITAL*100:.2f}%')
c3.metric('Closed trades',f'{len(trades)}')
c4.metric('Win rate',f'{win_rate:.2f}%')
c5,c6,c7,c8=st.columns(4)
c5.metric('Net P&L',f'₹{net_total:,.2f}')
c6.metric('Profit factor', '∞' if np.isinf(profit_factor) else f'{profit_factor:.2f}')
c7.metric('Max drawdown',f'{max_dd:.2f}%')
c8.metric('Expectancy / trade',f'₹{expectancy:,.2f}')

st.subheader('2. Equity curve')
if not equity.empty:
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=equity.Date,y=equity.Equity,mode='lines',name='Portfolio equity'))
    fig.add_hline(y=INITIAL_CAPITAL,line_dash='dash',annotation_text='Starting capital')
    fig.update_layout(height=360,xaxis_title='Date',yaxis_title='Equity (₹)',margin=dict(l=10,r=10,t=30,b=10))
    st.plotly_chart(fig,use_container_width=True)

st.subheader('3. Win/loss quality')
a,b,c=st.columns(3)
a.metric('Average winning trade',f'₹{avg_win:,.2f}')
b.metric('Average losing trade',f'₹{avg_loss:,.2f}')
c.metric('Average win / average loss',f'{avg_win/abs(avg_loss):.2f}' if avg_loss<0 else 'N/A')
st.caption('Win rate alone does not establish profitability. Review average win/loss, profit factor, expectancy, drawdown, and the actual trade list together.')

st.header('4. Trade history')
if trades.empty:
    st.warning('No completed trades were generated by the current entry rules in the available one-year data. Do not loosen rules without testing the reason.')
else:
    st.dataframe(trades.sort_values('Entry date',ascending=False),use_container_width=True,hide_index=True)
    csv=trades.to_csv(index=False).encode('utf-8')
    st.download_button('Download trade history CSV',csv,'kj_ai_trader_11_28_trades.csv','text/csv')

st.header('5. Stock-wise research snapshot')
rows=[]
for name,d in market.items():
    r=d.iloc[-1]
    rows.append({'Stock':name,'Latest date':d.index[-1].date(),'Close':round(float(r.Close),2),
                 'Research score /100':int(r.SCORE) if pd.notna(r.SCORE) else 0,
                 'RSI':round(float(r.RSI),2) if pd.notna(r.RSI) else np.nan,
                 'RVOL':round(float(r.RVOL),2) if pd.notna(r.RVOL) else np.nan,
                 'ADX':round(float(r.ADX),2) if pd.notna(r.ADX) else np.nan,
                 'ATR %':round(float(r.ATR_PCT),2) if pd.notna(r.ATR_PCT) else np.nan})
st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)

st.header('6. Backtest assumptions and limitations')
st.markdown('''
- The measured backtest is the latest one year. An earlier data buffer is used only to warm up EMA200 and other indicators; trades and performance are counted only inside the one-year window.
- Daily candles only; no intraday execution or opening-range simulation.
- Entry signal is known after a completed daily candle and is executed at the next available session Open.
- Stop distance is 2 × prior-day ATR; target is 3 × that distance. If both are touched in one candle, stop-loss is assumed first (conservative ordering).
- Exit also occurs on a completed Close below EMA20 or after 30 calendar days.
- Maximum four simultaneous positions; risk budget is 1% of available cash per entry; allocation is capped at 20% of initial capital per position.
- Estimated transaction cost is 10 basis points on each side. This is a simplified estimate, not exact Indian broker charges, taxes, slippage, or exchange fees.
- Yahoo Finance data can be incomplete or revised. One-year history may not include enough market regimes to establish robustness.
- This is an educational historical simulation, not a live signal, forecast, or recommendation to trade.
''')
if errors:
    st.warning('Stocks with missing data: '+', '.join(errors.keys()))
