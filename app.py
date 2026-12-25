
import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(
    page_title="KJ AI Trader",
    page_icon="📈",
    layout="wide"
)

if "capital" not in st.session_state:
    st.session_state.capital = 25000.0

if "history" not in st.session_state:
    st.session_state.history = []

st.title("📈 KJ AI Trader")
st.caption("Indian Market | Educational Paper Trading")

st.warning(
    "Educational simulator only. Sample data is fictional. "
    "Signals are not real trading recommendations."
)

col1, col2 = st.columns(2)

with col1:
    st.metric("Virtual Capital", f"₹{st.session_state.capital:,.2f}")

with col2:
    st.metric("Practice Trades", len(st.session_state.history))

st.divider()
st.subheader("📊 Sample Stock Scanner")

stocks = {
    "RELIANCE": 1450,
    "TCS": 3200,
    "INFY": 1500,
    "HDFCBANK": 1700,
    "ICICIBANK": 1250,
    "SBIN": 850
}

data = []

for symbol, price in stocks.items():
    np.random.seed(sum(ord(c) for c in symbol))
    prices = price + np.cumsum(np.random.normal(0, 5, 60))

    series = pd.Series(prices)
    ema20 = series.ewm(span=20).mean().iloc[-1]
    ema50 = series.ewm(span=50).mean().iloc[-1]

    delta = series.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = (100 - (100 / (1 + rs))).iloc[-1]

    signal = "LEARN: UP TREND" if ema20 > ema50 else "LEARN: DOWN TREND"

    data.append({
        "Stock": symbol,
        "Sample Price": round(prices[-1], 2),
        "EMA 20": round(ema20, 2),
        "EMA 50": round(ema50, 2),
        "RSI": round(rsi, 2) if pd.notna(rsi) else 50,
        "Learning Signal": signal
    })

df = pd.DataFrame(data)
st.dataframe(df, use_container_width=True)

st.divider()
st.subheader("🧪 Virtual Trade Practice")

selected = st.selectbox("Select stock", list(stocks.keys()))
quantity = st.number_input("Virtual quantity", min_value=1, value=1)

price = float(df.loc[df["Stock"] == selected, "Sample Price"].iloc[0])

st.write(f"Sample price: ₹{price:,.2f}")
st.write(f"Practice order value: ₹{price * quantity:,.2f}")

if st.button("Record Virtual Practice Trade"):
    cost = price * quantity

    if cost <= st.session_state.capital:
        st.session_state.capital -= cost
        st.session_state.history.append({
            "Stock": selected,
            "Quantity": quantity,
            "Sample Price": price,
            "Virtual Cost": cost
        })
        st.success("Virtual practice trade recorded!")
    else:
        st.error("Insufficient virtual capital.")

if st.session_state.history:
    st.subheader("📚 Practice History")
    st.dataframe(
        pd.DataFrame(st.session_state.history),
        use_container_width=True
    )

st.caption("KJ AI Trader | Learning version 1.0")
