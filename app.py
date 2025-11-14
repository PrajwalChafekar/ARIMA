import streamlit as st
import pandas as pd
import yfinance as yf
import datetime as dt
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

st.set_page_config(page_title="Stock Forecast Dashboard", layout="wide")

# -------------------------
# Stationarity Test
# -------------------------
def check_stationarity(series):
    result = adfuller(series.dropna())
    return result[1] < 0.05

# -------------------------
# Main Streamlit UI
# -------------------------
st.title("📈 Stock Price Forecast Dashboard (ARIMA Model)")

stocks = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "SBIN.NS",
    "BHARTIARTL.NS", "LT.NS", "ICICIBANK.NS", "LICI.NS", "IOC.NS"
]

selected_stock = st.selectbox("Select a Stock", stocks)

start_date = st.date_input("Start Date", dt.date(2024,1,1))
end_date = st.date_input("End Date", dt.date(2025,11,13))
forecast_days = st.slider("Forecast Days", 5, 60, 10)

if st.button("Generate Forecast"):
    with st.spinner("Fetching data and training model..."):
        # Download data
        data = yf.download(selected_stock, start=start_date, end=end_date)

        if data.empty:
            st.error("No data found for the selected stock.")
        else:
            data.columns = data.columns.get_level_values(0)
            data = data.reset_index()
            data = data.set_index("Date")
            df = data[['Close']].copy()
            df['Return'] = df['Close'].pct_change()
            df = df.dropna()

            # Stationarity Check
            st.subheader("Stationarity Test (ADF)")
            if check_stationarity(df['Close']):
                st.success("The Close Price series IS stationary.")
            else:
                st.warning("The Close Price series is NOT stationary. Differencing applied.")

            # Differencing
            df['Close_Diff'] = df['Close'].diff()
            df = df.dropna()

            # Train ARIMA Model
            model = ARIMA(df['Close'], order=(5, 1, 0))
            model_fit = model.fit()

            # Forecast
            forecast = model_fit.forecast(steps=forecast_days)
            dates = pd.date_range(start=df.index[-1], periods=forecast_days + 1, freq="B")[1:]

            # Plot
            st.subheader("📊 Actual vs Forecasted Prices")
            fig, ax = plt.subplots(figsize=(12, 5))
            ax.plot(df['Close'], label="Actual Prices")
            ax.plot(dates, forecast, label=f"Forecast ({forecast_days} days)", linestyle="dashed")
            ax.set_title(f"{selected_stock} Price Forecast")
            ax.legend()
            st.pyplot(fig)

            # Show Data
            st.subheader("🔍 Forecasted Values")
            forecast_df = pd.DataFrame({"Date": dates, "Forecasted Price": forecast})
            forecast_df = forecast_df.set_index("Date")
            st.dataframe(forecast_df)
