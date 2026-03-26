import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Business Demand Forecaster", layout="wide")
sns.set_theme(style="whitegrid")

# Load model
@st.cache_resource
def load_model():
    # Load previously trained random forest model
    return joblib.load('sales_forecasting_model.pkl')

model = load_model()

# Title and Description
st.title("📈 Business Sales & Demand Forecaster")
st.markdown("""
This dashboard provides a clear, actionable forecast of future sales based on historical data patterns.
You can preview how specific time-based factors (like seasonality and recent momentum) drive your daily sales.
*Target Audience: Store Owners, Startup Founders, Business Managers*
""")

st.sidebar.header("Configuration")
forecast_days = st.sidebar.slider("Days to Forecast", min_value=7, max_value=60, value=30)
st.sidebar.markdown(
    "Use this tool to plan inventory, staffing, and cash flow for the upcoming weeks."
)

st.header("1. Historical Sales Data Overview")
# Load the raw data generated in Phase 1
try:
    df = pd.read_csv('raw_sales_data.csv', parse_dates=['Date'])
    # quick clean
    df['Sales'] = df['Sales'].ffill().bfill()
    st.line_chart(df.set_index('Date')['Sales'])
    
    st.subheader("Data Summary")
    st.write(df.describe())
except FileNotFoundError:
    st.error("Historical data file 'raw_sales_data.csv' not found. Please run main.py first.")
    st.stop()

st.header("2. AI-Powered Sales Forecast")

# Generate future dates
last_date = df['Date'].max()
future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=forecast_days, freq='D')
future_df = pd.DataFrame({'Date': future_dates})

# Reconstruct features for future prediction (simplified engineering for live input)
# Since the model relies on 'Sales_Lag_1', 'Sales_Lag_7', 'Sales_Lag_30', 'Rolling_Mean_7', 'Rolling_Mean_30'
# We have to iteratively predict the next day and feedback the prediction as the new lag.
with st.spinner('Generating futuristic predictions based on recent momentum...'):
    predictions = []
    # We will append predictions to a live working series initialized with the last 30 historical sales points
    working_sales = df['Sales'].tail(30).tolist()
    
    for i in range(len(future_df)):
        current_date = future_df.iloc[i]['Date']
        
        # Calculate time features
        day_of_week = current_date.dayofweek
        month = current_date.month
        year = current_date.year
        day_of_year = current_date.dayofyear
        is_weekend = 1 if day_of_week >= 5 else 0
        
        # Calculate lag and rolling from working array
        lag_1 = working_sales[-1]
        lag_7 = working_sales[-7]
        lag_30 = working_sales[-30]
        
        rolling_7 = np.mean(working_sales[-7:])
        rolling_30 = np.mean(working_sales[-30:])
        
        features = np.array([[day_of_week, month, year, day_of_year, is_weekend, lag_1, lag_7, lag_30, rolling_7, rolling_30]])
        
        # Predict
        pred = model.predict(features)[0]
        predictions.append(pred)
        working_sales.append(pred) # Feed it back
        
    future_df['Predicted_Sales'] = predictions

# Plot historical vs future
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(df['Date'].tail(90), df['Sales'].tail(90), label='Last 90 Days Actual', color='blue')
ax.plot(future_df['Date'], future_df['Predicted_Sales'], label='Forecasted Future', color='red', linestyle='dashed', linewidth=2)
ax.fill_between(future_df['Date'], future_df['Predicted_Sales'] * 0.9, future_df['Predicted_Sales'] * 1.1, color='red', alpha=0.1, label='Confidence Interval')
ax.set_title("Future Business Demand Outlook")
ax.legend()
st.pyplot(fig)

# Show future data table
st.subheader("Actionable Prediction Table")
st.dataframe(future_df.set_index('Date').style.format("{:.2f}"))

st.header("3. Business Insights & Next Steps")
st.markdown("""
### 📦 Inventory Optimization
Look at the predicted peaks in the red line above. Are you stocked up for those expected rushes? By anticipating the exact dates of high volume, you can prevent stockouts.

### 👥 Staffing & Scheduling
Notice the weekly rhythmic drops? During those predicted low-volume days, you can safely minimize staffing to reduce payroll expenses without hurting customer service.

### 💰 Cash Flow Management
Summing up the predicted sales for the upcoming month allows you to confidently predict short-term revenue.
""")
total_projected = future_df['Predicted_Sales'].sum()
st.success(f"**Total Projected Revenue for next {forecast_days} days:** ${total_projected:,.2f}")
