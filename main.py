import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib

# Set seaborn style for better visualizations
sns.set_theme(style="whitegrid")

# 1. Generate Simulated Sales Data
def generate_sales_data(start_date='2021-01-01', end_date='2023-12-31'):
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    df = pd.DataFrame({'Date': dates})
    
    # Base trend (increasing over time)
    days = np.arange(len(df))
    trend = 100 + days * 0.1
    
    # Seasonality (weekly: weekend higher, monthly: end of month higher, yearly: winter holiday peak)
    weekly_seasonality = np.where(df['Date'].dt.dayofweek >= 5, 50, 0)
    monthly_seasonality = np.where(df['Date'].dt.day >= 25, 20, 0)
    yearly_seasonality = np.sin(2 * np.pi * df['Date'].dt.dayofyear / 365.25) * 40
    
    # Noise
    noise = np.random.normal(0, 15, len(df))
    
    # Target Variable: Sales
    df['Sales'] = np.maximum(0, trend + weekly_seasonality + monthly_seasonality + yearly_seasonality + noise)
    
    # Introduce some missing values (NaNs) to demonstrate data cleaning
    np.random.seed(42)
    missing_indices = np.random.choice(df.index, size=int(len(df)*0.03), replace=False)
    df.loc[missing_indices, 'Sales'] = np.nan
    
    return df

# 2. Data Cleaning
def clean_data(df):
    print("Missing values before cleaning:", df['Sales'].isna().sum())
    # Forward fill then backward fill for any remaining
    df['Sales'] = df['Sales'].ffill().bfill()
    print("Missing values after cleaning:", df['Sales'].isna().sum())
    return df

# 3. Feature Engineering
def create_features(df):
    df = df.copy()
    # Time-based features
    df['DayOfWeek'] = df['Date'].dt.dayofweek
    df['Month'] = df['Date'].dt.month
    df['Year'] = df['Date'].dt.year
    df['DayOfYear'] = df['Date'].dt.dayofyear
    df['IsWeekend'] = df['DayOfWeek'].apply(lambda x: 1 if x >= 5 else 0)
    
    # Lag features (past sales to predict future)
    df['Sales_Lag_1'] = df['Sales'].shift(1)
    df['Sales_Lag_7'] = df['Sales'].shift(7)
    df['Sales_Lag_30'] = df['Sales'].shift(30)
    
    # Rolling features
    df['Rolling_Mean_7'] = df['Sales'].shift(1).rolling(window=7).mean()
    df['Rolling_Mean_30'] = df['Sales'].shift(1).rolling(window=30).mean()
    
    # Drop rows with NaN due to shifting
    df.dropna(inplace=True)
    return df

# 4. Modeling & Evaluation
def mean_absolute_percentage_error(y_true, y_pred): 
     return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

def train_and_evaluate(df):
    # Chronological Train-Test Split
    # Let's say last 90 days for testing
    test_size = 90
    train = df.iloc[:-test_size]
    test = df.iloc[-test_size:]
    
    features = ['DayOfWeek', 'Month', 'Year', 'DayOfYear', 'IsWeekend', 
                'Sales_Lag_1', 'Sales_Lag_7', 'Sales_Lag_30', 'Rolling_Mean_7', 'Rolling_Mean_30']
    target = 'Sales'
    
    X_train, y_train = train[features], train[target]
    X_test, y_test = test[features], test[target]
    
    # Train Random Forest Regressor
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Predict
    preds = model.predict(X_test)
    test = test.copy()
    test['Predicted_Sales'] = preds
    
    # Metrics
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mape = mean_absolute_percentage_error(y_test, preds)
    
    print(f"Model Evaluation:\nMAE: {mae:.2f}\nRMSE: {rmse:.2f}\nMAPE: {mape:.2f}%")
    
    return model, train, test, features, mae, rmse, mape

# 5. Visualization Generation
def plot_results(train, test, model, features):
    # Plot 1: Actual vs Predicted Sales
    plt.figure(figsize=(14, 6))
    plt.plot(train['Date'].iloc[-180:], train['Sales'].iloc[-180:], label='Historical Sales (Train)')
    plt.plot(test['Date'], test['Sales'], label='Actual Sales (Test)', color='blue', alpha=0.6)
    plt.plot(test['Date'], test['Predicted_Sales'], label='Predicted Sales', color='red', linestyle='--')
    plt.title('Business Forecast: Actual vs Predicted Sales')
    plt.xlabel('Date')
    plt.ylabel('Sales Volume')
    plt.legend()
    plt.savefig('forecast_results.png', bbox_inches='tight')
    plt.close()

    # Plot 2: Feature Importance
    importances = model.feature_importances_
    plt.figure(figsize=(10, 6))
    sns.barplot(x=importances, y=features)
    plt.title('What Drives Sales? (Feature Importance)')
    plt.xlabel('Importance')
    plt.ylabel('Feature')
    plt.savefig('feature_importance.png', bbox_inches='tight')
    plt.close()

def main():
    print("Step 1: Generating Data...")
    raw_df = generate_sales_data()
    raw_df.to_csv('raw_sales_data.csv', index=False)
    
    print("Step 2: Cleaning Data...")
    clean_df = clean_data(raw_df)
    
    print("Step 3: Feature Engineering...")
    featured_df = create_features(clean_df)
    
    print("Step 4: Training Model...")
    model, train, test, features, mae, rmse, mape = train_and_evaluate(featured_df)
    
    print("Step 5: Visualizing Results...")
    plot_results(train, test, model, features)
    
    # Save Model
    joblib.dump(model, 'sales_forecasting_model.pkl')
    print("Model saved to 'sales_forecasting_model.pkl'")
    
    print("Pipeline Execution Complete!")

if __name__ == "__main__":
    main()
