"""
Temperature Prediction Model
==============================
Uses features extracted from historical sensor data to predict
next day's average and peak temperature.

Approach: Keep it practical.
- Feature engineering from time-series data
- Random Forest (solid general-purpose model)
- Cross-validation to check we're not fooling ourselves
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, LeaveOneOut
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

from sensor_data_generator import generate_sensor_data


def build_daily_features(df):
    """
    Aggregate the 30-minute readings into daily summary features.
    Each row = one day, with features from that day and label = next day's avg temp.
    """
    daily = df.groupby('day_index').agg(
        avg_temp=('temperature_c', 'mean'),
        max_temp=('temperature_c', 'max'),
        min_temp=('temperature_c', 'min'),
        temp_range=('temperature_c', lambda x: x.max() - x.min()),
        morning_temp=('temperature_c', lambda x: x.iloc[:8].mean()),  # midnight to 4am
        afternoon_temp=('temperature_c', lambda x: x.iloc[24:36].mean()),  # noon to 6pm
        evening_temp=('temperature_c', lambda x: x.iloc[40:].mean()),  # 8pm to midnight
        avg_humidity=('humidity_pct', 'mean'),
        avg_pressure=('pressure_hpa', 'mean'),
        pressure_change=('pressure_hpa', lambda x: x.iloc[-1] - x.iloc[0]),
        avg_wind=('wind_speed_kmh', 'mean'),
        max_wind=('wind_speed_kmh', 'max'),
    ).reset_index()
    
    # Lag features: yesterday's conditions help predict today
    daily['prev_avg_temp'] = daily['avg_temp'].shift(1)
    daily['prev_max_temp'] = daily['max_temp'].shift(1)
    daily['prev_humidity'] = daily['avg_humidity'].shift(1)
    daily['prev_pressure'] = daily['avg_pressure'].shift(1)
    daily['temp_trend'] = daily['avg_temp'].diff()  # warming or cooling trend
    
    # Target: next day's average temperature
    daily['target_temp'] = daily['avg_temp'].shift(-1)
    
    # Drop first row (no yesterday data) and last row (no tomorrow label)
    daily = daily.dropna().reset_index(drop=True)
    
    return daily


def select_features(daily_df):
    feature_cols = [
        'avg_temp', 'max_temp', 'min_temp', 'temp_range',
        'morning_temp', 'afternoon_temp', 'evening_temp',
        'avg_humidity', 'avg_pressure', 'pressure_change',
        'avg_wind', 'max_wind',
        'prev_avg_temp', 'prev_max_temp', 'prev_humidity', 'prev_pressure',
        'temp_trend'
    ]
    X = daily_df[feature_cols]
    y = daily_df['target_temp']
    return X, y, feature_cols


def train_and_evaluate(X, y):
    """
    Train a few models, pick the best one.
    With only a handful of days of data, we do leave-one-out style evaluation.
    """
    results = {}
    
    models = {
        'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=4, random_state=42),
        'Gradient Boost': GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42),
        'Linear Regression': LinearRegression()
    }
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print("\n===  Model Comparison  ===")
    print(f"{'Model':<20} {'MAE':>8} {'R2':>8}")
    print("-" * 40)
    
    best_mae = float('inf')
    best_model = None
    best_model_name = None
    
    for name, model in models.items():
        # Leave-One-Out CV — best for small datasets like ours
        loo = LeaveOneOut()
        y_true_all, y_pred_all = [], []
        for train_idx, test_idx in loo.split(X_scaled):
            X_tr, X_te = X_scaled[train_idx], X_scaled[test_idx]
            y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
            model.fit(X_tr, y_tr)
            y_pred_all.append(model.predict(X_te)[0])
            y_true_all.append(y_te.values[0])
        mae = mean_absolute_error(y_true_all, y_pred_all)
        r2  = r2_score(y_true_all, y_pred_all)
        
        results[name] = {'MAE': mae, 'R2': r2, 'model': model}
        print(f"{name:<20} {mae:>8.3f} {r2:>8.3f}")
        
        if mae < best_mae:
            best_mae = mae
            best_model = model
            best_model_name = name
    
    print(f"\n  Best model: {best_model_name} (MAE = {best_mae:.3f} C)")
    
    # Train final model on all data
    best_model.fit(X_scaled, y)
    
    # Feature importance (for RF and GB)
    feature_importance = None
    if hasattr(best_model, 'feature_importances_'):
        feature_importance = pd.Series(
            best_model.feature_importances_,
            index=X.columns
        ).sort_values(ascending=False)
    
    return best_model, scaler, best_model_name, results, feature_importance


def predict_next_day(model, scaler, latest_row, feature_cols):
    """Given today's data, predict tomorrow's temperature."""
    X_input = latest_row[feature_cols].values.reshape(1, -1)
    X_scaled = scaler.transform(X_input)
    prediction = model.predict(X_scaled)[0]
    return round(prediction, 1)


if __name__ == "__main__":
    print("Generating sensor data...")
    df = generate_sensor_data(num_days=14, seed=42)
    df.to_csv("sensor_readings.csv", index=False)
    
    print("\nBuilding daily features...")
    daily = build_daily_features(df)
    print(f"Daily records ready: {len(daily)} days of training data")
    print(daily[['day_index', 'avg_temp', 'max_temp', 'min_temp', 'target_temp']].to_string())
    
    print("\nTraining models...")
    X, y, feature_cols = select_features(daily)
    model, scaler, model_name, results, fi = train_and_evaluate(X, y)
    
    # Predict the next day (day after our data ends)
    latest = daily.iloc[-1]
    prediction = predict_next_day(model, scaler, latest, feature_cols)
    print(f"\n  PREDICTION: Tomorrow's avg temperature = {prediction} C")
    
    if fi is not None:
        print("\n  Top 5 most important features:")
        print(fi.head(5).to_string())
