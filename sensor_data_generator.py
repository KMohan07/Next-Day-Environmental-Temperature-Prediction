"""
Virtual Temperature Sensor - Data Generator
=============================================
Simulates a realistic outdoor temperature sensor over multiple days.
Also adds humidity and pressure as supporting sensors.

Author: Built for next-day temperature prediction project
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random


def generate_sensor_data(num_days=7, seed=42):
    """
    Generate synthetic but realistic environmental sensor data.
    
    Temperature follows a natural daily pattern:
    - Coldest around 5-6 AM
    - Peaks around 2-3 PM
    - Gradual drop through the night
    
    We add some random noise and day-to-day variation to keep it realistic.
    """
    random.seed(seed)
    np.random.seed(seed)
    
    # Generate timestamps (every 30 minutes for num_days)
    start_time = datetime(2026, 5, 28, 0, 0, 0)
    timestamps = [start_time + timedelta(minutes=30*i) for i in range(num_days * 48)]
    
    records = []
    
    # Each day has a slightly different "base temperature" (weather variation)
    daily_base = [22 + np.random.normal(0, 2.5) for _ in range(num_days + 1)]
    
    for i, ts in enumerate(timestamps):
        day_idx = i // 48
        hour = ts.hour + ts.minute / 60.0
        
        # --- Temperature ---
        # Natural sinusoidal pattern peaking at ~14:00
        base_temp = daily_base[day_idx]
        amplitude = 6 + np.random.normal(0, 0.5)  # daily swing ~6 degrees
        
        # Shifted sine: min at ~5 AM, max at ~2 PM
        phase_shift = 5.0
        temp = base_temp + amplitude * np.sin(np.pi * (hour - phase_shift) / 12.0)
        
        # Add some realistic noise
        temp += np.random.normal(0, 0.4)
        
        # --- Humidity ---
        # Humidity is inversely related to temperature (roughly)
        base_humidity = 65 - (temp - 22) * 1.5
        humidity = base_humidity + np.random.normal(0, 3)
        humidity = np.clip(humidity, 20, 98)
        
        # --- Pressure (hPa) ---
        # Pressure changes slowly over days, not much within a day
        if i == 0:
            pressure = 1013 + np.random.normal(0, 2)
        else:
            # Slight drift from previous value
            pressure = records[-1]['pressure_hpa'] + np.random.normal(0, 0.3)
            pressure = np.clip(pressure, 990, 1030)
        
        # --- Wind Speed (km/h) ---
        # More wind during the day, calmer at night
        wind_base = 8 + 4 * np.sin(np.pi * (hour - 8) / 12)
        wind_speed = max(0, wind_base + np.random.normal(0, 2))
        
        records.append({
            'timestamp': ts,
            'temperature_c': round(temp, 2),
            'humidity_pct': round(humidity, 1),
            'pressure_hpa': round(pressure, 1),
            'wind_speed_kmh': round(wind_speed, 1),
            'hour': ts.hour,
            'day_of_week': ts.weekday(),
            'day_index': day_idx
        })
    
    df = pd.DataFrame(records)
    print(f"[Sensor] Generated {len(df)} readings over {num_days} days.")
    print(f"[Sensor] Temperature range: {df['temperature_c'].min():.1f}°C to {df['temperature_c'].max():.1f}°C")
    print(f"[Sensor] Humidity range: {df['humidity_pct'].min():.1f}% to {df['humidity_pct'].max():.1f}%")
    
    return df


if __name__ == "__main__":
    df = generate_sensor_data(num_days=7)
    df.to_csv("sensor_readings.csv", index=False)
    print("\nSaved to sensor_readings.csv")
    print(df.head(10))
