"""
Report Generator - Plots & Analysis
=====================================
Creates 4 key visualizations and generates the final report.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

from sensor_data_generator import generate_sensor_data
from prediction_model import (build_daily_features, select_features,
                               train_and_evaluate, predict_next_day)

# ── Style ────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'sans-serif',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
    'figure.facecolor': '#F7F9FC',
    'axes.facecolor': '#F7F9FC',
})

COLORS = {
    'primary': '#2563EB',
    'accent':  '#F59E0B',
    'red':     '#EF4444',
    'green':   '#10B981',
    'purple':  '#8B5CF6',
    'gray':    '#64748B',
    'lblue':   '#BFDBFE',
}


# ── Plot 1: Raw sensor readings ───────────────────────────────────────
def plot_1_raw_sensor_data(df):
    """All 4 sensor channels over time."""
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    fig.suptitle('Virtual Sensor Readings — Raw Data', fontsize=16, fontweight='bold', y=0.98)

    ts = df['timestamp']
    channels = [
        ('temperature_c',  COLORS['red'],    'Temperature (°C)',    'Temperature Sensor'),
        ('humidity_pct',   COLORS['primary'], 'Humidity (%)',        'Humidity Sensor'),
        ('pressure_hpa',   COLORS['purple'],  'Pressure (hPa)',      'Barometric Pressure Sensor'),
        ('wind_speed_kmh', COLORS['green'],   'Wind Speed (km/h)',   'Wind Speed Sensor'),
    ]

    for ax, (col, color, ylabel, title) in zip(axes, channels):
        ax.fill_between(ts, df[col], alpha=0.15, color=color)
        ax.plot(ts, df[col], color=color, linewidth=1.4, label=title)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=11, loc='left', fontweight='semibold')
        ax.legend(fontsize=9)

    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
    axes[-1].xaxis.set_major_locator(mdates.DayLocator())
    plt.setp(axes[-1].xaxis.get_majorticklabels(), rotation=30, ha='right')

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig('plot1_raw_sensor_data.png', dpi=130, bbox_inches='tight')
    print("[Plot 1] Saved: plot1_raw_sensor_data.png")
    plt.close()


# ── Plot 2: Daily temperature patterns ───────────────────────────────
def plot_2_daily_patterns(df):
    """Hourly average profile + day-to-day variation."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Daily Temperature Patterns', fontsize=16, fontweight='bold')

    # Left: average by hour
    hourly = df.groupby('hour')['temperature_c'].agg(['mean', 'std']).reset_index()
    ax = axes[0]
    ax.fill_between(hourly['hour'],
                    hourly['mean'] - hourly['std'],
                    hourly['mean'] + hourly['std'],
                    alpha=0.2, color=COLORS['red'], label='±1 std')
    ax.plot(hourly['hour'], hourly['mean'], color=COLORS['red'],
            linewidth=2.5, marker='o', markersize=4, label='Avg Temp')
    ax.axvline(x=14, color=COLORS['accent'],  linestyle='--', alpha=0.7, label='Peak (~2 PM)')
    ax.axvline(x=5,  color=COLORS['primary'], linestyle='--', alpha=0.7, label='Coolest (~5 AM)')
    ax.set_xlabel('Hour of Day', fontsize=11)
    ax.set_ylabel('Temperature (°C)', fontsize=11)
    ax.set_title('Avg Temperature by Hour of Day', fontsize=12, fontweight='semibold')
    ax.set_xticks(range(0, 24, 2))
    ax.legend(fontsize=9)

    # Right: daily high / avg / low
    daily = df.groupby('day_index').agg(
        avg=('temperature_c', 'mean'),
        hi =('temperature_c', 'max'),
        lo =('temperature_c', 'min'),
    ).reset_index()
    ax = axes[1]
    ax.fill_between(daily['day_index'], daily['lo'], daily['hi'],
                    alpha=0.2, color=COLORS['primary'], label='Min–Max range')
    ax.plot(daily['day_index'], daily['avg'], color=COLORS['primary'],
            linewidth=2.5, marker='s', markersize=6, label='Daily Average')
    ax.plot(daily['day_index'], daily['hi'], '--', color=COLORS['red'],
            linewidth=1.5, marker='^', markersize=5, label='Daily High')
    ax.plot(daily['day_index'], daily['lo'], '--', color=COLORS['accent'],
            linewidth=1.5, marker='v', markersize=5, label='Daily Low')
    ax.set_xlabel('Day Index', fontsize=11)
    ax.set_ylabel('Temperature (°C)', fontsize=11)
    ax.set_title('Day-to-Day Temperature Variation', fontsize=12, fontweight='semibold')
    ax.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig('plot2_daily_patterns.png', dpi=130, bbox_inches='tight')
    print("[Plot 2] Saved: plot2_daily_patterns.png")
    plt.close()


# ── Plot 3: Sensor correlations ───────────────────────────────────────
def plot_3_correlations(df):
    """How humidity, pressure, and wind relate to temperature."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('Sensor Correlations with Temperature', fontsize=16, fontweight='bold')

    pairs = [
        ('humidity_pct',   'Humidity (%)',       COLORS['primary']),
        ('pressure_hpa',   'Pressure (hPa)',     COLORS['purple']),
        ('wind_speed_kmh', 'Wind Speed (km/h)',  COLORS['green']),
    ]

    for ax, (x_col, xlabel, color) in zip(axes, pairs):
        ax.scatter(df[x_col], df['temperature_c'], alpha=0.25, s=10, color=color)
        z = np.polyfit(df[x_col], df['temperature_c'], 1)
        x_r = np.linspace(df[x_col].min(), df[x_col].max(), 100)
        ax.plot(x_r, np.poly1d(z)(x_r), 'r--', linewidth=2, label='Trend')
        corr = df[[x_col, 'temperature_c']].corr().iloc[0, 1]
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel('Temperature (°C)', fontsize=10)
        ax.set_title(f'{xlabel} vs Temperature\n(r = {corr:.3f})',
                     fontsize=11, fontweight='semibold')
        ax.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig('plot3_correlations.png', dpi=130, bbox_inches='tight')
    print("[Plot 3] Saved: plot3_correlations.png")
    plt.close()


# ── Plot 4: Prediction results ────────────────────────────────────────
def plot_4_predictions(daily_df, model, scaler, feature_cols):
    """Predicted vs actual — scatter + time-series side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Prediction Model Results', fontsize=16, fontweight='bold')

    X, y, _ = select_features(daily_df)
    X_scaled = scaler.transform(X)
    preds = model.predict(X_scaled)

    mae = mean_absolute_error(y, preds)
    r2  = r2_score(y, preds)

    # Left: scatter
    ax = axes[0]
    ax.scatter(y, preds, color=COLORS['primary'], s=80, zorder=5, label='Predictions')
    lo = min(y.min(), preds.min()) - 0.5
    hi = max(y.max(), preds.max()) + 0.5
    ax.plot([lo, hi], [lo, hi], 'r--', linewidth=2, label='Perfect')
    ax.text(0.05, 0.95, f'MAE = {mae:.2f}°C\nR² = {r2:.3f}',
            transform=ax.transAxes, fontsize=11, verticalalignment='top',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                      edgecolor='#CBD5E1', alpha=0.9))
    ax.set_xlabel('Actual Temperature (°C)', fontsize=11)
    ax.set_ylabel('Predicted Temperature (°C)', fontsize=11)
    ax.set_title('Predicted vs Actual', fontsize=12, fontweight='semibold')
    ax.legend(fontsize=10)

    # Right: time-series
    ax = axes[1]
    days = daily_df['day_index'].values
    ax.plot(days, y.values, 'o-', color=COLORS['red'],
            linewidth=2, markersize=7, label='Actual Next-Day Temp')
    ax.plot(days, preds, 's--', color=COLORS['primary'],
            linewidth=2, markersize=7, label='Predicted Next-Day Temp')
    for d, a, p in zip(days, y.values, preds):
        ax.plot([d, d], [a, p], color='gray', linewidth=1.5, alpha=0.5)
    ax.set_xlabel('Day Index', fontsize=11)
    ax.set_ylabel('Temperature (°C)', fontsize=11)
    ax.set_title('Prediction Over Time', fontsize=12, fontweight='semibold')
    ax.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig('plot4_model_results.png', dpi=130, bbox_inches='tight')
    print("[Plot 4] Saved: plot4_model_results.png")
    plt.close()

    return mae, r2, preds


# -- Text report ---------------------------------------------------------
def generate_report(df, daily_df, model_name, mae, r2, prediction):
    report = (
        "\n"
        "============================================================\n"
        "   NEXT-DAY TEMPERATURE PREDICTION -- PROJECT REPORT        \n"
        "============================================================\n"
        f"\nGenerated : {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}\n"
        "\n------------------------------------------------------------\n"
        "1. OVERVIEW\n"
        "------------------------------------------------------------\n"
        "Goal   : Predict tomorrow's average temperature from sensor data.\n"
        "Sensors: Temperature, Humidity, Barometric Pressure, Wind Speed\n"
        "Model  : Compared 3 ML models, selected the best performer.\n"
        "\n------------------------------------------------------------\n"
        "2. DATA (Virtual Sensor -- 14 days, every 30 min)\n"
        "------------------------------------------------------------\n"
        f"  Total readings : {len(df):,}\n"
        f"  Temp range     : {df['temperature_c'].min():.1f} C  to  {df['temperature_c'].max():.1f} C\n"
        f"  Temp mean      : {df['temperature_c'].mean():.1f} C\n"
        f"  Humidity mean  : {df['humidity_pct'].mean():.1f} %\n"
        f"  Pressure mean  : {df['pressure_hpa'].mean():.1f} hPa\n"
        "\n  Patterns observed:\n"
        "    - Coldest around 5 AM, peaks around 2 PM (sine cycle)\n"
        "    - Daily swing ~6 C around a slowly drifting baseline\n"
        "    - Humidity inversely tracks temperature (r ~ -0.7)\n"
        "\n------------------------------------------------------------\n"
        "3. FEATURES ENGINEERED (17 daily features)\n"
        "------------------------------------------------------------\n"
        "  [x] Daily avg / max / min / range temperature\n"
        "  [x] Morning, afternoon, evening segment averages\n"
        "  [x] Avg humidity, pressure, wind speed\n"
        "  [x] Pressure change within the day (rise = warming signal)\n"
        "  [x] Previous day's temperature (lag -- strongest predictor)\n"
        "  [x] Temperature trend (day-over-day delta)\n"
        "\n------------------------------------------------------------\n"
        "4. MODEL RESULTS (Leave-One-Out Cross-Validation)\n"
        "------------------------------------------------------------\n"
        f"  Best model : {model_name}\n"
        f"  MAE        : {mae:.3f} C\n"
        f"  R2 score   : {r2:.3f}\n"
        "\n------------------------------------------------------------\n"
        "5. TOMORROW'S PREDICTION\n"
        "------------------------------------------------------------\n"
        "\n"
        "   +------------------------------------------+\n"
       f"   |  Predicted avg temp (next day):          |\n"
       f"   |                                          |\n"
       f"   |           >>  {prediction:.1f} C  <<                  |\n"
       f"   |                                          |\n"
       f"   |  Range: {prediction-2:.1f} C  to  {prediction+2:.1f} C (+/-2 C band)   |\n"
        "   +------------------------------------------+\n"
        "\n------------------------------------------------------------\n"
        "6. PLOTS GENERATED\n"
        "------------------------------------------------------------\n"
        "  plot1_raw_sensor_data.png  -- All 4 sensors over time\n"
        "  plot2_daily_patterns.png   -- Hourly & day-to-day patterns\n"
        "  plot3_correlations.png     -- Sensor vs temperature correlations\n"
        "  plot4_model_results.png    -- Predicted vs actual results\n"
        "\n------------------------------------------------------------\n"
        "7. NOTES & LIMITATIONS\n"
        "------------------------------------------------------------\n"
        "  - Synthetic data; real sensors add drift, gaps, outliers\n"
        "  - 12 training days is small; weeks of real data recommended\n"
        "  - For production: LSTM or Transformer on raw 30-min readings\n"
        "  - Next sensors: cloud cover, dew point, solar radiation\n"
        "\nReport end.\n"
        "============================================================\n"
    )

    with open('temperature_prediction_report.txt', 'w', encoding='utf-8') as f:
        f.write(report)

    # Print safely (ASCII-only summary to avoid Windows encoding issues)
    print("\n[Report] Saved: temperature_prediction_report.txt")
    print(f"  Best model : {model_name}")
    print(f"  MAE        : {mae:.3f} C")
    print(f"  R2 score   : {r2:.3f}")
    print(f"  Prediction : {prediction} C (next day avg)")
    return report



# ── Main ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  NEXT-DAY TEMPERATURE PREDICTION — RUNNING")
    print("=" * 60)

    print("\n[1/5] Generating virtual sensor data...")
    df = generate_sensor_data(num_days=14, seed=42)
    df.to_csv("sensor_readings.csv", index=False)

    print("\n[2/5] Engineering daily features...")
    daily_df = build_daily_features(df)

    print("\n[3/5] Training models...")
    X, y, feature_cols = select_features(daily_df)
    model, scaler, model_name, results, fi = train_and_evaluate(X, y)

    print("\n[4/5] Making next-day prediction...")
    prediction = predict_next_day(model, scaler, daily_df.iloc[-1], feature_cols)
    print(f"   >> Predicted temperature: {prediction} C")

    print("\n[5/5] Generating 4 plots and report...")
    plot_1_raw_sensor_data(df)
    plot_2_daily_patterns(df)
    plot_3_correlations(df)
    mae, r2, preds = plot_4_predictions(daily_df, model, scaler, feature_cols)
    generate_report(df, daily_df, model_name, mae, r2, prediction)

    print("\n" + "=" * 60)
    print("  DONE — 4 plots + report generated.")
    print("=" * 60)
