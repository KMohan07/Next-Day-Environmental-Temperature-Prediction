# 🌡️ Next-Day Environmental Temperature Prediction

A machine learning pipeline that predicts tomorrow's average temperature from today's multi-sensor environmental readings — no cloud services or API keys required.

---

## 📋 Overview

This project simulates four virtual environmental sensors over 60 days, engineers 17 daily features from 30-minute interval readings, and benchmarks four regression models under rigorous Leave-One-Out Cross-Validation (LOO-CV).

**Final Prediction:** 20.9°C ± 2.4°C  
**Best Model:** Ridge Regression — MAE = 1.201°C, R² = 0.6762

---

## 🏗️ Project Structure

```
├── sensor_data_generator.py   # Simulates 4 virtual sensors (60 days × 48 readings/day)
├── prediction_model.py        # Feature engineering, model training, LOO-CV, prediction
├── report_generator.py        # Generates 6 diagnostic figures + PDF report
├── sensor_readings.csv        # Output: 2,880 rows × 8 columns of raw sensor data
└── temperature_prediction_report.pdf  # Output: full report with figures
```

---

## 🔬 Sensors Simulated

| Sensor | Unit | Key Property |
|---|---|---|
| Temperature | °C | AR(1) autoregressive base; sinusoidal intraday cycle |
| Humidity | % | Strong inverse correlation with temperature (r = −0.924) |
| Barometric Pressure | hPa | Slow random walk; pressure trends signal weather changes |
| Wind Speed | km/h | Daytime sinusoidal peaks; lognormal noise |

---

## ⚙️ Pipeline Steps

1. **Data Generation** — `sensor_data_generator.py`  
   Produces `sensor_readings.csv` with 2,880 rows (60 days × 48 half-hourly readings per sensor).

2. **Feature Engineering** — `prediction_model.py → build_daily_features()`  
   Compresses each day into **17 engineered features** across three categories:
   - 7 temperature-derived features (avg, max, min, range, morning, afternoon, evening)
   - 5 co-sensor features (humidity, pressure, pressure change, wind avg/max)
   - 5 lag & trend features (previous day's temp, max, humidity, pressure; temp trend)

3. **Model Training & Evaluation** — `prediction_model.py → train_and_evaluate()`  
   Four models benchmarked under LOO-CV on 58 training days:

   | Model | MAE (°C) | R² | Rank |
   |---|---|---|---|
   | Ridge Regression | **1.201** | **0.6762** | 🥇 Best |
   | Linear Regression | 1.165 | 0.6701 | 2nd |
   | Gradient Boosting | 1.169 | 0.6666 | 3rd |
   | Random Forest | 1.272 | 0.6195 | 4th |

4. **Prediction** — `prediction_model.py → predict_next_day()`  
   Outputs next-day average temperature with a confidence band of ±2 × LOO-CV MAE.

5. **Visualisation** — `report_generator.py`  
   Generates 6 diagnostic figures (raw data, daily patterns, sensor correlations, prediction results, feature importance, error distribution).

---

## 📊 Key Findings

- **Ridge Regression** is optimal for this small-N (58 samples), high-feature-count (17 features) setting. The L2 penalty handles correlated features like `avg_temp` and `prev_avg_temp` more gracefully than tree-based methods.
- **`prev_avg_temp`** (yesterday's mean temperature) is the single most important predictor, driven by atmospheric thermal inertia built into the AR(1) simulation.
- **Humidity** is the strongest non-lag predictor (r = −0.924); a 10% rise in relative humidity corresponds to approximately a 4°C temperature decrease.
- **Residuals** are centred at 0°C with no systematic bias or heteroscedasticity — the model is well-calibrated.
- Largest errors occur on days with abrupt weather regime changes (cold fronts, heat waves) that lag-based features cannot anticipate.

---

## 🚀 Getting Started

### Requirements

```bash
pip install numpy pandas scikit-learn matplotlib scipy
```

### Run the full pipeline

```bash
python report_generator.py
```

This will:
1. Generate `sensor_readings.csv`
2. Engineer features and train all four models
3. Output the final next-day temperature prediction
4. Save all 6 diagnostic figures and `temperature_prediction_report.pdf`

---

## 📦 Libraries Used

| Library | Purpose |
|---|---|
| `numpy` | Numerical arrays, AR(1) simulation |
| `pandas` | DataFrame operations, feature engineering aggregations |
| `scikit-learn` | Models, StandardScaler, LeaveOneOut CV, MAE, R² |
| `matplotlib` | All six diagnostic visualisation plots |
| `scipy.stats` | Pearson correlation coefficients |

---

## ⚠️ Limitations

- **Synthetic data only** — real sensors introduce calibration drift, missing values, and non-Gaussian noise not replicated here.
- **58-day training window** — a 90–180 day window would improve generalisation and allow seasonal feature capture.
- **Missing sensors** — cloud cover, dew point, solar radiation, and precipitation are absent but would materially improve forecast skill.
- **Single-day horizon** — only one-day-ahead forecasting is implemented.

---

## 🔮 Recommended Enhancements

- Extend data acquisition to 90–180 days of real sensor readings before retraining
- Add cloud cover, dew point, and solar radiation as input variables
- Apply LSTM or Temporal Convolutional Networks (TCN) directly on raw time-series (removing the feature engineering step)
- Add Fourier seasonality features (day-of-year sine/cosine transforms)
- Deploy to a Raspberry Pi with DHT22 (temperature/humidity) and BMP280 (pressure) sensors for live inference
- Implement automated daily retraining as new sensor data accumulates

---

## 📄 References

- Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR, 12, 2825–2830.
- Breiman, L. (2001). *Random Forests.* Machine Learning, 45(1), 5–32.
- Friedman, J. H. (2001). *Greedy Function Approximation: A Gradient Boosting Machine.* Annals of Statistics, 29(5), 1189–1232.
- Hoerl & Kennard (1970). *Ridge Regression: Biased Estimation for Nonorthogonal Problems.* Technometrics, 12(1), 55–67.
- Harris et al. (2020). *Array Programming with NumPy.* Nature, 585, 357–362.
- Hunter, J. D. (2007). *Matplotlib: A 2D Graphics Environment.* Computing in Science & Engineering, 9(3), 90–95.
