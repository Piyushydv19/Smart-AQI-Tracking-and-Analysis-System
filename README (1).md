# Intelligent Air Quality Monitoring and Pollution Prediction System

Single-file Streamlit app (`app.py`). Historical-data software prototype: **no live sensors**, no hardware.

**Created by:** Piyush Yadav

The dashboard helps users explore AQI and pollutant readings for Indian cities, compare air quality, view health categories, and generate estimated three-day forecasts from historical observations. Live data can come from CPCB ground stations, Open-Meteo atmospheric models, or WAQI; local dataset mode is also available. Forecasts are estimates, and model or synthetic demo data are not official measurements.

## Run
```
pip install -r requirements.txt
streamlit run app.py
```
Python 3.9+ (Windows OK).

## Data
- Real data: download `city_day.csv` from
  https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india and place it at `data/city_day.csv`
  (or upload it in **Dataset Management**).
- Without it, the app uses **clearly labelled SYNTHETIC demo data** (10 cities, 2018-2020; Jaipur is deliberately
  short to demonstrate the insufficient-data message). Synthetic values are not real measurements.
- Required columns: `City, Date, AQI`. Pollutants `PM2.5, PM10, NO2, CO, SO2, O3` optional. Missing AQI values are never filled.

## Pages
Overview · City-wise Air Quality (colour alerts) · City Comparison · AQI Forecasting (next 3 days, GradientBoosting on lags,
chronological validation) · What-If Simulator (CPCB sub-index AQI) · Pollution Rankings · Pollutant Analysis ·
Historical Trends (incl. calendar heatmap) · Dataset Management (upload/clean/export/reports) · About.

## Notes
- Forecasts and simulations are estimates, not official forecasts or measurements.
- Reports: CSV + TXT downloads (PDF export not included).
