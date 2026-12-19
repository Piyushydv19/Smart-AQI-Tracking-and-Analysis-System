# Smart AQI Tracking and Analysis System

A real-time air quality monitoring and analytics platform that retrieves live AQI and pollutant data for Indian cities through external APIs and environmental monitoring sources.

**Created by:** Piyush Yadav

## Overview

The Smart AQI Tracking and Analysis System provides an interactive dashboard to monitor air quality across Indian cities. It collects available AQI and pollutant readings from external data sources, processes the retrieved information, and presents it through interactive charts, visual indicators, and city-wise comparisons.

The platform helps users understand current pollution levels, compare air quality between cities, explore pollutant concentrations, and identify areas with poor air quality.

This is a software-based monitoring solution. It does not require physical sensors or hardware.

## Key Features

- **Real-Time AQI Monitoring:** Retrieve current air quality readings through external APIs.
- **City-Wise Monitoring:** Explore AQI levels across different Indian cities.
- **AQI Classification:** Display air quality categories using colour-coded indicators.
- **City Comparison:** Compare air quality between multiple cities.
- **Pollutant Analysis:** Explore PM2.5, PM10, NO2, CO, SO2 and O3 readings when available.
- **Pollution Rankings:** Identify cities with relatively higher and lower AQI.
- **Interactive Visualizations:** Present air quality information through charts, gauges and dashboards.
- **What-If Simulator:** Explore estimated AQI changes under different pollutant conditions.

## Data Sources

The application retrieves environmental data through integrated external APIs and monitoring sources, depending on availability.

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Plotly
- Requests
- REST APIs

## Installation and Execution

```bash
pip install -r requirements.txt
streamlit run app.py
```

**Requirements:** Python 3.9 or above.

## Important Notes

- AQI readings depend on the availability and update frequency of external data sources.
- Missing pollutant readings are not treated as actual measurements.
- The What-If Simulator provides estimates, not official measurements.
- No physical sensors or hardware are required.
