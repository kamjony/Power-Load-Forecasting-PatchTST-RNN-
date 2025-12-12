# src/data_loading.py
# Data fetching and cleanup base

import pandas as pd
from ucimlrepo import fetch_ucirepo 

from .config import FEATURE_COLS

def load_raw_uci():
    # Fetch dataset ID 235: Individual Household Electric Power Consumption
    dataset = fetch_ucirepo(id=235)
    # dataset.data.features is a pandas DataFrame with all columns
    df = dataset.data.features

    print("Dataset loaded:", df.shape) #(Number of rows (count), Number of columns(headings))

    # Combine Date + Time into a single datetime column
    df["datetime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"],
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce"
    )

    df = df.drop(columns=["Date", "Time"])
    df = df.set_index("datetime")

    # Convert all measurement columns to numeric (they are loaded as strings)
    df = df.apply(pd.to_numeric, errors="coerce")

    # Sort by time (important!)
    df = df.sort_index()

    # Handle missing values
    df = df.ffill().bfill()

    return df

def build_hourly_features(df):
    # Convert 1-minute data → hourly averages
    df_hourly = df.resample("H").mean()

    # Forward fill if any missing
    df_hourly = df_hourly.ffill().bfill()   

    cols_to_use = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
    ]

    df_hourly = df_hourly[cols_to_use]

    # Hour/day/month encodings
    df_hourly["hour"] = df_hourly.index.hour
    df_hourly["dayofweek"] = df_hourly.index.dayofweek
    df_hourly["month"] = df_hourly.index.month

    import numpy as np
    df_hourly["hour_sin"] = np.sin(2*np.pi*df_hourly["hour"]/24)
    df_hourly["hour_cos"] = np.cos(2*np.pi*df_hourly["hour"]/24)

    df_hourly["dow_sin"] = np.sin(2*np.pi*df_hourly["dayofweek"]/7)
    df_hourly["dow_cos"] = np.cos(2*np.pi*df_hourly["dayofweek"]/7)

    df_hourly["month_sin"] = np.sin(2*np.pi*(df_hourly["month"]-1)/12)
    df_hourly["month_cos"] = np.cos(2*np.pi*(df_hourly["month"]-1)/12)

    df_hourly = df_hourly.drop(columns=["hour", "dayofweek", "month"])

    print("Final feature set:", df_hourly.shape)
    return df_hourly[FEATURE_COLS]