"""
feature_engineering.py
-----------------------
Creates date, lag, rolling, seasonal, and trend features for ML models.
"""

import pandas as pd
import numpy as np
from pathlib import Path


def add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract temporal features from the Date column."""
    df = df.copy()
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Day"] = df["Date"].dt.day
    df["DayOfWeek"] = df["Date"].dt.dayofweek          # 0=Monday
    df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)
    df["Quarter"] = df["Date"].dt.quarter
    df["IsWeekend"] = (df["DayOfWeek"] >= 5).astype(int)
    df["IsMonthStart"] = df["Date"].dt.is_month_start.astype(int)
    df["IsMonthEnd"] = df["Date"].dt.is_month_end.astype(int)
    df["IsQuarterStart"] = df["Date"].dt.is_quarter_start.astype(int)
    df["IsQuarterEnd"] = df["Date"].dt.is_quarter_end.astype(int)
    return df


def add_seasonal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add Fourier-based and categorical seasonal features."""
    df = df.copy()
    # Sine/cosine encoding of day-of-year for smooth periodicity
    day_of_year = df["Date"].dt.dayofyear
    df["Sin_DayOfYear"] = np.sin(2 * np.pi * day_of_year / 365.25)
    df["Cos_DayOfYear"] = np.cos(2 * np.pi * day_of_year / 365.25)
    df["Sin_Month"] = np.sin(2 * np.pi * df["Month"] / 12)
    df["Cos_Month"] = np.cos(2 * np.pi * df["Month"] / 12)
    df["Sin_DayOfWeek"] = np.sin(2 * np.pi * df["DayOfWeek"] / 7)
    df["Cos_DayOfWeek"] = np.cos(2 * np.pi * df["DayOfWeek"] / 7)

    # Is holiday season (Nov–Dec)
    df["IsHolidaySeason"] = df["Month"].isin([11, 12]).astype(int)
    # Is summer (Jun–Aug)
    df["IsSummer"] = df["Month"].isin([6, 7, 8]).astype(int)
    return df


def add_lag_features(df: pd.DataFrame, lags: list = None) -> pd.DataFrame:
    """Add sales lag features per store."""
    if lags is None:
        lags = [1, 7, 14, 30]

    df = df.sort_values(["Store", "Date"]).copy()
    for lag in lags:
        df[f"Sales_Lag_{lag}"] = (
            df.groupby("Store")["Sales"].shift(lag)
        )
    return df


def add_rolling_features(df: pd.DataFrame, windows: list = None) -> pd.DataFrame:
    """Add rolling mean/std sales features per store."""
    if windows is None:
        windows = [7, 14, 30]

    df = df.sort_values(["Store", "Date"]).copy()
    for window in windows:
        df[f"Sales_RollMean_{window}"] = (
            df.groupby("Store")["Sales"]
            .transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
        )
        df[f"Sales_RollStd_{window}"] = (
            df.groupby("Store")["Sales"]
            .transform(lambda x: x.shift(1).rolling(window, min_periods=1).std().fillna(0))
        )
    return df


def add_trend_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add a numeric day index and store-level sales trend."""
    df = df.copy()
    df["DayIndex"] = (df["Date"] - df["Date"].min()).dt.days

    # Exponential moving average as trend proxy (per store)
    df = df.sort_values(["Store", "Date"])
    df["Sales_EMA_7"] = (
        df.groupby("Store")["Sales"]
        .transform(lambda x: x.shift(1).ewm(span=7, min_periods=1).mean())
    )
    df["Sales_EMA_30"] = (
        df.groupby("Store")["Sales"]
        .transform(lambda x: x.shift(1).ewm(span=30, min_periods=1).mean())
    )
    return df


def add_competition_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode competition distance as log-transformed and binned."""
    df = df.copy()
    if "CompetitionDistance" in df.columns:
        df["Log_CompetitionDistance"] = np.log1p(df["CompetitionDistance"])
        df["CompetitionNear"] = (df["CompetitionDistance"] < 1000).astype(int)
    return df


def build_features(df: pd.DataFrame, drop_na: bool = True) -> pd.DataFrame:
    """Full feature engineering pipeline."""
    print("⚙️  Building features...")
    df = add_date_features(df)
    df = add_seasonal_features(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = add_trend_features(df)
    df = add_competition_features(df)

    if drop_na:
        before = len(df)
        df = df.dropna()
        print(f"   ↳ Dropped {before - len(df)} rows with NaN from lag features")

    print(f"✅ Feature engineering complete. Shape: {df.shape}")
    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    """Return the list of feature columns (excluding target and metadata)."""
    exclude = {
        "Sales", "Date", "Customers", "Id", "PromoInterval",
    }
    return [c for c in df.columns if c not in exclude]


if __name__ == "__main__":
    from src.preprocessing import get_processed_data
    df = get_processed_data()
    df = build_features(df)
    features = get_feature_columns(df)
    print(f"Total features: {len(features)}")
    print(features)
