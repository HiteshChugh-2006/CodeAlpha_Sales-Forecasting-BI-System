"""
preprocessing.py
----------------
Data loading, cleaning, and merging for the Sales Forecasting System.
Handles both real Rossmann-style CSVs and the auto-generated synthetic dataset.
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path

DATASET_DIR = Path(__file__).resolve().parent.parent / "dataset"


def load_data(train_path: str = None, store_path: str = None) -> pd.DataFrame:
    """Load train and store datasets; merge on Store column."""
    if train_path is None:
        train_path = DATASET_DIR / "train.csv"
    if store_path is None:
        store_path = DATASET_DIR / "store.csv"

    train_path = Path(train_path)
    store_path = Path(store_path)

    if not train_path.exists() or not store_path.exists():
        raise FileNotFoundError(
            f"Dataset files not found at {DATASET_DIR}. "
            "Please run main.py which auto-generates a synthetic dataset."
        )

    print(f"📂 Loading training data from: {train_path}")
    df = pd.read_csv(train_path, low_memory=False, parse_dates=["Date"])

    print(f"📂 Loading store metadata from: {store_path}")
    store_df = pd.read_csv(store_path, low_memory=False)

    df = df.merge(store_df, on="Store", how="left")
    print(f"✅ Merged dataset shape: {df.shape}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply data cleaning steps."""
    print("🧹 Cleaning data...")

    # Drop rows where store was closed (Sales = 0, Open = 0)
    df = df[(df["Open"] == 1) & (df["Sales"] > 0)].copy()
    print(f"   ↳ After removing closed/zero-sales rows: {df.shape}")

    # Parse date components
    df["Date"] = pd.to_datetime(df["Date"])

    # Fill missing CompetitionDistance with large value (no competition)
    df["CompetitionDistance"] = df["CompetitionDistance"].fillna(df["CompetitionDistance"].median())

    # Fill missing competition open months
    for col in ["CompetitionOpenSinceMonth", "CompetitionOpenSinceYear"]:
        df[col] = df[col].fillna(0)

    # Fill missing promo2 info
    for col in ["Promo2SinceWeek", "Promo2SinceYear"]:
        df[col] = df[col].fillna(0)

    df["PromoInterval"] = df["PromoInterval"].fillna("None")

    # Encode categorical columns
    cat_cols = ["StoreType", "Assortment", "StateHoliday"]
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype("category").cat.codes

    print(f"✅ Cleaned dataset shape: {df.shape}")
    return df


def get_processed_data(train_path: str = None, store_path: str = None) -> pd.DataFrame:
    """Full preprocessing pipeline: load + clean."""
    df = load_data(train_path, store_path)
    df = clean_data(df)
    return df


if __name__ == "__main__":
    df = get_processed_data()
    print(df.head())
    print(df.dtypes)
