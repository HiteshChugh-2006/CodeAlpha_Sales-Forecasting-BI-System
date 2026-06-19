"""
predict.py
----------
Load best model and generate future sales forecasts.
"""

import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import timedelta

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"
REPORTS_DIR.mkdir(exist_ok=True)


def load_best_model_and_meta():
    """Load best model pipeline and its metadata."""
    model_path = MODELS_DIR / "best_model.pkl"
    meta_path  = MODELS_DIR / "model_metadata.json"

    if not model_path.exists():
        raise FileNotFoundError("No trained model found. Run main.py first.")

    pipeline = joblib.load(model_path)

    meta = {}
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)

    return pipeline, meta


def build_future_frame(
    df: pd.DataFrame,
    store_id: int,
    forecast_days: int = 30,
) -> pd.DataFrame:
    """
    Build a feature-ready DataFrame for future dates for one store,
    using the last known rows as rolling/lag seeds.
    """
    from src.feature_engineering import (
        add_date_features, add_seasonal_features,
        add_competition_features,
    )

    store_df = df[df["Store"] == store_id].sort_values("Date").copy()
    last_date = store_df["Date"].max()
    future_dates = pd.date_range(last_date + timedelta(days=1), periods=forecast_days, freq="D")

    # Replicate last store row for static features
    template = store_df.iloc[[-1]].copy()
    rows = []
    for d in future_dates:
        r = template.copy()
        r["Date"] = d
        r["DayOfWeek"] = d.dayofweek
        r["Open"] = 1
        r["Promo"] = 1 if d.dayofweek < 5 else 0
        r["SchoolHoliday"] = 0
        r["StateHoliday"] = 0
        rows.append(r)

    future_df = pd.concat(rows, ignore_index=True)
    future_df = add_date_features(future_df)
    future_df = add_seasonal_features(future_df)
    future_df = add_competition_features(future_df)

    # Seed lag/rolling features from historical data
    hist_sales = store_df["Sales"].values
    n = len(hist_sales)

    for lag in [1, 7, 14, 30]:
        future_df[f"Sales_Lag_{lag}"] = hist_sales[-lag] if n >= lag else hist_sales[-1]

    for window in [7, 14, 30]:
        future_df[f"Sales_RollMean_{window}"] = hist_sales[-window:].mean() if n >= window else hist_sales.mean()
        future_df[f"Sales_RollStd_{window}"]  = hist_sales[-window:].std()  if n >= window else 0.0

    future_df["Sales_EMA_7"]  = hist_sales[-7:].mean()  if n >= 7  else hist_sales.mean()
    future_df["Sales_EMA_30"] = hist_sales[-30:].mean() if n >= 30 else hist_sales.mean()
    future_df["DayIndex"] = (future_df["Date"] - df["Date"].min()).dt.days

    return future_df


def predict_future(
    pipeline,
    df: pd.DataFrame,
    feature_cols: list,
    store_id: int = 1,
    forecast_days: int = 30,
) -> pd.DataFrame:
    """Generate forecast for a single store over the next N days."""
    future_df = build_future_frame(df, store_id=store_id, forecast_days=forecast_days)

    # Keep only columns that exist in future_df
    available = [c for c in feature_cols if c in future_df.columns]
    X_future = future_df[available].fillna(0)

    # Encode any remaining object/category columns → int codes
    # (LightGBM and XGBoost require fully numeric input)
    for col in X_future.select_dtypes(include=["object", "category"]).columns:
        X_future[col] = X_future[col].astype("category").cat.codes
    X_future = X_future.apply(pd.to_numeric, errors="coerce").fillna(0)

    y_pred = np.clip(pipeline.predict(X_future), 0, None)

    result = pd.DataFrame({
        "Date":           future_df["Date"].values,
        "Store":          store_id,
        "Forecast_Sales": y_pred.round(0).astype(int),
    })
    return result


def batch_forecast(
    pipeline,
    df: pd.DataFrame,
    feature_cols: list,
    forecast_days: int = 30,
    top_stores: int = 10,
) -> pd.DataFrame:
    """Generate forecasts for top N stores."""
    stores = df.groupby("Store")["Sales"].sum().nlargest(top_stores).index.tolist()
    dfs = []
    for s in stores:
        try:
            r = predict_future(pipeline, df, feature_cols, store_id=s, forecast_days=forecast_days)
            dfs.append(r)
        except Exception as e:
            print(f"   ⚠️  Skipping store {s}: {e}")
    if not dfs:
        return pd.DataFrame()
    return pd.concat(dfs, ignore_index=True)


def save_forecast(forecast_df: pd.DataFrame) -> str:
    path = REPORTS_DIR / "forecast.csv"
    forecast_df.to_csv(path, index=False)
    print(f"   📄 Forecast saved → {path}")
    return str(path)


if __name__ == "__main__":
    print("Run main.py to generate forecasts end-to-end.")
