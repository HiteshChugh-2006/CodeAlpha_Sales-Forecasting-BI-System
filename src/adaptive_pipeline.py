"""
src/adaptive_pipeline.py
------------------------
Bulletproof, schema-agnostic ML pipeline.

Handles ANY sales dataset:
- Small (100 rows) to large (10M+ rows)
- 1 to 10,000 entities
- Daily, weekly, monthly, or irregular time steps
- Any column names

Strategy for sparse vs dense data:
- Detects avg rows per entity
- Chooses lag periods that will actually exist in the data
- NEVER drops rows due to missing lags (fills with entity mean)
- Falls back to date-only features for very sparse data
"""

import json
import datetime
import warnings
import shutil
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
MODELS_DIR  = ROOT / "models"
DATASET_DIR = ROOT / "dataset"

for d in [REPORTS_DIR, MODELS_DIR, DATASET_DIR]:
    d.mkdir(exist_ok=True)


# =============================================================================
# Schema I/O
# =============================================================================

def load_schema():
    p = DATASET_DIR / "schema.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def save_schema(schema: dict):
    (DATASET_DIR / "schema.json").write_text(
        json.dumps(schema, indent=2), encoding="utf-8"
    )


# =============================================================================
# Date Features
# =============================================================================

def add_date_features(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    d = df[date_col]
    df["_year"]           = d.dt.year
    df["_month"]          = d.dt.month
    df["_day"]            = d.dt.day
    df["_dayofweek"]      = d.dt.dayofweek
    df["_quarter"]        = d.dt.quarter
    df["_weekofyear"]     = d.dt.isocalendar().week.astype(int)
    df["_is_month_end"]   = d.dt.is_month_end.astype(int)
    df["_is_month_start"] = d.dt.is_month_start.astype(int)
    df["_sin_month"]      = np.sin(2 * np.pi * df["_month"] / 12)
    df["_cos_month"]      = np.cos(2 * np.pi * df["_month"] / 12)
    df["_sin_dow"]        = np.sin(2 * np.pi * df["_dayofweek"] / 7)
    df["_cos_dow"]        = np.cos(2 * np.pi * df["_dayofweek"] / 7)
    # Days since start of dataset (global trend feature)
    t0 = d.min()
    df["_days_since_start"] = (d - t0).dt.days
    return df


# =============================================================================
# Density-Adaptive Lag Features
# =============================================================================

def choose_lags(avg_rows_per_entity: float):
    """
    Choose lag periods and rolling windows based on data density.
    Returns (lags, windows).
    Never chooses a lag > avg_rows_per_entity // 2 so data always exists.
    """
    n = avg_rows_per_entity
    if n < 4:
        # Extremely sparse: no lags, use only date + entity features
        return [], []
    elif n < 8:
        return [1, 2], [2]
    elif n < 15:
        return [1, 2, 3], [2, 3]
    elif n < 30:
        return [1, 3, 5, 7], [3, 7]
    elif n < 60:
        return [7, 14], [7, 14]
    elif n < 120:
        return [7, 14, 30], [7, 14, 30]
    else:
        return [7, 14, 30, 60], [7, 14, 30]


def add_lag_features(df: pd.DataFrame, target_col: str,
                     entity_key: str, lags: list, windows: list) -> pd.DataFrame:
    """
    Add lag and rolling features.
    NaN values (insufficient history) are filled with entity expanding mean.
    No rows are ever dropped.
    """
    if not lags and not windows:
        return df

    grp = df.groupby(entity_key)[target_col]

    for lag in lags:
        col = f"_lag_{lag}"
        shifted = grp.shift(lag)
        # Fill NaN with the expanding mean of available values for that entity
        filled = df.groupby(entity_key)[target_col].transform(
            lambda x: x.shift(lag).fillna(x.expanding().mean())
        )
        df[col] = filled

    for win in windows:
        df[f"_rollmean_{win}"] = grp.transform(
            lambda x: x.shift(1).rolling(win, min_periods=1).mean()
        )
        df[f"_rollstd_{win}"] = grp.transform(
            lambda x: x.shift(1).rolling(win, min_periods=1).std().fillna(0)
        )

    return df


# =============================================================================
# Main Adaptive Pipeline
# =============================================================================

def run_adaptive_pipeline(schema=None, verbose=True):
    """
    Fully adaptive ML pipeline. Works with any sales dataset.
    Returns (metadata_dict, results_dict, processed_df).
    """

    def log(msg):
        if verbose:
            print(msg, flush=True)

    # -------------------------------------------------------------------------
    # 1. Load schema
    # -------------------------------------------------------------------------
    if schema is None:
        schema = load_schema()
    if schema is None:
        raise ValueError(
            "No schema.json found. Please define your schema in "
            "Data Management -> Define Schema before training."
        )

    target_col   = schema.get("target_col", "")
    date_col     = schema.get("date_col", "")
    entity_cols  = schema.get("entity_cols", [])
    numeric_cols = schema.get("numeric_feature_cols", [])
    aggregation  = schema.get("aggregation", "sum")

    if not target_col or not date_col:
        raise ValueError(
            "Schema is missing target_col or date_col. "
            "Go to Data Management -> Define Schema."
        )

    # -------------------------------------------------------------------------
    # 2. Load raw data
    # -------------------------------------------------------------------------
    raw_path = DATASET_DIR / "raw_data.csv"
    if not raw_path.exists():
        raise FileNotFoundError(
            "raw_data.csv not found. Upload your dataset first."
        )

    log("\n" + "=" * 55)
    log("ADAPTIVE PIPELINE - Loading data")
    df = pd.read_csv(raw_path, low_memory=False)
    log(f"   Raw shape: {df.shape}")

    # -------------------------------------------------------------------------
    # 3. Clean & validate
    # -------------------------------------------------------------------------
    if date_col not in df.columns:
        raise ValueError(f"Date column '{date_col}' not found in dataset.")
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    df[date_col]   = pd.to_datetime(df[date_col], infer_datetime_format=True, errors="coerce")
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    n_before = len(df)
    df = df.dropna(subset=[date_col, target_col])
    df = df[df[target_col] >= 0].copy()   # allow 0, just not negative
    n_after = len(df)
    log(f"   After cleaning: {n_after:,} rows  (dropped {n_before - n_after:,})")

    if n_after < 5:
        raise ValueError(
            f"Only {n_after} valid rows found after cleaning. "
            "Check that your target column contains numeric values."
        )

    # -------------------------------------------------------------------------
    # 4. Build entity key
    # -------------------------------------------------------------------------
    valid_ent = [c for c in entity_cols if c in df.columns]
    if valid_ent:
        df["_entity_key"] = (
            df[valid_ent].astype(str).apply("|".join, axis=1)
        )
    else:
        df["_entity_key"] = "total"

    # -------------------------------------------------------------------------
    # 5. Aggregate to entity+date granularity
    # -------------------------------------------------------------------------
    agg_dict = {target_col: aggregation}
    for col in numeric_cols:
        if col in df.columns:
            agg_dict[col] = "mean"

    group_keys = ["_entity_key", date_col] + valid_ent
    group_keys = list(dict.fromkeys(group_keys))
    df_agg = df.groupby(group_keys, dropna=False).agg(agg_dict).reset_index()
    df_agg = df_agg.sort_values([date_col, "_entity_key"]).reset_index(drop=True)

    n_entities = df_agg["_entity_key"].nunique()
    avg_rows   = len(df_agg) / max(n_entities, 1)
    log(f"   After aggregation: {len(df_agg):,} rows  |  {n_entities} entities")
    log(f"   Avg rows/entity: {avg_rows:.1f}")

    if len(df_agg) < 5:
        raise ValueError(
            f"Too few rows after aggregation ({len(df_agg)}). "
            "Try removing some entity grouping columns to increase rows per entity."
        )

    # -------------------------------------------------------------------------
    # 6. Feature engineering (adaptive to data density)
    # -------------------------------------------------------------------------
    log("\nFeature engineering:")
    df_agg = add_date_features(df_agg, date_col)

    LAGS, WINDOWS = choose_lags(avg_rows)
    log(f"   Lag strategy: lags={LAGS}  windows={WINDOWS}")

    if LAGS or WINDOWS:
        df_agg = add_lag_features(df_agg, target_col, "_entity_key", LAGS, WINDOWS)

    # Encode entity columns
    enc_cols = []
    for col in valid_ent:
        if col in df_agg.columns:
            df_agg[f"_enc_{col}"] = df_agg[col].astype("category").cat.codes
            enc_cols.append(f"_enc_{col}")
    df_agg["_enc_entity"] = df_agg["_entity_key"].astype("category").cat.codes
    enc_cols.append("_enc_entity")

    # Extra numeric features that were in the raw data
    extra_num = [c for c in numeric_cols if c in df_agg.columns]

    # Build full feature list (only cols that actually exist)
    DATE_FEATS = ["_year","_month","_day","_dayofweek","_quarter","_weekofyear",
                  "_is_month_end","_is_month_start","_sin_month","_cos_month",
                  "_sin_dow","_cos_dow","_days_since_start"]
    LAG_FEATS  = (
        [f"_lag_{l}"      for l in LAGS]    +
        [f"_rollmean_{w}" for w in WINDOWS] +
        [f"_rollstd_{w}"  for w in WINDOWS]
    )

    feature_cols = DATE_FEATS + LAG_FEATS + enc_cols + extra_num
    feature_cols = [c for c in feature_cols if c in df_agg.columns]
    log(f"   Total features: {len(feature_cols)}")

    # Final safety: fill any remaining NaN in features
    df_agg[feature_cols] = df_agg[feature_cols].fillna(0)

    # -------------------------------------------------------------------------
    # 7. Train / test split (time-based, no leakage)
    # -------------------------------------------------------------------------
    df_agg = df_agg.sort_values(date_col).reset_index(drop=True)

    # Guarantee at least 1 train and 1 test row
    n_total = len(df_agg)
    split   = max(1, min(int(n_total * 0.8), n_total - 1))

    X_train = df_agg.iloc[:split][feature_cols]
    y_train = df_agg.iloc[:split][target_col]
    X_test  = df_agg.iloc[split:][feature_cols]
    y_test  = df_agg.iloc[split:][target_col]

    # Subsample for speed on huge datasets
    MAX_TRAIN = 15_000
    if len(X_train) > MAX_TRAIN:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(X_train), MAX_TRAIN, replace=False)
        X_train = X_train.iloc[idx]
        y_train = y_train.iloc[idx]

    log(f"\n   Train: {len(X_train):,}  |  Test: {len(X_test):,}  |  Features: {len(feature_cols)}")

    # -------------------------------------------------------------------------
    # 8. Model training
    # -------------------------------------------------------------------------
    def _build_models():
        models = {
            "Ridge": Pipeline([
                ("scaler", RobustScaler()),
                ("model",  Ridge(alpha=1.0)),
            ]),
            "RandomForest": RandomForestRegressor(
                n_estimators=200, max_depth=12,
                random_state=42, n_jobs=-1
            ),
        }
        try:
            import xgboost as xgb
            models["XGBoost"] = xgb.XGBRegressor(
                n_estimators=300, learning_rate=0.05, max_depth=6,
                subsample=0.8, colsample_bytree=0.8,
                random_state=42, verbosity=0, n_jobs=-1
            )
        except ImportError:
            pass
        try:
            import lightgbm as lgb
            models["LightGBM"] = lgb.LGBMRegressor(
                n_estimators=300, learning_rate=0.05, max_depth=6,
                num_leaves=63, subsample=0.8,
                random_state=42, verbose=-1, n_jobs=-1
            )
        except ImportError:
            pass
        return models

    candidates = _build_models()
    log("\nModel training:")
    results = {}

    for name, model in candidates.items():
        log(f"   >> {name}...")
        try:
            model.fit(X_train.values, y_train.values)
            preds = np.clip(model.predict(X_test.values), 0, None)
            rmse  = float(np.sqrt(mean_squared_error(y_test, preds)))
            mae   = float(mean_absolute_error(y_test, preds))
            r2    = float(r2_score(y_test, preds))
            mape  = float(np.mean(np.abs((y_test.values - preds) / (np.abs(y_test.values) + 1e-8))) * 100)
            results[name] = dict(rmse=rmse, mae=mae, r2=r2, mape=mape,
                                 model=model, preds=preds)
            log(f"      RMSE={rmse:,.1f}  MAE={mae:,.1f}  R2={r2:.4f}  MAPE={mape:.2f}%")
        except Exception as e:
            log(f"      SKIPPED ({e})")

    if not results:
        raise RuntimeError("All models failed to train. Check your data quality.")

    best_name = min(results, key=lambda k: results[k]["rmse"])
    log(f"\n   Best model: {best_name}")

    # -------------------------------------------------------------------------
    # 9. Save models
    # -------------------------------------------------------------------------
    for name, info in results.items():
        joblib.dump(info["model"], MODELS_DIR / f"{name}.pkl")
    shutil.copy(MODELS_DIR / f"{best_name}.pkl", MODELS_DIR / "best_model.pkl")

    # Save test predictions (for Model Performance page)
    test_df = df_agg.iloc[split:].copy().reset_index(drop=True)
    test_df["_predicted"] = np.clip(results[best_name]["preds"], 0, None)
    test_df["_residual"]  = test_df[target_col] - test_df["_predicted"]
    test_df.to_csv(REPORTS_DIR / "test_predictions.csv", index=False)

    # Save metrics
    pd.DataFrame([
        {"Model": k, "RMSE": v["rmse"], "MAE": v["mae"],
         "R2": v["r2"], "MAPE": v["mape"]}
        for k, v in results.items()
    ]).to_csv(REPORTS_DIR / "model_metrics.csv", index=False)

    # -------------------------------------------------------------------------
    # 10. Metadata
    # -------------------------------------------------------------------------
    metadata = {
        "best_model":   best_name,
        "feature_cols": feature_cols,
        "target_col":   target_col,
        "date_col":     date_col,
        "entity_cols":  entity_cols,
        "lags":         LAGS,
        "windows":      WINDOWS,
        "pipeline":     "adaptive",
        "n_train":      len(X_train),
        "n_test":       len(X_test),
        "n_entities":   int(n_entities),
        "timestamp":    datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "metrics": {
            k: {m: round(float(v), 6) for m, v in info.items()
                if m not in ("model", "preds")}
            for k, info in results.items()
        },
    }
    (MODELS_DIR / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    # Update schema
    schema.update({
        "feature_cols":  feature_cols,
        "entity_key_col": "_entity_key",
        "lags":   LAGS,
        "windows": WINDOWS,
    })
    save_schema(schema)

    # Save processed data for Analytics
    df_agg.to_csv(DATASET_DIR / "processed_data.csv", index=False)

    # -------------------------------------------------------------------------
    # 11. Generate forecast
    # -------------------------------------------------------------------------
    _generate_forecast(
        df_agg, schema, feature_cols,
        results[best_name]["model"],
        target_col, date_col,
        lags=LAGS, windows=WINDOWS, horizon=30
    )

    log("\n" + "=" * 55)
    log("Adaptive pipeline complete.")
    return (
        metadata,
        {k: {m: v for m, v in i.items() if m not in ("model", "preds")}
         for k, i in results.items()},
        df_agg,
    )


# =============================================================================
# Forecast Generation
# =============================================================================

def _generate_forecast(df_agg, schema, feature_cols, model,
                       target_col, date_col, lags, windows, horizon=30):
    """
    Generate recursive 30-day forecasts per entity.
    Robust to any lag configuration or data sparsity.
    """
    entity_key_col = "_entity_key"
    entities       = df_agg[entity_key_col].unique()
    all_forecasts  = []

    for entity in entities[:100]:   # cap at 100 for performance
        ent_df = (df_agg[df_agg[entity_key_col] == entity]
                  .sort_values(date_col).copy())
        if len(ent_df) < 1:
            continue

        history          = list(ent_df[target_col].values)
        last_date        = ent_df[date_col].max()
        days_since_start = int((last_date - df_agg[date_col].min()).days)

        # Entity encoding values from training data
        enc_vals = {}
        for c in feature_cols:
            if c.startswith("_enc_") and c in ent_df.columns:
                enc_vals[c] = int(ent_df[c].iloc[0])

        for step in range(1, horizon + 1):
            fdate = last_date + pd.Timedelta(days=step)

            row = {
                "_year":           fdate.year,
                "_month":          fdate.month,
                "_day":            fdate.day,
                "_dayofweek":      fdate.dayofweek,
                "_quarter":        (fdate.month - 1) // 3 + 1,
                "_weekofyear":     fdate.isocalendar()[1],
                "_is_month_end":   int(fdate.day >= 28 and
                                       (fdate + pd.Timedelta(days=1)).month != fdate.month),
                "_is_month_start": int(fdate.day == 1),
                "_sin_month":      np.sin(2 * np.pi * fdate.month / 12),
                "_cos_month":      np.cos(2 * np.pi * fdate.month / 12),
                "_sin_dow":        np.sin(2 * np.pi * fdate.dayofweek / 7),
                "_cos_dow":        np.cos(2 * np.pi * fdate.dayofweek / 7),
                "_days_since_start": days_since_start + step,
            }

            # Lag features from rolling history
            hist_arr = np.array(history)
            for lag in lags:
                key = f"_lag_{lag}"
                row[key] = float(hist_arr[-lag]) if len(hist_arr) >= lag else float(hist_arr.mean())
            for win in windows:
                tail = hist_arr[-win:] if len(hist_arr) >= win else hist_arr
                row[f"_rollmean_{win}"] = float(tail.mean())
                row[f"_rollstd_{win}"]  = float(tail.std()) if len(tail) > 1 else 0.0

            # Entity encodings
            row.update(enc_vals)

            # Build feature vector — reindex fills missing cols with 0
            X_row = (pd.DataFrame([row])
                     .reindex(columns=feature_cols, fill_value=0)
                     .values)
            pred = float(np.clip(model.predict(X_row)[0], 0, None))
            history.append(pred)

            all_forecasts.append({
                date_col:          fdate,
                entity_key_col:    entity,
                "ForecastedSales": round(pred, 4),
            })

    if all_forecasts:
        pd.DataFrame(all_forecasts).to_csv(
            REPORTS_DIR / "forecast.csv", index=False
        )
