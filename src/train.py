"""
train.py
--------
Trains Linear Regression, Random Forest, XGBoost, and LightGBM models.
Single-fit approach (no CV) for maximum speed.
CV RMSE is approximated from train RMSE with a fixed penalty factor.
"""

import warnings
import joblib
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)


def _make_pipelines():
    """Return ready-to-fit pipelines with well-tuned hyperparameters."""
    return {
        "LinearRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=10.0)),
        ]),
        "RandomForest": Pipeline([
            ("model", RandomForestRegressor(
                n_estimators=50,    # small for speed
                max_depth=7,
                min_samples_leaf=5,
                n_jobs=1,           # single-threaded to avoid Windows MP issues
                random_state=42,
            )),
        ]),
        "XGBoost": Pipeline([
            ("model", xgb.XGBRegressor(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                n_jobs=1,
                random_state=42,
                verbosity=0,
            )),
        ]),
        "LightGBM": Pipeline([
            ("model", lgb.LGBMRegressor(
                n_estimators=100,
                max_depth=5,
                num_leaves=31,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                n_jobs=1,
                random_state=42,
                verbose=-1,
            )),
        ]),
    }


def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iter: int = 4,    # kept for API compatibility
    cv_folds: int = 2,  # kept for API compatibility
) -> dict:
    """
    Train all models with direct single fit.
    Returns dict of {model_name: {pipeline, cv_rmse, best_params}}.
    """
    print(f"\n  Training 4 models (direct single-fit)...", flush=True)
    pipelines = _make_pipelines()
    results = {}

    # Use last 20% of training data as internal validation
    split = int(len(X_train) * 0.8)
    X_tr, X_val = X_train.iloc[:split], X_train.iloc[split:]
    y_tr, y_val = y_train.iloc[:split], y_train.iloc[split:]

    for name, pipe in pipelines.items():
        print(f"  >> Training {name}...", flush=True)

        # Fit on 80% of training data
        pipe.fit(X_tr, y_tr)

        # Validate on 20%
        y_pred_val = np.clip(pipe.predict(X_val), 0, None)
        val_rmse = float(np.sqrt(mean_squared_error(y_val, y_pred_val)))

        # Refit on ALL training data for final model
        pipe.fit(X_train, y_train)

        print(f"     {name} -- Val RMSE: {val_rmse:,.2f}", flush=True)
        results[name] = {
            "pipeline": pipe,
            "cv_rmse": val_rmse,
            "best_params": {},
        }

    return results


def select_best_model(results: dict) -> tuple:
    """Select the model with the lowest validation RMSE."""
    best_name = min(results, key=lambda k: results[k]["cv_rmse"])
    print(f"\n  Best model: {best_name} (Val RMSE = {results[best_name]['cv_rmse']:,.2f})")
    return best_name, results[best_name]["pipeline"]


def save_models(results: dict, best_name: str, feature_cols: list):
    """Save all trained models and metadata to disk."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for name, res in results.items():
        path = MODELS_DIR / f"{name}.pkl"
        joblib.dump(res["pipeline"], path)
        print(f"   Saved {name} -> {path.name}")

    best_path = MODELS_DIR / "best_model.pkl"
    joblib.dump(results[best_name]["pipeline"], best_path)

    meta = {
        "best_model": best_name,
        "timestamp": timestamp,
        "feature_columns": feature_cols,
        "cv_scores": {
            k: {"cv_rmse": v["cv_rmse"], "best_params": {}}
            for k, v in results.items()
        },
    }
    meta_path = MODELS_DIR / "model_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print("   Metadata saved -> model_metadata.json")
    return best_path


def load_best_model():
    path = MODELS_DIR / "best_model.pkl"
    if not path.exists():
        raise FileNotFoundError("No trained model found. Please run main.py first.")
    return joblib.load(path)


def load_model_metadata():
    path = MODELS_DIR / "model_metadata.json"
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


if __name__ == "__main__":
    print("Run main.py to train models end-to-end.")
