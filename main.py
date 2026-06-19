"""
main.py
-------
End-to-end ML pipeline orchestrator for the Sales Forecasting System.

Steps:
  1. Generate synthetic dataset (if not present)
  2. Load & preprocess data
  3. Feature engineering
  4. Train/test split
  5. Train all models with hyperparameter tuning
  6. Evaluate models → select best
  7. Save models + metadata
  8. Generate future forecast
  9. Generate evaluation charts + HTML report
"""

import sys
import warnings
import time
import numpy as np
import pandas as pd
from pathlib import Path

# Force UTF-8 output on Windows
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

warnings.filterwarnings("ignore")

# ── Ensure project root is on path ────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

DATASET_DIR = ROOT / "dataset"
MODELS_DIR  = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

for d in [DATASET_DIR, MODELS_DIR, REPORTS_DIR]:
    d.mkdir(exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 0 — Synthetic Dataset Generator
# ══════════════════════════════════════════════════════════════════════════════

def generate_synthetic_dataset(n_stores: int = 200, days: int = 1825, seed: int = 42):
    """
    Generate a Rossmann-style synthetic dataset.
    Produces  dataset/train.csv  and  dataset/store.csv.
    """
    rng = np.random.default_rng(seed)

    # ── Store metadata ─────────────────────────────────────────────────────
    store_types  = rng.choice(["a", "b", "c", "d"], size=n_stores, p=[0.5, 0.15, 0.25, 0.1])
    assortments  = rng.choice(["a", "b", "c"],       size=n_stores, p=[0.7, 0.1, 0.2])
    comp_dist    = rng.uniform(100, 15000, size=n_stores)
    promo2       = rng.integers(0, 2, size=n_stores)
    comp_month   = rng.integers(1, 13, size=n_stores)
    comp_year    = rng.integers(2005, 2014, size=n_stores)
    promo2_week  = rng.integers(1, 53, size=n_stores)
    promo2_year  = rng.integers(2009, 2014, size=n_stores)
    intervals    = rng.choice(["Jan,Apr,Jul,Oct", "Feb,May,Aug,Nov", "Mar,Jun,Sept,Dec", "None"],
                               size=n_stores, p=[0.25, 0.25, 0.25, 0.25])

    store_df = pd.DataFrame({
        "Store":                   range(1, n_stores + 1),
        "StoreType":               store_types,
        "Assortment":              assortments,
        "CompetitionDistance":     comp_dist,
        "CompetitionOpenSinceMonth": comp_month,
        "CompetitionOpenSinceYear":  comp_year,
        "Promo2":                  promo2,
        "Promo2SinceWeek":         promo2_week,
        "Promo2SinceYear":         promo2_year,
        "PromoInterval":           intervals,
    })

    # ── Store base sales (heterogeneous) ───────────────────────────────────
    base_sales = rng.uniform(3000, 15000, size=n_stores)
    store_noise_factor = rng.uniform(0.8, 1.2, size=n_stores)

    # ── Time series generation ─────────────────────────────────────────────
    import datetime
    # Always end at today so the dashboard shows current data
    end_date   = datetime.date.today()
    start_date = end_date - datetime.timedelta(days=days - 1)
    dates = [start_date + datetime.timedelta(days=i) for i in range(days)]

    rows = []
    for s_idx in range(n_stores):
        store_id = s_idx + 1
        b = base_sales[s_idx] * store_noise_factor[s_idx]
        for d in dates:
            dow       = d.weekday()  # 0=Mon
            month     = d.month
            day       = d.day

            # Closed on Sunday ~10% of stores close on Sunday
            if dow == 6 and rng.random() < 0.9:
                rows.append({
                    "Store": store_id, "DayOfWeek": dow + 1,
                    "Date": d.isoformat(), "Sales": 0, "Customers": 0,
                    "Open": 0, "Promo": 0, "StateHoliday": "0",
                    "SchoolHoliday": 0
                })
                continue

            # Seasonality
            seasonal  = 1.0 + 0.25 * np.sin(2 * np.pi * (month - 1) / 12)
            # Christmas boost
            if month == 12 and day >= 15:
                seasonal += 0.4
            # Summer dip
            if month in [7, 8]:
                seasonal -= 0.1
            # Weekend effect
            weekend   = 1.15 if dow >= 5 else 1.0
            # Promo
            promo      = rng.random() < 0.4
            promo_mult = 1.25 if promo else 1.0
            # State holiday
            state_hol  = "0"
            hol_mult   = 1.0
            if month in [1] and day == 1:
                state_hol = "a"; hol_mult = 0.4
            elif month == 12 and day == 25:
                state_hol = "b"; hol_mult = 0.3
            # School holiday
            school_hol = 1 if month in [7, 8, 12] else 0
            school_mult = 1.1 if school_hol else 1.0

            noise    = rng.normal(1.0, 0.08)
            sales    = max(0, b * seasonal * weekend * promo_mult * hol_mult * school_mult * noise)
            customers = int(max(0, sales / rng.uniform(6, 14)))

            rows.append({
                "Store":        store_id,
                "DayOfWeek":    dow + 1,
                "Date":         d.isoformat(),
                "Sales":        round(sales, 0),
                "Customers":    customers,
                "Open":         1,
                "Promo":        int(promo),
                "StateHoliday": state_hol,
                "SchoolHoliday": school_hol,
            })

    train_df = pd.DataFrame(rows)

    train_path = DATASET_DIR / "train.csv"
    store_path = DATASET_DIR / "store.csv"
    train_df.to_csv(train_path, index=False)
    store_df.to_csv(store_path, index=False)
    print(f"✅ Synthetic dataset: {len(train_df):,} rows | {n_stores} stores | {days} days")
    print(f"   💾 Saved → {train_path}")
    print(f"   💾 Saved → {store_path}")
    return train_df, store_df


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    t0 = time.time()
    print("=" * 65)
    print("  Sales Forecasting & Business Intelligence System")
    print("  ML Pipeline")
    print("=" * 65)

    # ── STEP 0: Dataset ────────────────────────────────────────────────────
    train_csv = DATASET_DIR / "train.csv"
    store_csv = DATASET_DIR / "store.csv"

    if not train_csv.exists() or not store_csv.exists():
        print("\n📊 Dataset not found — generating synthetic Rossmann-style data...")
        generate_synthetic_dataset(n_stores=200, days=1825)  # 5 years ending today
    else:
        # Check if existing data has the right date range (force regen if stale)
        try:
            existing = pd.read_csv(train_csv, usecols=["Date"])
            existing["Date"] = pd.to_datetime(existing["Date"])
            days_in_file = (existing["Date"].max() - existing["Date"].min()).days
            if days_in_file < 1800:  # less than ~5 years
                print(f"\n⚠️  Existing data only spans {days_in_file} days — regenerating with 5 years...")
                generate_synthetic_dataset(n_stores=200, days=1825)
            else:
                print(f"\n📂 Dataset found: {len(existing):,} rows spanning {days_in_file} days")
        except Exception:
            print(f"\n📂 Dataset found: {train_csv}")

    # ── STEP 1: Preprocessing ─────────────────────────────────────────────
    print("\n" + "─" * 50)
    print("STEP 1: Preprocessing")
    from src.preprocessing import get_processed_data
    df = get_processed_data(str(train_csv), str(store_csv))

    # ── STEP 2: Feature Engineering ───────────────────────────────────────
    print("\n" + "─" * 50)
    print("STEP 2: Feature Engineering")
    from src.feature_engineering import build_features, get_feature_columns
    df = build_features(df, drop_na=True)
    feature_cols = get_feature_columns(df)
    print(f"   Total features: {len(feature_cols)}")

    # ── STEP 3: Train/Test Split (time-based) ─────────────────────────────
    print("\n" + "─" * 50)
    print("STEP 3: Train/Test Split")
    df = df.sort_values("Date").reset_index(drop=True)
    split_idx = int(len(df) * 0.8)
    train_df  = df.iloc[:split_idx]
    test_df   = df.iloc[split_idx:]

    # Subsample for speed — 10K rows sufficient for demonstration
    MAX_TRAIN = 10_000
    if len(train_df) > MAX_TRAIN:
        print(f"   Subsampling training set to {MAX_TRAIN:,} rows for speed...")
        train_df = train_df.sample(MAX_TRAIN, random_state=42)

    X_train = train_df[feature_cols].fillna(0)
    y_train = train_df["Sales"]
    X_test  = test_df[feature_cols].fillna(0)
    y_test  = test_df["Sales"]
    print(f"   Train: {len(X_train):,} | Test: {len(X_test):,} | Features: {len(feature_cols)}")

    # ── STEP 4: Training ──────────────────────────────────────────────────
    print("\n" + "─" * 50)
    print("STEP 4: Model Training")
    from src.train import train_all_models, select_best_model, save_models
    trained = train_all_models(X_train, y_train, n_iter=4, cv_folds=2)

    # ── STEP 5: Evaluation ────────────────────────────────────────────────
    print("\n" + "─" * 50)
    print("STEP 5: Evaluation")
    from src.evaluate import (
        evaluate_all_models, plot_actual_vs_predicted, plot_residuals,
        plot_feature_importance, plot_model_comparison,
        save_metrics_csv, generate_html_report
    )
    metrics_df = evaluate_all_models(trained, X_test, y_test)
    best_name, best_pipeline = select_best_model(trained)

    # ── STEP 6: Save Models ───────────────────────────────────────────────
    print("\n" + "─" * 50)
    print("STEP 6: Saving Models")
    save_models(trained, best_name, feature_cols)

    # ── STEP 7: Charts & Report ───────────────────────────────────────────
    print("\n" + "─" * 50)
    print("STEP 7: Generating Charts & Report")
    img_avp  = plot_actual_vs_predicted(trained, X_test, y_test)
    img_res  = plot_residuals(trained, X_test, y_test)
    img_fi   = plot_feature_importance(trained, feature_cols)
    img_comp = plot_model_comparison(metrics_df)
    save_metrics_csv(metrics_df)

    generate_html_report(
        metrics_df    = metrics_df,
        img_paths     = {"comparison": img_comp, "actual_vs_pred": img_avp,
                         "residuals": img_res, "feature_imp": img_fi},
        best_model    = best_name,
        train_samples = len(X_train),
        test_samples  = len(X_test),
        feature_count = len(feature_cols),
    )

    # ── STEP 8: Forecast ──────────────────────────────────────────────────
    print("\n" + "─" * 50)
    print("STEP 8: Generating Future Forecast")
    from src.predict import batch_forecast, save_forecast
    forecast_df = batch_forecast(best_pipeline, df, feature_cols,
                                  forecast_days=30, top_stores=10)
    if not forecast_df.empty:
        save_forecast(forecast_df)
        print(f"   📅 Forecast rows: {len(forecast_df):,}")

    # ── Summary ───────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    print("\n" + "=" * 65)
    print(f"  ✅ Pipeline Complete in {elapsed:.1f}s")
    print(f"  🏆 Best Model:   {best_name}")
    best_row = metrics_df[metrics_df["Model"] == best_name].iloc[0]
    print(f"  📊 RMSE:         {best_row['RMSE']:,.2f}")
    print(f"  📊 MAE:          {best_row['MAE']:,.2f}")
    print(f"  📊 R²:           {best_row['R2']:.4f}")
    print(f"  📊 MAPE:         {best_row['MAPE']:.2f}%")
    print(f"  📁 Models saved: {MODELS_DIR}")
    print(f"  📁 Reports:      {REPORTS_DIR}")
    print("=" * 65)
    print("\n🚀 Launch the dashboard with:")
    print("   streamlit run app.py")
    print()


if __name__ == "__main__":
    main()
