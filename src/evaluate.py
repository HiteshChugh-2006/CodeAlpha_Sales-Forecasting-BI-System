"""
evaluate.py
-----------
Model evaluation: RMSE, MAE, R², MAPE metrics.
Generates comparison tables, visualizations (Actual vs Predicted,
residuals, feature importance), and HTML/CSV reports.
"""

import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import joblib
from pathlib import Path
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

warnings.filterwarnings("ignore")

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
REPORTS_DIR.mkdir(exist_ok=True)

# ── Colour palette ────────────────────────────────────────────────────────────
PALETTE = {
    "LinearRegression": "#4CC9F0",
    "RandomForest":     "#4361EE",
    "XGBoost":          "#F72585",
    "LightGBM":         "#7209B7",
}
DARK_BG  = "#0E1117"
CARD_BG  = "#1A1D27"


def mape(y_true, y_pred):
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def compute_metrics(y_true, y_pred, model_name: str = "") -> dict:
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    m    = mape(np.array(y_true), np.array(y_pred))
    return {"Model": model_name, "RMSE": rmse, "MAE": mae, "R2": r2, "MAPE": m}


def evaluate_all_models(
    trained_results: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """
    Evaluate all trained models on the test set.
    Returns a DataFrame of metrics.
    """
    print("\n📊 Evaluating models on test set...")
    rows = []
    for name, res in trained_results.items():
        pipe = res["pipeline"]
        y_pred = pipe.predict(X_test)
        y_pred = np.clip(y_pred, 0, None)
        m = compute_metrics(y_test.values, y_pred, model_name=name)
        rows.append(m)
        print(f"   {name:20s} | RMSE={m['RMSE']:>8,.1f} | MAE={m['MAE']:>8,.1f} | "
              f"R²={m['R2']:.4f} | MAPE={m['MAPE']:.2f}%")

    metrics_df = pd.DataFrame(rows).sort_values("RMSE")
    return metrics_df


# ── Plotting helpers ──────────────────────────────────────────────────────────

def _dark_style():
    plt.rcParams.update({
        "figure.facecolor": DARK_BG,
        "axes.facecolor":   CARD_BG,
        "axes.edgecolor":   "#2C2F3F",
        "axes.labelcolor":  "#E0E0E0",
        "xtick.color":      "#9E9E9E",
        "ytick.color":      "#9E9E9E",
        "text.color":       "#E0E0E0",
        "grid.color":       "#2C2F3F",
        "grid.linestyle":   "--",
        "legend.facecolor": CARD_BG,
        "legend.edgecolor": "#2C2F3F",
        "font.family":      "DejaVu Sans",
    })


def plot_actual_vs_predicted(
    trained_results: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_samples: int = 500,
) -> str:
    """Plot Actual vs Predicted for the best model (line chart over time)."""
    _dark_style()
    best_name = min(trained_results, key=lambda k: trained_results[k]["cv_rmse"])
    pipe = trained_results[best_name]["pipeline"]
    idx = np.linspace(0, len(y_test) - 1, min(n_samples, len(y_test)), dtype=int)
    y_true_s = y_test.iloc[idx].values
    y_pred_s = np.clip(pipe.predict(X_test.iloc[idx]), 0, None)

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(y_true_s, label="Actual",    color="#4CC9F0", linewidth=1.5, alpha=0.9)
    ax.plot(y_pred_s, label="Predicted", color="#F72585", linewidth=1.5, alpha=0.8, linestyle="--")
    ax.set_title(f"Actual vs Predicted — {best_name}", fontsize=15, fontweight="bold", pad=12)
    ax.set_xlabel("Sample Index")
    ax.set_ylabel("Sales")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = REPORTS_DIR / "actual_vs_predicted.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_residuals(
    trained_results: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> str:
    """Residual distribution plot for the best model."""
    _dark_style()
    best_name = min(trained_results, key=lambda k: trained_results[k]["cv_rmse"])
    pipe = trained_results[best_name]["pipeline"]
    y_pred = np.clip(pipe.predict(X_test), 0, None)
    residuals = y_test.values - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    # Residual scatter
    axes[0].scatter(y_pred, residuals, alpha=0.3, s=5, color="#4CC9F0")
    axes[0].axhline(0, color="#F72585", linewidth=1.5, linestyle="--")
    axes[0].set_xlabel("Predicted Sales")
    axes[0].set_ylabel("Residuals")
    axes[0].set_title("Residuals vs Predicted", fontweight="bold")
    axes[0].grid(True, alpha=0.3)
    axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    # Residual histogram
    axes[1].hist(residuals, bins=60, color="#7209B7", edgecolor="#0E1117", alpha=0.85)
    axes[1].axvline(0, color="#F72585", linewidth=2, linestyle="--")
    axes[1].set_xlabel("Residual Value")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Residual Distribution", fontweight="bold")
    axes[1].grid(True, alpha=0.3)
    axes[1].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    fig.suptitle(f"Residual Analysis — {best_name}", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = REPORTS_DIR / "residual_analysis.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_feature_importance(
    trained_results: dict,
    feature_cols: list,
    top_n: int = 20,
) -> str:
    """Feature importance for tree-based best model."""
    _dark_style()
    # Prefer XGBoost > LightGBM > RandomForest
    priority = ["XGBoost", "LightGBM", "RandomForest"]
    chosen = None
    for p in priority:
        if p in trained_results:
            chosen = p
            break
    if chosen is None:
        return ""

    pipe = trained_results[chosen]["pipeline"]
    model_step = pipe.named_steps["model"]
    importances = model_step.feature_importances_

    feat_df = pd.DataFrame({"Feature": feature_cols, "Importance": importances})
    feat_df = feat_df.nlargest(top_n, "Importance").sort_values("Importance")

    fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.4)))
    colors = plt.cm.plasma(np.linspace(0.2, 0.9, len(feat_df)))
    bars = ax.barh(feat_df["Feature"], feat_df["Importance"], color=colors, edgecolor="#0E1117")
    ax.set_xlabel("Importance Score")
    ax.set_title(f"Top {top_n} Feature Importances — {chosen}", fontsize=13, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.3)

    for bar, val in zip(bars, feat_df["Importance"]):
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=8, color="#E0E0E0")

    plt.tight_layout()
    path = REPORTS_DIR / "feature_importance.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_model_comparison(metrics_df: pd.DataFrame) -> str:
    """Bar chart comparing models across RMSE, MAE, MAPE."""
    _dark_style()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    metrics_list = [("RMSE", "Root Mean Squared Error"), ("MAE", "Mean Absolute Error"), ("MAPE", "MAPE (%)")]

    for ax, (metric, label) in zip(axes, metrics_list):
        colors = [PALETTE.get(m, "#888") for m in metrics_df["Model"]]
        bars = ax.bar(metrics_df["Model"], metrics_df[metric], color=colors, edgecolor="#0E1117", linewidth=0.8)
        ax.set_title(label, fontweight="bold", fontsize=12)
        ax.set_ylabel(metric)
        ax.tick_params(axis="x", rotation=20)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}" if x >= 10 else f"{x:.2f}"))
        ax.grid(True, axis="y", alpha=0.3)
        best_val = metrics_df[metric].min()
        for bar, row in zip(bars, metrics_df.itertuples()):
            val = getattr(row, metric)
            label_txt = f"{val:,.1f}" if val >= 1 else f"{val:.4f}"
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + best_val * 0.01,
                    label_txt, ha="center", fontsize=9, color="#E0E0E0")

    fig.suptitle("Model Comparison", fontsize=15, fontweight="bold")
    plt.tight_layout()
    path = REPORTS_DIR / "model_comparison.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def save_metrics_csv(metrics_df: pd.DataFrame):
    path = REPORTS_DIR / "model_metrics.csv"
    metrics_df.to_csv(path, index=False)
    print(f"   📄 Metrics saved → {path}")
    return str(path)


def generate_html_report(
    metrics_df: pd.DataFrame,
    img_paths: dict,
    best_model: str,
    train_samples: int,
    test_samples: int,
    feature_count: int,
) -> str:
    """Generate a self-contained HTML executive report."""
    import base64

    def img_tag(path, alt=""):
        p = Path(path)
        if not p.exists():
            return f"<p style='color:#888'>Image not available: {alt}</p>"
        with open(p, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        return f'<img src="data:image/png;base64,{b64}" style="max-width:100%;border-radius:8px;margin:10px 0" alt="{alt}">'

    best_row = metrics_df[metrics_df["Model"] == best_model].iloc[0]

    rows_html = ""
    for _, row in metrics_df.iterrows():
        is_best = row["Model"] == best_model
        style = "background:#1a2040;font-weight:bold;" if is_best else ""
        medal = " 🏆" if is_best else ""
        rows_html += f"""
        <tr style="{style}">
            <td>{row['Model']}{medal}</td>
            <td>{row['RMSE']:,.2f}</td>
            <td>{row['MAE']:,.2f}</td>
            <td>{row['R2']:.4f}</td>
            <td>{row['MAPE']:.2f}%</td>
        </tr>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sales Forecasting — Executive Report</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: #0e1117; color: #e0e0e0; font-family: 'Segoe UI', sans-serif; padding: 40px 60px; }}
  h1 {{ font-size: 2.2rem; background: linear-gradient(90deg,#4cc9f0,#f72585); -webkit-background-clip:text; -webkit-text-fill-color:transparent; margin-bottom: 8px; }}
  h2 {{ font-size: 1.4rem; color:#4CC9F0; margin: 30px 0 12px; }}
  p  {{ color: #bbb; line-height: 1.7; }}
  .kpi-grid {{ display:flex; gap:20px; flex-wrap:wrap; margin:20px 0; }}
  .kpi {{ background:#1a1d27; border:1px solid #2c2f3f; border-radius:12px; padding:20px 28px; min-width:160px; text-align:center; }}
  .kpi .val {{ font-size:2rem; font-weight:700; color:#4CC9F0; }}
  .kpi .lbl {{ font-size:0.85rem; color:#888; margin-top:4px; }}
  table {{ width:100%; border-collapse:collapse; margin:16px 0; }}
  th {{ background:#1a2040; color:#4CC9F0; padding:10px 14px; text-align:left; }}
  td {{ padding:9px 14px; border-bottom:1px solid #1e2130; }}
  tr:hover {{ background:#151823; }}
  .section {{ background:#13161e; border:1px solid #1e2130; border-radius:12px; padding:24px; margin:20px 0; }}
  footer {{ margin-top:40px; color:#555; font-size:0.8rem; text-align:center; }}
</style>
</head>
<body>
<h1>📈 Sales Forecasting &amp; BI — Executive Report</h1>
<p>Generated by the Sales Forecasting System | Machine Learning Pipeline</p>

<div class="kpi-grid">
  <div class="kpi"><div class="val">{best_model}</div><div class="lbl">Best Model</div></div>
  <div class="kpi"><div class="val">{best_row['RMSE']:,.0f}</div><div class="lbl">Best RMSE</div></div>
  <div class="kpi"><div class="val">{best_row['MAE']:,.0f}</div><div class="lbl">Best MAE</div></div>
  <div class="kpi"><div class="val">{best_row['R2']:.4f}</div><div class="lbl">Best R²</div></div>
  <div class="kpi"><div class="val">{best_row['MAPE']:.2f}%</div><div class="lbl">Best MAPE</div></div>
  <div class="kpi"><div class="val">{train_samples:,}</div><div class="lbl">Training Samples</div></div>
  <div class="kpi"><div class="val">{test_samples:,}</div><div class="lbl">Test Samples</div></div>
  <div class="kpi"><div class="val">{feature_count}</div><div class="lbl">Features</div></div>
</div>

<div class="section">
  <h2>Model Comparison</h2>
  <table>
    <tr><th>Model</th><th>RMSE</th><th>MAE</th><th>R²</th><th>MAPE</th></tr>
    {rows_html}
  </table>
</div>

<div class="section">
  <h2>Model Comparison Chart</h2>
  {img_tag(img_paths.get('comparison',''), 'Model Comparison')}
</div>

<div class="section">
  <h2>Actual vs Predicted</h2>
  {img_tag(img_paths.get('actual_vs_pred',''), 'Actual vs Predicted')}
</div>

<div class="section">
  <h2>Residual Analysis</h2>
  {img_tag(img_paths.get('residuals',''), 'Residual Analysis')}
</div>

<div class="section">
  <h2>Feature Importance</h2>
  {img_tag(img_paths.get('feature_imp',''), 'Feature Importance')}
</div>

<footer>Sales Forecasting System © {__import__('datetime').datetime.now().year} — Auto-generated executive report</footer>
</body>
</html>"""

    path = REPORTS_DIR / "executive_report.html"
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"   📄 HTML report saved → {path}")
    return str(path)


if __name__ == "__main__":
    print("Run main.py to evaluate models end-to-end.")
