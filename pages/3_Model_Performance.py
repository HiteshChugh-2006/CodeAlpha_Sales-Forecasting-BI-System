"""
pages/3_Model_Performance.py — ML Model Performance Dashboard
"""

import sys
import json
import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path
import streamlit as st
import joblib

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
from src.styles import PREMIUM_CSS, PLOTLY_LAYOUT, PALETTE
sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="Model Performance", page_icon="🤖", layout="wide")

st.markdown(PREMIUM_CSS, unsafe_allow_html=True)


# Dynamic colors — assign to whatever models exist
COLOR_POOL = ["#4CC9F0", "#4361EE", "#F72585", "#7209B7", "#06d6a0", "#ffd166"]

with st.sidebar:
    st.markdown("""<div style="text-align:center;padding:12px 0;">
    <div style="font-size:2rem;">🤖</div>
    <div style="font-size:1rem;font-weight:700;color:#4CC9F0;">Model Performance</div>
    </div><hr style="border-color:#1e2130;">""", unsafe_allow_html=True)
    st.page_link("app.py",                       label="🏠 Home")
    st.page_link("pages/1_Forecast.py",          label="🔮 Sales Forecast")
    st.page_link("pages/2_Analytics.py",         label="📊 Analytics")
    st.page_link("pages/3_Model_Performance.py", label="🤖 Model Performance")
    st.page_link("pages/4_Business_Insights.py", label="💡 Business Insights")
    st.page_link("pages/5_About_Project.py",     label="ℹ️ About")


@st.cache_data(show_spinner=False)
def load_metrics():
    path = ROOT / "reports" / "model_metrics.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_meta():
    path = ROOT / "models" / "model_metadata.json"
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


st.markdown('<p class="gradient-title">🤖 Model Performance</p>', unsafe_allow_html=True)
st.markdown("Comprehensive ML model comparison — RMSE, MAE, R², MAPE, and visual diagnostics.")
st.markdown("---")

metrics_df = load_metrics()
meta       = load_meta()

if metrics_df is None:
    st.warning("No model metrics found. Please run `python main.py` first.")
    st.stop()

best_model = meta.get("best_model", metrics_df.iloc[0]["Model"])

# ── Model Cards ───────────────────────────────────────────────────────────────
st.markdown("### 📋 Model Summary Cards")

# Show ALL models from metrics_df (dynamic — works for Ridge, LR, RF, XGB, LGBM, or any future model)
all_models = metrics_df["Model"].tolist()
COLORS     = {m: COLOR_POOL[i % len(COLOR_POOL)] for i, m in enumerate(all_models)}

n_models = len(all_models)
cols = st.columns(n_models)

for i, mname in enumerate(all_models):
    row = metrics_df[metrics_df["Model"] == mname]
    if row.empty:
        continue
    row = row.iloc[0]
    is_best = mname == best_model
    card_class = "model-card best-card" if is_best else "model-card"
    model_color = COLORS.get(mname, "#4CC9F0")
    with cols[i]:
        st.markdown(f"""
        <div class="{card_class}">
            <div style="font-size:0.75rem;color:#666;text-transform:uppercase;letter-spacing:1px;">{
                '🏆 Best Model' if is_best else 'Model'}</div>
            <div style="font-size:1.2rem;font-weight:700;color:{model_color};margin:4px 0;">{mname}</div>
            <hr style="border-color:#1e2130;margin:8px 0;">
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;">
                <div><div style="color:#666;font-size:0.7rem;">RMSE</div>
                     <div style="font-size:1.1rem;font-weight:700;color:#F72585;">{row['RMSE']:,.0f}</div></div>
                <div><div style="color:#666;font-size:0.7rem;">MAE</div>
                     <div style="font-size:1.1rem;font-weight:700;color:#7209B7;">{row['MAE']:,.0f}</div></div>
                <div><div style="color:#666;font-size:0.7rem;">R²</div>
                     <div style="font-size:1.1rem;font-weight:700;color:#4361EE;">{row['R2']:.4f}</div></div>
                <div><div style="color:#666;font-size:0.7rem;">MAPE</div>
                     <div style="font-size:1.1rem;font-weight:700;color:#4CC9F0;">{row['MAPE']:.2f}%</div></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("---")

# ── Comparison Charts ─────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Model Comparison", "📈 Actual vs Predicted", "🔎 Residuals", "⭐ Feature Importance"
])

with tab1:
    st.markdown("#### Model Comparison — All Metrics")
    col_c1, col_c2 = st.columns(2)

    with col_c1:
        fig = go.Figure()
        for metric, color in [("RMSE","#F72585"),("MAE","#7209B7"),("MAPE","#4CC9F0")]:
            fig.add_trace(go.Bar(
                name=metric,
                x=metrics_df["Model"],
                y=metrics_df[metric],
                marker_color=color,
                text=metrics_df[metric].apply(lambda x: f"{x:,.1f}"),
                textposition="auto",
            ))
        fig.update_layout(**PLOTLY_LAYOUT, height=360, barmode="group",
                          yaxis_tickformat=",.0f",
                          legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig, use_container_width=True)

    with col_c2:
        # R² comparison
        fig2 = go.Figure(go.Bar(
            x=metrics_df["Model"],
            y=metrics_df["R2"],
            marker=dict(
                color=metrics_df["R2"],
                colorscale=[[0,"#1a1d2e"],[0.5,"#7209B7"],[1,"#4CC9F0"]],
                showscale=False,
            ),
            text=metrics_df["R2"].apply(lambda x: f"{x:.4f}"),
            textposition="auto",
        ))
        # Build layout without duplicate yaxis key
        r2_layout = {k: v for k, v in PLOTLY_LAYOUT.items() if k != "yaxis"}
        r2_layout["yaxis"] = dict(gridcolor="#1e2130", zerolinecolor="#1e2130",
                                   range=[0, 1.05], title="R² Score")
        fig2.update_layout(**r2_layout, height=360, showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    # Radar chart
    st.markdown("#### Radar Comparison (Normalized Metrics)")
    categories = ["RMSE↓","MAE↓","MAPE↓","R²↑"]
    fig3 = go.Figure()
    for _, row in metrics_df.iterrows():
        # Normalize (lower RMSE/MAE/MAPE = better; higher R2 = better)
        max_rmse = metrics_df["RMSE"].max()
        max_mae  = metrics_df["MAE"].max()
        max_mape = metrics_df["MAPE"].max()
        vals = [
            1 - row["RMSE"] / max_rmse,
            1 - row["MAE"]  / max_mae,
            1 - row["MAPE"] / max_mape,
            row["R2"],
        ]
        vals += [vals[0]]  # close polygon
        model_color = COLORS.get(row["Model"], "#888888")
        # Convert #RRGGBB hex to rgba(..., 0.1)
        r_ch = int(model_color[1:3], 16)
        g_ch = int(model_color[3:5], 16)
        b_ch = int(model_color[5:7], 16)
        fill_color = f"rgba({r_ch},{g_ch},{b_ch},0.12)"
        fig3.add_trace(go.Scatterpolar(
            r=vals, theta=categories + [categories[0]],
            fill="toself", name=row["Model"],
            line=dict(color=model_color),
            fillcolor=fill_color,
        ))
    fig3.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        polar=dict(
            bgcolor="rgba(20,23,32,0.8)",
            radialaxis=dict(visible=True, range=[0,1], gridcolor="#1e2130",
                            tickfont=dict(color="#666")),
            angularaxis=dict(gridcolor="#1e2130"),
        ),
        font=dict(family="Inter", color="#e0e0e0"),
        height=380, showlegend=True,
        legend=dict(orientation="h", y=-0.1),
        margin=dict(l=40, r=40, t=40, b=40),
    )
    st.plotly_chart(fig3, use_container_width=True)


with tab2:
    # ── Try to render live interactive Plotly chart ──────────────────────
    @st.cache_data(show_spinner=False)
    def get_avp_data():
        """Load test set predictions saved by the adaptive pipeline."""
        try:
            pred_path = ROOT / "reports" / "test_predictions.csv"
            meta_path = ROOT / "models"  / "model_metadata.json"
            if not pred_path.exists():
                return None
            df = pd.read_csv(pred_path)
            with open(meta_path) as f:
                m = json.load(f)
            target_col = m.get("target_col", "Sales")
            if target_col not in df.columns or "_predicted" not in df.columns:
                return None
            y_true = df[target_col].values
            y_pred = np.clip(df["_predicted"].values, 0, None)
            # Sample up to 800 points for smooth rendering
            idx = np.linspace(0, len(y_true)-1, min(800, len(y_true)), dtype=int)
            return y_true[idx], y_pred[idx], target_col
        except Exception as e:
            return None

    avp = get_avp_data()
    if avp is not None:
        y_true_s, y_pred_s, _tc = avp
        fig_avp = go.Figure()
        fig_avp.add_trace(go.Scatter(
            y=y_true_s, mode="lines",
            name="Actual",
            line=dict(color="#4CC9F0", width=2),
        ))
        fig_avp.add_trace(go.Scatter(
            y=y_pred_s, mode="lines",
            name="Predicted",
            line=dict(color="#F72585", width=2, dash="dash"),
        ))
        fig_avp.update_layout(
            **PLOTLY_LAYOUT,
            height=400,
            title=f"Actual vs Predicted — {best_model}",
            xaxis_title="Sample Index",
            yaxis_title="Sales (€)",
            yaxis_tickformat=",.0f",
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
        )
        st.plotly_chart(fig_avp, use_container_width=True)

        # Scatter: actual vs predicted
        st.markdown("#### Predicted vs Actual Scatter")
        fig_scatter = go.Figure()
        fig_scatter.add_trace(go.Scatter(
            x=y_true_s, y=y_pred_s,
            mode="markers",
            marker=dict(color="#7209B7", opacity=0.4, size=5),
            name="Data points",
        ))
        # Perfect prediction line
        mn, mx = float(min(y_true_s.min(), y_pred_s.min())), float(max(y_true_s.max(), y_pred_s.max()))
        fig_scatter.add_trace(go.Scatter(
            x=[mn, mx], y=[mn, mx],
            mode="lines",
            line=dict(color="#F72585", width=2, dash="dot"),
            name="Perfect prediction",
        ))
        fig_scatter.update_layout(
            **PLOTLY_LAYOUT,
            height=380,
            title="Predicted vs Actual (closer to diagonal = better)",
            xaxis_title="Actual Sales",
            yaxis_title="Predicted Sales",
            xaxis_tickformat=",.0f",
            yaxis_tickformat=",.0f",
        )
        st.plotly_chart(fig_scatter, use_container_width=True)
    else:
        # Fallback to static image
        img_path = ROOT / "reports" / "actual_vs_predicted.png"
        if img_path.exists():
            st.image(str(img_path), caption="Actual vs Predicted Sales", use_container_width=True)
        else:
            st.info("Run `python main.py` to generate this chart.")

    # Metrics table
    st.markdown("#### Detailed Metrics Table")
    display_df = metrics_df.copy()
    display_df["RMSE"] = display_df["RMSE"].apply(lambda x: f"{x:,.2f}")
    display_df["MAE"]  = display_df["MAE"].apply(lambda x: f"{x:,.2f}")
    display_df["R2"]   = display_df["R2"].apply(lambda x: f"{x:.4f}")
    display_df["MAPE"] = display_df["MAPE"].apply(lambda x: f"{x:.2f}%")
    st.dataframe(display_df, use_container_width=True, hide_index=True)


with tab3:
    avp3 = get_avp_data()
    if avp3 is not None:
        y_true_r, y_pred_r, _tc3 = avp3
        residuals = y_true_r - y_pred_r

        col_r1, col_r2 = st.columns(2)
        with col_r1:
            st.markdown("#### Residuals vs Predicted")
            fig_r1 = go.Figure()
            fig_r1.add_trace(go.Scatter(
                x=y_pred_r, y=residuals,
                mode="markers",
                marker=dict(color="#4CC9F0", opacity=0.35, size=4),
                name="Residuals",
            ))
            fig_r1.add_hline(y=0, line_dash="dot",
                             line_color="#F72585", line_width=2)
            fig_r1.update_layout(
                **PLOTLY_LAYOUT,
                height=360,
                xaxis_title="Predicted Sales",
                yaxis_title="Residual (Actual − Predicted)",
                xaxis_tickformat=",.0f",
                yaxis_tickformat=",.0f",
                showlegend=False,
            )
            st.plotly_chart(fig_r1, use_container_width=True)

        with col_r2:
            st.markdown("#### Residual Distribution")
            fig_r2 = go.Figure()
            fig_r2.add_trace(go.Histogram(
                x=residuals, nbinsx=50,
                marker=dict(color="#7209B7", opacity=0.8,
                            line=dict(color="#0e1117", width=0.5)),
                name="Residuals",
            ))
            fig_r2.add_vline(x=0, line_dash="dot",
                             line_color="#F72585", line_width=2)
            fig_r2.update_layout(
                **PLOTLY_LAYOUT,
                height=360,
                xaxis_title="Residual Value",
                yaxis_title="Frequency",
                xaxis_tickformat=",.0f",
                showlegend=False,
            )
            st.plotly_chart(fig_r2, use_container_width=True)

        # Summary stats
        st.markdown("#### Residual Statistics")
        rs1, rs2, rs3, rs4 = st.columns(4)
        with rs1: st.metric("Mean Residual", f"{residuals.mean():,.1f}")
        with rs2: st.metric("Std Residual",  f"{residuals.std():,.1f}")
        with rs3: st.metric("Max Overpredict", f"{residuals.min():,.0f}")
        with rs4: st.metric("Max Underpredict", f"{residuals.max():,.0f}")
    else:
        img_path = ROOT / "reports" / "residual_analysis.png"
        if img_path.exists():
            st.image(str(img_path), caption="Residual Analysis", use_container_width=True)
        else:
            st.info("Run `python main.py` to generate this chart.")

    st.markdown("""
    **Interpreting Residuals:**
    - **Residuals vs Predicted**: Points scattered randomly around 0 → good fit
    - **Residual Distribution**: Should be roughly normal, centered near 0
    - Systematic patterns or wide tails suggest model bias or missing features
    """)


with tab4:
    @st.cache_data(show_spinner=False)
    def get_feature_importance():
        """Load feature importances from the best model (adaptive pipeline)."""
        try:
            meta_path  = ROOT / "models" / "model_metadata.json"
            model_path = ROOT / "models" / "best_model.pkl"
            if not meta_path.exists() or not model_path.exists():
                return None, []
            with open(meta_path) as f:
                m = json.load(f)
            feat_cols = m.get("feature_cols", m.get("feature_columns", []))
            model = joblib.load(model_path)
            # Direct model (not pipeline)
            if hasattr(model, "feature_importances_"):
                imps = model.feature_importances_
            elif hasattr(model, "coef_"):
                imps = np.abs(model.coef_)
            else:
                # Try pipeline
                inner = getattr(model, "named_steps", {}).get("model", model)
                if hasattr(inner, "feature_importances_"):
                    imps = inner.feature_importances_
                elif hasattr(inner, "coef_"):
                    imps = np.abs(inner.coef_)
                else:
                    return None, feat_cols
            if len(imps) != len(feat_cols):
                feat_cols = feat_cols[:len(imps)]
            return imps, feat_cols
        except Exception:
            return None, []

    imps, feat_cols = get_feature_importance()

    if imps is not None and len(imps) > 0:
        TOP_N = 25
        feat_imp_df = pd.DataFrame({"Feature": feat_cols, "Importance": imps})
        feat_imp_df = feat_imp_df.nlargest(TOP_N, "Importance").sort_values("Importance")

        # Color gradient
        norm = (feat_imp_df["Importance"] - feat_imp_df["Importance"].min())
        norm = norm / norm.max() if norm.max() > 0 else norm
        colors = [f"rgba({int(76+171*v)},{int(201-130*v)},{int(240-183*v)},0.9)"
                  for v in norm]

        fig_fi = go.Figure(go.Bar(
            x=feat_imp_df["Importance"],
            y=feat_imp_df["Feature"],
            orientation="h",
            marker=dict(color=colors, line=dict(color="#0e1117", width=0.5)),
            text=feat_imp_df["Importance"].apply(lambda x: f"{x:.4f}"),
            textposition="auto",
            textfont=dict(size=10),
        ))
        fig_fi.update_layout(
            **PLOTLY_LAYOUT,
            height=max(400, TOP_N * 24),
            title=f"Top {TOP_N} Feature Importances — {best_model}",
            xaxis_title="Importance Score",
            showlegend=False,
        )
        st.plotly_chart(fig_fi, use_container_width=True)

        # Cumulative importance curve
        st.markdown("#### Cumulative Feature Importance")
        all_imp = pd.DataFrame({"Feature": feat_cols, "Importance": imps})
        all_imp = all_imp.sort_values("Importance", ascending=False).reset_index(drop=True)
        all_imp["Cumulative"] = all_imp["Importance"].cumsum() / all_imp["Importance"].sum() * 100
        fig_cum = go.Figure()
        fig_cum.add_trace(go.Scatter(
            x=list(range(1, len(all_imp)+1)),
            y=all_imp["Cumulative"],
            mode="lines+markers",
            line=dict(color="#4CC9F0", width=2.5),
            marker=dict(size=4),
            fill="tozeroy",
            fillcolor="rgba(76,201,240,0.08)",
        ))
        fig_cum.add_hline(y=80, line_dash="dot", line_color="#F72585",
                          annotation_text="80% threshold", annotation_font_color="#F72585")
        fig_cum.update_layout(
            **PLOTLY_LAYOUT,
            height=300,
            xaxis_title="Number of Features",
            yaxis_title="Cumulative Importance (%)",
            showlegend=False,
        )
        st.plotly_chart(fig_cum, use_container_width=True)
    else:
        img_path = ROOT / "reports" / "feature_importance.png"
        if img_path.exists():
            st.image(str(img_path), caption="Feature Importance", use_container_width=True)
        else:
            st.info("Run `python main.py` to generate this chart.")

    if meta and "feature_cols" in meta:
        fc_key = "feature_cols"
    elif meta and "feature_columns" in meta:
        fc_key = "feature_columns"
    else:
        fc_key = None
    if fc_key:
        st.markdown("#### All Feature Columns Used by Model")
        feat_df = pd.DataFrame({"Feature": meta[fc_key],
                                 "Index": range(len(meta[fc_key]))})
        with st.expander(f"View all {len(meta[fc_key])} features"):
            st.dataframe(feat_df, use_container_width=True, hide_index=True)

# ── Download Report ───────────────────────────────────────────────────────────
st.markdown("---")
report_path = ROOT / "reports" / "executive_report.html"
if report_path.exists():
    with open(report_path, "rb") as f:
        st.download_button("📄 Download Full Executive Report (HTML)",
                           data=f.read(), file_name="executive_report.html",
                           mime="text/html", use_container_width=False)
