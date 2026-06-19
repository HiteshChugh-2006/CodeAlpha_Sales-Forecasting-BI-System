"""
pages/4_Business_Insights.py - Business Intelligence & Insights
Schema-agnostic: reads schema.json, works with any sales dataset.
"""

import sys
import json
import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path
import streamlit as st

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
from src.styles import PREMIUM_CSS, PLOTLY_LAYOUT, PALETTE
sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="Business Insights", page_icon="💡", layout="wide")

st.markdown(PREMIUM_CSS, unsafe_allow_html=True)

MONTH_NAMES = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
DAY_NAMES   = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]

with st.sidebar:
    st.markdown("""<div style="text-align:center;padding:12px 0;">
    <div style="font-size:2rem;">💡</div>
    <div style="font-size:1rem;font-weight:700;color:#4CC9F0;">Business Insights</div>
    </div><hr style="border-color:#1e2130;">""", unsafe_allow_html=True)
    st.page_link("app.py",                       label="🏠 Home")
    st.page_link("pages/0_Data_Management.py",   label="📂 Data Management")
    st.page_link("pages/1_Forecast.py",          label="🔮 Sales Forecast")
    st.page_link("pages/2_Analytics.py",         label="📊 Analytics")
    st.page_link("pages/3_Model_Performance.py", label="🤖 Model Performance")
    st.page_link("pages/4_Business_Insights.py", label="💡 Business Insights")
    st.page_link("pages/5_About_Project.py",     label="ℹ️ About")


# ── Data Loading ──────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_all_data():
    schema_p = ROOT / "dataset" / "schema.json"
    proc_p   = ROOT / "dataset" / "processed_data.csv"
    raw_p    = ROOT / "dataset" / "raw_data.csv"
    fc_p     = ROOT / "reports" / "forecast.csv"
    meta_p   = ROOT / "models"  / "model_metadata.json"

    schema = json.loads(schema_p.read_text(encoding="utf-8")) if schema_p.exists() else {}
    meta   = json.loads(meta_p.read_text(encoding="utf-8"))   if meta_p.exists()   else {}

    # Load historical data
    src = proc_p if proc_p.exists() else (raw_p if raw_p.exists() else None)
    df  = pd.read_csv(src, low_memory=False) if src else None

    # Load forecast
    fc_df = pd.read_csv(fc_p) if fc_p.exists() else None

    # Parse columns
    date_col   = schema.get("date_col",   "Date")
    target_col = schema.get("target_col", "Sales")

    if df is not None:
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        if target_col in df.columns:
            df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
            df = df[df[target_col] > 0].copy()
        # Enrich with time columns
        if date_col in df.columns:
            df["_year"]  = df[date_col].dt.year
            df["_month"] = df[date_col].dt.month
            df["_dow"]   = df[date_col].dt.dayofweek
            df["_q"]     = "Q" + df[date_col].dt.quarter.astype(str)

    if fc_df is not None and date_col in fc_df.columns:
        fc_df[date_col] = pd.to_datetime(fc_df[date_col], errors="coerce")

    return schema, meta, df, fc_df


schema, meta, df, forecast_df = load_all_data()

target_col  = schema.get("target_col",  "Sales")
date_col    = schema.get("date_col",    "Date")
entity_cols = schema.get("entity_cols", [])
best_model  = meta.get("best_model",    "")

# ── Page header ───────────────────────────────────────────────────────────────
st.markdown('<p class="gradient-title">💡 Business Insights</p>', unsafe_allow_html=True)
st.markdown(f"Revenue intelligence, growth analytics, seasonal patterns and AI-driven recommendations for **{target_col}**.")
st.markdown("---")

if df is None:
    st.warning("No dataset found. Go to **📂 Data Management** to upload your data and train models.")
    st.stop()

if target_col not in df.columns:
    st.error(f"Target column `{target_col}` not found in data. Please retrain in **📂 Data Management**.")
    st.stop()


# ── Compute key business metrics ──────────────────────────────────────────────
total_val  = df[target_col].sum()
avg_val    = df[target_col].mean()
n_records  = len(df)

# YoY growth (requires date)
yoy_growth = None
if "_year" in df.columns:
    yearly = df.groupby("_year")[target_col].sum()
    if len(yearly) >= 2:
        yrs = sorted(yearly.index)
        yoy_growth = (yearly[yrs[-1]] - yearly[yrs[-2]]) / (yearly[yrs[-2]] + 1e-9) * 100

# Best / worst month
best_month_name  = "—"
worst_month_name = "—"
if "_month" in df.columns:
    monthly_avg = df.groupby("_month")[target_col].mean()
    best_month_name  = MONTH_NAMES[int(monthly_avg.idxmax()) - 1]
    worst_month_name = MONTH_NAMES[int(monthly_avg.idxmin()) - 1]

# Best day of week
best_dow_name = "—"
if "_dow" in df.columns:
    dow_avg = df.groupby("_dow")[target_col].mean()
    best_dow_name = DAY_NAMES[int(dow_avg.idxmax())]

# Top entity
top_entity_label = "—"
top_entity_val   = 0.0
first_ent = entity_cols[0] if entity_cols else None
if first_ent and first_ent in df.columns:
    ent_totals = df.groupby(first_ent)[target_col].sum()
    top_entity_label = str(ent_totals.idxmax())
    top_entity_val   = float(ent_totals.max())

# Forecast total
fc_total = None
fc_col   = "ForecastedSales"
if forecast_df is not None and fc_col in forecast_df.columns:
    fc_total = forecast_df[fc_col].sum()
elif forecast_df is not None:
    num_cols = forecast_df.select_dtypes(include=[np.number]).columns.tolist()
    if num_cols:
        fc_col   = num_cols[0]
        fc_total = forecast_df[fc_col].sum()


# ── KPI Row ───────────────────────────────────────────────────────────────────
st.markdown("### 📊 Business KPI Overview")
k1, k2, k3, k4, k5 = st.columns(5)

with k1:
    st.metric(f"💰 Total {target_col}",
              f"{total_val:,.0f}",
              delta=f"{yoy_growth:+.1f}% YoY" if yoy_growth is not None else None)
with k2:
    st.metric("📅 Best Month", best_month_name)
with k3:
    st.metric("📅 Best Day", best_dow_name)
with k4:
    lbl = first_ent if first_ent else "Top Entity"
    st.metric(f"🏆 Top {lbl}", top_entity_label)
with k5:
    if fc_total is not None:
        st.metric("🔮 30-Day Forecast", f"{fc_total:,.0f}")
    else:
        st.metric("📋 Records", f"{n_records:,}")

st.markdown("---")

# ── Insight Cards ─────────────────────────────────────────────────────────────
st.markdown("### 🔍 Key Business Insights")
col_i1, col_i2, col_i3 = st.columns(3)

with col_i1:
    growth_val  = f"{yoy_growth:+.1f}%" if yoy_growth is not None else "N/A"
    growth_text = ("Strong upward trend — business is scaling." if (yoy_growth or 0) > 5
                   else "Moderate growth — explore new markets." if (yoy_growth or 0) > 0
                   else "Revenue stable or declining — review strategy." if yoy_growth is not None
                   else "Train models to see year-over-year trends.")
    st.markdown(f"""
    <div class="insight-card">
        <div class="insight-title">📈 Revenue Growth</div>
        <div class="insight-val">{growth_val}</div>
        <div class="insight-body">{growth_text}</div>
    </div>
    """, unsafe_allow_html=True)

with col_i2:
    best_pct = ""
    if "_month" in df.columns:
        monthly_avg = df.groupby("_month")[target_col].mean()
        overall_avg = df[target_col].mean()
        best_pct_val = (monthly_avg.max() - overall_avg) / (overall_avg + 1e-9) * 100
        best_pct = f"{best_pct_val:+.1f}% vs avg"
    st.markdown(f"""
    <div class="insight-card">
        <div class="insight-title">🌿 Peak Season</div>
        <div class="insight-val">{best_month_name}</div>
        <div class="insight-body">Best performing month ({best_pct}).
        Increase inventory, staffing, and marketing spend during this period.</div>
    </div>
    """, unsafe_allow_html=True)

with col_i3:
    ent_text = f"Top {first_ent}" if first_ent else "Top Entity"
    ent_body = (f"Generates {top_entity_val:,.0f} total {target_col}. Study its patterns to replicate success."
                if top_entity_label != "—"
                else "Add entity grouping columns in Data Management to see top performer insights.")
    st.markdown(f"""
    <div class="insight-card">
        <div class="insight-title">🏆 {ent_text}</div>
        <div class="insight-val">{top_entity_label}</div>
        <div class="insight-body">{ent_body}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ── Analysis Tabs ─────────────────────────────────────────────────────────────
st.markdown("### 📈 Growth Analysis")
tab1, tab2, tab3, tab4 = st.tabs(["Annual Growth","Seasonal Patterns","Entity Analysis","Forecast Outlook"])


# ===========================================================================
# TAB 1 — Annual Growth
# ===========================================================================
with tab1:
    if "_year" not in df.columns:
        st.info("No date column available for annual analysis.")
    else:
        col_g1, col_g2 = st.columns(2)
        annual = df.groupby("_year")[target_col].sum().reset_index()
        annual.columns = ["Year", target_col]
        annual["Growth_pct"] = annual[target_col].pct_change() * 100

        with col_g1:
            fig = go.Figure(go.Bar(
                x=annual["Year"].astype(str), y=annual[target_col],
                marker_color="#4CC9F0",
                text=annual[target_col].apply(lambda x: f"{x:,.0f}"),
                textposition="auto",
            ))
            fig.update_layout(**PLOTLY_LAYOUT, height=320, showlegend=False,
                              title=f"Annual {target_col}", yaxis_tickformat=",.0f")
            st.plotly_chart(fig, use_container_width=True)

        with col_g2:
            if len(annual) > 1:
                fig2 = go.Figure(go.Scatter(
                    x=annual["Year"].astype(str),
                    y=annual["Growth_pct"].fillna(0),
                    mode="lines+markers+text",
                    line=dict(color="#F72585", width=2.5),
                    marker=dict(size=10, color="#F72585"),
                    text=annual["Growth_pct"].fillna(0).apply(lambda x: f"{x:+.1f}%"),
                    textposition="top center",
                    fill="tozeroy", fillcolor="rgba(247,37,133,0.07)",
                ))
                fig2.add_hline(y=0, line_dash="dot", line_color="#888")
                fig2.update_layout(**PLOTLY_LAYOUT, height=320,
                                   title="YoY Growth Rate (%)", yaxis_title="Growth %")
                st.plotly_chart(fig2, use_container_width=True)
            else:
                st.info("Need at least 2 years of data for YoY comparison.")

        # Quarterly breakdown
        if "_q" in df.columns:
            qtr = df.groupby(["_year","_q"])[target_col].sum().reset_index()
            fig3 = go.Figure()
            for i, q in enumerate(["Q1","Q2","Q3","Q4"]):
                sub = qtr[qtr["_q"] == q]
                if not sub.empty:
                    fig3.add_trace(go.Bar(
                        x=sub["_year"].astype(str), y=sub[target_col],
                        name=q, marker_color=PALETTE[i],
                    ))
            fig3.update_layout(**PLOTLY_LAYOUT, height=280, barmode="group",
                               title=f"Quarterly {target_col} by Year",
                               yaxis_tickformat=",.0f",
                               legend=dict(orientation="h", y=1.1))
            st.plotly_chart(fig3, use_container_width=True)


# ===========================================================================
# TAB 2 — Seasonal Patterns
# ===========================================================================
with tab2:
    col_s1, col_s2 = st.columns(2)

    with col_s1:
        if "_month" in df.columns:
            month_avg = df.groupby("_month")[target_col].mean().reset_index()
            month_avg["MonthName"] = month_avg["_month"].apply(lambda x: MONTH_NAMES[x-1])
            fig4 = go.Figure(go.Scatter(
                x=month_avg["MonthName"], y=month_avg[target_col],
                mode="lines+markers",
                line=dict(color="#4CC9F0", width=2.5),
                marker=dict(size=8, color="#F72585"),
                fill="tozeroy", fillcolor="rgba(76,201,240,0.08)",
            ))
            fig4.update_layout(**PLOTLY_LAYOUT, height=300,
                               title=f"Avg {target_col} by Month", yaxis_tickformat=",.0f")
            st.plotly_chart(fig4, use_container_width=True)

    with col_s2:
        if "_dow" in df.columns:
            dow_avg = df.groupby("_dow")[target_col].mean().reset_index()
            dow_avg["DayName"] = dow_avg["_dow"].apply(lambda x: DAY_NAMES[x])
            fig5 = go.Figure(go.Bar(
                x=dow_avg["DayName"], y=dow_avg[target_col],
                marker=dict(color=PALETTE[:7]),
                text=dow_avg[target_col].apply(lambda x: f"{x:,.0f}"),
                textposition="auto",
            ))
            fig5.update_layout(**PLOTLY_LAYOUT, height=300, showlegend=False,
                               title=f"Avg {target_col} by Day of Week",
                               yaxis_tickformat=",.0f")
            st.plotly_chart(fig5, use_container_width=True)

    # Heatmap: Day × Month
    if "_dow" in df.columns and "_month" in df.columns:
        pivot = df.groupby(["_dow","_month"])[target_col].mean().unstack(fill_value=0)
        pivot.index   = [DAY_NAMES[i] for i in pivot.index]
        pivot.columns = [MONTH_NAMES[m-1] for m in pivot.columns]
        fig6 = go.Figure(go.Heatmap(
            z=pivot.values, x=pivot.columns.tolist(), y=pivot.index.tolist(),
            colorscale=[[0,"#141720"],[0.5,"#7209B7"],[1,"#F72585"]],
            text=[[f"{v:,.0f}" for v in row] for row in pivot.values],
            texttemplate="%{text}", textfont=dict(size=9),
        ))
        fig6.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter", color="#e0e0e0"),
            height=310, title=f"{target_col} Heatmap: Day x Month",
            margin=dict(l=80, r=20, t=50, b=20),
        )
        st.plotly_chart(fig6, use_container_width=True)


# ===========================================================================
# TAB 3 — Entity Analysis
# ===========================================================================
with tab3:
    if not entity_cols:
        st.info("No entity columns defined. Go to **📂 Data Management → Define Schema** to add grouping dimensions.")
    else:
        chosen_ent = st.selectbox("Analyse by:", entity_cols, key="bi_ent")

        if chosen_ent not in df.columns:
            st.warning(f"Column `{chosen_ent}` not found in processed data.")
        else:
            ent_g = (df.groupby(chosen_ent)[target_col]
                     .agg(Total="sum", Average="mean", Count="count")
                     .reset_index()
                     .sort_values("Total", ascending=False))

            # Top 20 bar
            top20 = ent_g.head(20).sort_values("Total")
            colors = [f"rgba(76,201,240,{0.4 + 0.6*i/max(len(top20)-1,1):.2f})"
                      for i in range(len(top20))]
            fig_e = go.Figure(go.Bar(
                y=top20[chosen_ent].astype(str),
                x=top20["Total"],
                orientation="h",
                marker=dict(color=colors),
                text=top20["Total"].apply(lambda x: f"{x:,.0f}"),
                textposition="auto",
            ))
            fig_e.update_layout(**PLOTLY_LAYOUT, height=max(300, len(top20)*28+60),
                                title=f"Top 20 {chosen_ent} by Total {target_col}",
                                xaxis_tickformat=",.0f", showlegend=False)
            st.plotly_chart(fig_e, use_container_width=True)

            # Time trend for top 6 entities
            if date_col in df.columns:
                top6 = ent_g.head(6)[chosen_ent].tolist()
                df_t6 = df[df[chosen_ent].isin(top6)]
                ts_e  = df_t6.groupby([date_col, chosen_ent])[target_col].sum().reset_index()
                fig_ts = go.Figure()
                for i, ent in enumerate(top6):
                    sub = ts_e[ts_e[chosen_ent] == ent].sort_values(date_col)
                    fig_ts.add_trace(go.Scatter(
                        x=sub[date_col], y=sub[target_col],
                        mode="lines", name=str(ent),
                        line=dict(color=PALETTE[i % len(PALETTE)], width=2),
                    ))
                fig_ts.update_layout(**PLOTLY_LAYOUT, height=340,
                                     title=f"Top 6 {chosen_ent} — {target_col} Over Time",
                                     yaxis_tickformat=",.0f",
                                     legend=dict(orientation="h", y=1.08, x=0))
                st.plotly_chart(fig_ts, use_container_width=True)

            # Table
            st.markdown(f"#### All {chosen_ent} Summary")
            ent_display = ent_g.copy()
            ent_display["Total"]   = ent_display["Total"].apply(lambda x: f"{x:,.0f}")
            ent_display["Average"] = ent_display["Average"].apply(lambda x: f"{x:,.1f}")
            st.dataframe(ent_display.rename(columns={
                "Total":   f"Total {target_col}",
                "Average": f"Avg {target_col}",
                "Count":   "Records",
            }), use_container_width=True, hide_index=True)


# ===========================================================================
# TAB 4 — Forecast Outlook
# ===========================================================================
with tab4:
    if forecast_df is None or forecast_df.empty:
        st.info("No forecast generated yet. Go to **📂 Data Management → Train Models** to generate a 30-day forecast.")
    elif fc_col not in forecast_df.columns or date_col not in forecast_df.columns:
        st.warning("Forecast data format issue. Please retrain models.")
    else:
        agg_fc = (forecast_df.groupby(date_col)[fc_col]
                  .sum().reset_index().sort_values(date_col))

        # Main forecast line
        ma7 = agg_fc[fc_col].rolling(7, min_periods=1).mean()
        fig9 = go.Figure()
        fig9.add_trace(go.Scatter(
            x=agg_fc[date_col], y=agg_fc[fc_col],
            mode="lines+markers",
            line=dict(color="#F72585", width=2.5),
            fill="tozeroy", fillcolor="rgba(247,37,133,0.08)",
            name=f"Forecast {target_col}",
            marker=dict(size=5),
        ))
        fig9.add_trace(go.Scatter(
            x=agg_fc[date_col], y=ma7,
            mode="lines", name="7-Day Moving Avg",
            line=dict(color="#4CC9F0", width=2, dash="dash"),
        ))
        fig9.update_layout(**PLOTLY_LAYOUT, height=320,
                           title=f"30-Day {target_col} Forecast",
                           yaxis_title=f"Forecasted {target_col}",
                           yaxis_tickformat=",.0f",
                           legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig9, use_container_width=True)

        # Summary KPIs
        fc1, fc2, fc3, fc4 = st.columns(4)
        with fc1: st.metric("Total 30-Day Forecast", f"{forecast_df[fc_col].sum():,.0f}")
        with fc2: st.metric("Daily Average",          f"{agg_fc[fc_col].mean():,.0f}")
        with fc3: st.metric("Peak Day",               str(agg_fc.loc[agg_fc[fc_col].idxmax(), date_col])[:10])
        with fc4: st.metric("Peak Value",             f"{agg_fc[fc_col].max():,.0f}")

        # By entity
        ent_key = "_entity_key"
        if ent_key in forecast_df.columns:
            st.markdown(f"#### Forecast by Entity (Top 20)")
            ent_fc = (forecast_df.groupby(ent_key)[fc_col]
                      .sum().reset_index()
                      .sort_values(fc_col, ascending=False)
                      .head(20))
            ent_fc_sorted = ent_fc.sort_values(fc_col)
            colors_fc = [f"rgba(247,37,133,{0.35 + 0.65*i/max(len(ent_fc_sorted)-1,1):.2f})"
                         for i in range(len(ent_fc_sorted))]
            fig10 = go.Figure(go.Bar(
                x=ent_fc_sorted[fc_col],
                y=ent_fc_sorted[ent_key].astype(str),
                orientation="h",
                marker=dict(color=colors_fc),
                text=ent_fc_sorted[fc_col].apply(lambda x: f"{x:,.0f}"),
                textposition="auto",
            ))
            fig10.update_layout(**PLOTLY_LAYOUT,
                                height=max(300, len(ent_fc_sorted)*26+80),
                                showlegend=False, xaxis_tickformat=",.0f",
                                title=f"Forecasted {target_col} by Entity (30 days)")
            st.plotly_chart(fig10, use_container_width=True)


# ── Strategic Recommendations ─────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 🎯 Strategic Recommendations")

recs = []

# Growth recommendation
if yoy_growth is not None:
    if yoy_growth > 5:
        recs.append(("📈 Scale Operations",
                     f"{target_col} is growing strongly at {yoy_growth:+.1f}% YoY. Consider expanding to new markets or adding capacity in high-performing segments.",
                     "#4CC9F0"))
    elif yoy_growth > 0:
        recs.append(("🎯 Accelerate Growth",
                     f"Revenue growing at {yoy_growth:+.1f}% YoY. Focus on customer acquisition and retention. A/B test pricing and promotional campaigns.",
                     "#7209B7"))
    else:
        recs.append(("⚠️ Address Revenue Decline",
                     f"Revenue declined {yoy_growth:.1f}% YoY. Conduct root-cause analysis. Review entity performance, competitive landscape, and pricing strategy.",
                     "#F72585"))

# Seasonal recommendation
if best_month_name != "—":
    recs.append((f"🌿 Capitalize on {best_month_name}",
                 f"{best_month_name} is consistently the best-performing month. Increase inventory, staffing, and marketing spend. Avoid {worst_month_name} for major launches.",
                 "#4CC9F0"))

# Day-of-week recommendation
if best_dow_name != "—":
    recs.append((f"📅 Optimize {best_dow_name} Performance",
                 f"{best_dow_name} shows the highest average {target_col}. Ensure optimal stock levels and staffing on this day. Consider {best_dow_name}-exclusive offers.",
                 "#7209B7"))

# Entity recommendation
if top_entity_label != "—" and first_ent:
    recs.append((f"🏆 Replicate {first_ent} '{top_entity_label}'",
                 f"Top {first_ent} '{top_entity_label}' generates the highest {target_col}. Analyse its pricing, availability, and customer mix to replicate success elsewhere.",
                 "#4361EE"))

# ML recommendation
if best_model:
    recs.append(("🤖 ML-Powered Planning",
                 f"The {best_model} model is live. Use the 30-day forecast in the Forecast page to drive inventory decisions, staffing plans, and budget allocation.",
                 "#06d6a0"))

recs.append(("📊 Continuous Retraining",
             "As new sales data arrives, retrain models monthly via Data Management → Train Models. Model accuracy improves with more data.",
             "#ffd166"))

for title, body, color in recs:
    st.markdown(f"""
    <div class="rec-card" style="border-left-color:{color};">
        <div style="font-weight:600;color:{color};margin-bottom:6px;">{title}</div>
        <div style="color:#aaa;font-size:0.9rem;line-height:1.6;">{body}</div>
    </div>
    """, unsafe_allow_html=True)
