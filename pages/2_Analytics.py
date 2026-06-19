"""
pages/2_Analytics.py — Exploratory Data Analysis
Schema-agnostic: reads processed_data.csv + schema.json.
Works with any dataset (Rossmann, product-sales, region-sales, etc.)
"""

import sys
import json
import os
import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import streamlit as st

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
from src.styles import PREMIUM_CSS, PLOTLY_LAYOUT, PALETTE
sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="Analytics", page_icon="📊", layout="wide")

st.markdown(PREMIUM_CSS, unsafe_allow_html=True)

PALETTE = ["#4CC9F0","#F72585","#7209B7","#4361EE","#06d6a0",
           "#ffd166","#ef476f","#118ab2","#80b918","#e9c46a"]

with st.sidebar:
    st.markdown("""<div style="text-align:center;padding:12px 0;">
    <div style="font-size:2rem;">📊</div>
    <div style="font-size:1rem;font-weight:700;color:#4CC9F0;">Analytics</div>
    </div><hr style="border-color:#1e2130;">""", unsafe_allow_html=True)
    st.page_link("app.py",                       label="🏠 Home")
    st.page_link("pages/0_Data_Management.py",   label="📂 Data Management")
    st.page_link("pages/1_Forecast.py",          label="🔮 Sales Forecast")
    st.page_link("pages/2_Analytics.py",         label="📊 Analytics")
    st.page_link("pages/3_Model_Performance.py", label="🤖 Model Performance")
    st.page_link("pages/4_Business_Insights.py", label="💡 Business Insights")
    st.page_link("pages/5_About_Project.py",     label="ℹ️ About")


# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data(_mtime=0):
    schema_p  = ROOT / "dataset" / "schema.json"
    proc_p    = ROOT / "dataset" / "processed_data.csv"
    raw_p     = ROOT / "dataset" / "raw_data.csv"

    schema = {}
    if schema_p.exists():
        schema = json.loads(schema_p.read_text(encoding="utf-8"))

    # Prefer processed (aggregated) data; fall back to raw
    src = proc_p if proc_p.exists() else (raw_p if raw_p.exists() else None)
    if src is None:
        return None, schema

    df = pd.read_csv(src, low_memory=False)
    date_col   = schema.get("date_col", "Date")
    target_col = schema.get("target_col", "Sales")

    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    if target_col in df.columns:
        df[target_col] = pd.to_numeric(df[target_col], errors="coerce")

    # Add time grouping columns if missing
    if date_col in df.columns:
        df["_Year"]    = df[date_col].dt.year
        df["_Month"]   = df[date_col].dt.month
        df["_MonthNm"] = df[date_col].dt.strftime("%b")
        df["_Quarter"] = "Q" + df[date_col].dt.quarter.astype(str)
        df["_DayName"] = df[date_col].dt.day_name()

    return df, schema


_mtime = (os.path.getmtime(ROOT / "dataset" / "raw_data.csv")
          if (ROOT / "dataset" / "raw_data.csv").exists() else 0)
df, schema = load_data(_mtime=_mtime)

st.markdown('<p class="gradient-title">📊 Analytics Dashboard</p>', unsafe_allow_html=True)
st.markdown("Deep exploratory analysis of your sales data — trends, patterns, entity breakdowns and correlations.")
st.markdown("---")

if df is None:
    st.warning("No data found. Go to **📂 Data Management** to upload or generate a dataset.")
    st.stop()

# ── Schema-aware column names ─────────────────────────────────────────────────
target_col  = schema.get("target_col",  "Sales")
date_col    = schema.get("date_col",    "Date")
entity_cols = schema.get("entity_cols", [])
entity_key  = "_entity_key"

# Ensure target is numeric
if target_col not in df.columns:
    st.error(f"Target column '{target_col}' not found. Please retrain.")
    st.stop()

df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
df_pos = df[df[target_col] > 0].copy()

# ── Global KPI row ─────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)
with k1: st.metric("📋 Total Records",    f"{len(df_pos):,}")
with k2: st.metric(f"💰 Total {target_col}", f"{df_pos[target_col].sum():,.0f}")
with k3: st.metric(f"📈 Avg {target_col}",   f"{df_pos[target_col].mean():,.0f}")
with k4: st.metric(f"🔝 Max {target_col}",   f"{df_pos[target_col].max():,.0f}")
with k5:
    if entity_key in df_pos.columns:
        st.metric("🗂️ Entities", f"{df_pos[entity_key].nunique():,}")
    elif entity_cols and entity_cols[0] in df_pos.columns:
        st.metric(f"🗂️ {entity_cols[0]}", f"{df_pos[entity_cols[0]].nunique():,}")
    else:
        st.metric("📅 Date Range",
                  f"{(df_pos[date_col].max()-df_pos[date_col].min()).days}d"
                  if date_col in df_pos.columns else "—")

st.markdown("---")

# ── Sidebar filters ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🔍 Filters")

    # Year filter
    if "_Year" in df_pos.columns:
        all_years  = sorted(df_pos["_Year"].dropna().unique().tolist())
        sel_years  = st.multiselect("Years", all_years, default=all_years, key="yr_f")
        if sel_years:
            df_pos = df_pos[df_pos["_Year"].isin(sel_years)]

    # Entity filter (first entity col)
    if entity_cols:
        first_ent = entity_cols[0]
        if first_ent in df_pos.columns:
            all_ents = sorted(df_pos[first_ent].dropna().astype(str).unique().tolist())
            if len(all_ents) <= 100:
                sel_ents = st.multiselect(f"{first_ent}", all_ents,
                                           default=all_ents[:min(20,len(all_ents))],
                                           key="ent_f")
                if sel_ents:
                    df_pos = df_pos[df_pos[first_ent].astype(str).isin(sel_ents)]


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_trend, tab_season, tab_entity, tab_corr, tab_dist = st.tabs([
    "📈 Trends", "🌊 Seasonality", "🗂️ By Entity", "🔗 Correlations", "📉 Distribution"
])


# ===========================================================================
# TAB 1 — TRENDS
# ===========================================================================
with tab_trend:
    st.markdown(f"### 📈 {target_col} Over Time")

    if date_col not in df_pos.columns:
        st.info("No date column available for trend analysis.")
    else:
        ts = df_pos.groupby(date_col)[target_col].sum().reset_index().sort_values(date_col)

        # Resample to a sensible frequency if too many points
        n_days = (ts[date_col].max() - ts[date_col].min()).days
        if n_days > 365 * 3:
            freq = "W"
            label = "Weekly"
        elif n_days > 180:
            freq = "W"
            label = "Weekly"
        else:
            freq = "D"
            label = "Daily"

        ts_r = ts.set_index(date_col)[target_col].resample(freq).sum().reset_index()
        ts_r.columns = [date_col, target_col]

        # Rolling average
        win = max(4, len(ts_r) // 20)
        ts_r["_rolling"] = ts_r[target_col].rolling(win, min_periods=1).mean()

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=ts_r[date_col], y=ts_r[target_col],
            mode="lines", name=f"{label} {target_col}",
            line=dict(color="#4CC9F0", width=1.5),
            opacity=0.6,
        ))
        fig.add_trace(go.Scatter(
            x=ts_r[date_col], y=ts_r["_rolling"],
            mode="lines", name=f"{win}-period Rolling Avg",
            line=dict(color="#F72585", width=2.5),
        ))
        fig.update_layout(**PLOTLY_LAYOUT, height=380,
                          yaxis_title=target_col, yaxis_tickformat=",.0f",
                          legend=dict(orientation="h", y=1.08, x=0))
        st.plotly_chart(fig, use_container_width=True)

        # YoY bar chart
        if "_Year" in df_pos.columns:
            st.markdown(f"#### Year-over-Year {target_col}")
            yearly = df_pos.groupby("_Year")[target_col].sum().reset_index()
            yearly["_Year"] = yearly["_Year"].astype(str)
            fig2 = go.Figure(go.Bar(
                x=yearly["_Year"], y=yearly[target_col],
                marker=dict(
                    color=PALETTE[:len(yearly)],
                    line=dict(color="#0e1117", width=0.5)
                ),
                text=yearly[target_col].apply(lambda x: f"{x:,.0f}"),
                textposition="auto",
            ))
            fig2.update_layout(**PLOTLY_LAYOUT, height=320,
                               yaxis_tickformat=",.0f", showlegend=False)
            st.plotly_chart(fig2, use_container_width=True)

        # Month over month
        if "_Month" in df_pos.columns and "_MonthNm" in df_pos.columns:
            st.markdown(f"#### Monthly {target_col} Trend")
            MONTH_ORDER = ["Jan","Feb","Mar","Apr","May","Jun",
                           "Jul","Aug","Sep","Oct","Nov","Dec"]
            monthly = df_pos.groupby(["_Month","_MonthNm"])[target_col].mean().reset_index()
            monthly = monthly.sort_values("_Month")
            fig3 = go.Figure(go.Scatter(
                x=monthly["_MonthNm"], y=monthly[target_col],
                mode="lines+markers",
                line=dict(color="#7209B7", width=2.5),
                marker=dict(size=9, color="#F72585"),
                fill="tozeroy", fillcolor="rgba(114,9,183,0.08)",
            ))
            fig3.update_layout(**PLOTLY_LAYOUT, height=300,
                               yaxis_title=f"Avg {target_col}", yaxis_tickformat=",.0f")
            st.plotly_chart(fig3, use_container_width=True)


# ===========================================================================
# TAB 2 — SEASONALITY
# ===========================================================================
with tab_season:
    st.markdown("### 🌊 Seasonality Analysis")

    col1, col2 = st.columns(2)

    with col1:
        if "_DayName" in df_pos.columns:
            st.markdown(f"#### {target_col} by Day of Week")
            DOW_ORDER = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
            dow = df_pos.groupby("_DayName")[target_col].mean().reindex(DOW_ORDER).dropna().reset_index()
            fig_dow = go.Figure(go.Bar(
                x=dow["_DayName"], y=dow[target_col],
                marker=dict(color=PALETTE[:len(dow)]),
                text=dow[target_col].apply(lambda x: f"{x:,.0f}"),
                textposition="auto",
            ))
            fig_dow.update_layout(**PLOTLY_LAYOUT, height=300,
                                  yaxis_tickformat=",.0f", showlegend=False)
            st.plotly_chart(fig_dow, use_container_width=True)

    with col2:
        if "_Quarter" in df_pos.columns:
            st.markdown(f"#### {target_col} by Quarter")
            qtr = df_pos.groupby("_Quarter")[target_col].sum().reset_index()
            fig_q = go.Figure(go.Pie(
                labels=qtr["_Quarter"], values=qtr[target_col],
                hole=0.42,
                marker=dict(colors=PALETTE[:len(qtr)]),
            ))
            fig_q.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter", color="#e0e0e0"),
                height=300, showlegend=True,
                legend=dict(orientation="h", y=-0.1),
                margin=dict(l=0,r=0,t=20,b=0),
            )
            st.plotly_chart(fig_q, use_container_width=True)

    if "_Month" in df_pos.columns and "_Year" in df_pos.columns:
        st.markdown(f"#### Monthly Heatmap — {target_col}")
        pivot = (df_pos.groupby(["_Year","_Month"])[target_col]
                 .sum().unstack(fill_value=0))
        MONTH_LABELS = ["Jan","Feb","Mar","Apr","May","Jun",
                        "Jul","Aug","Sep","Oct","Nov","Dec"]
        col_labels = [MONTH_LABELS[m-1] for m in pivot.columns]
        fig_heat = go.Figure(go.Heatmap(
            z=pivot.values,
            x=col_labels, y=pivot.index.astype(str),
            colorscale=[[0,"#141720"],[0.5,"#7209B7"],[1,"#4CC9F0"]],
            text=[[f"{v:,.0f}" for v in row] for row in pivot.values],
            texttemplate="%{text}",
            textfont=dict(size=10),
        ))
        fig_heat.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter", color="#e0e0e0"),
            height=max(180, len(pivot) * 45 + 80),
            margin=dict(l=60,r=20,t=30,b=20),
        )
        st.plotly_chart(fig_heat, use_container_width=True)


# ===========================================================================
# TAB 3 — BY ENTITY
# ===========================================================================
with tab_entity:
    st.markdown("### 🗂️ Analysis by Entity")

    if not entity_cols:
        st.info("No entity columns were defined in your schema. "
                "Go to Data Management → Define Schema to add grouping columns.")
    else:
        # Pick which entity column to analyse
        chosen_ent = st.selectbox("Entity dimension", entity_cols, key="ent_dim")

        if chosen_ent not in df_pos.columns:
            st.warning(f"Column '{chosen_ent}' not found in processed data.")
        else:
            ent_g = df_pos.groupby(chosen_ent)[target_col].agg(
                Total="sum", Average="mean", Count="count"
            ).reset_index().sort_values("Total", ascending=False)

            st.markdown(f"#### Top 20 {chosen_ent} by Total {target_col}")
            top20 = ent_g.head(20).sort_values("Total")
            colors = [f"rgba(76,201,240,{0.4 + 0.6*i/max(len(top20)-1,1):.2f})"
                      for i in range(len(top20))]
            fig_e = go.Figure(go.Bar(
                y=top20[chosen_ent].astype(str), x=top20["Total"],
                orientation="h",
                marker=dict(color=colors, line=dict(color="#0e1117", width=0.5)),
                text=top20["Total"].apply(lambda x: f"{x:,.0f}"),
                textposition="auto",
            ))
            fig_e.update_layout(**PLOTLY_LAYOUT, height=max(300, len(top20)*28+60),
                                xaxis_tickformat=",.0f", showlegend=False)
            st.plotly_chart(fig_e, use_container_width=True)

            # Time trend by top entities
            if date_col in df_pos.columns:
                st.markdown(f"#### {target_col} Over Time — Top 8 {chosen_ent}")
                top8  = ent_g.head(8)[chosen_ent].tolist()
                df_t8 = df_pos[df_pos[chosen_ent].isin(top8)]
                ts_e  = df_t8.groupby([date_col, chosen_ent])[target_col].sum().reset_index()
                fig_ts = go.Figure()
                for i, ent in enumerate(top8):
                    sub = ts_e[ts_e[chosen_ent] == ent].sort_values(date_col)
                    fig_ts.add_trace(go.Scatter(
                        x=sub[date_col], y=sub[target_col],
                        mode="lines", name=str(ent),
                        line=dict(color=PALETTE[i % len(PALETTE)], width=2),
                    ))
                fig_ts.update_layout(**PLOTLY_LAYOUT, height=380,
                                     yaxis_tickformat=",.0f",
                                     legend=dict(orientation="h", y=1.08, x=0))
                st.plotly_chart(fig_ts, use_container_width=True)

            # Entity stats table
            st.markdown(f"#### All {chosen_ent} Statistics")
            ent_g["Average"] = ent_g["Average"].round(1)
            ent_g["Total"]   = ent_g["Total"].apply(lambda x: f"{x:,.0f}")
            st.dataframe(ent_g.rename(columns={
                "Total": f"Total {target_col}",
                "Average": f"Avg {target_col}",
                "Count": "Records",
            }), use_container_width=True, hide_index=True)


# ===========================================================================
# TAB 4 — CORRELATIONS
# ===========================================================================
with tab_corr:
    st.markdown("### 🔗 Correlation Analysis")

    num_cols = df_pos.select_dtypes(include=[np.number]).columns.tolist()
    # Remove internal pipeline columns from display
    display_num = [c for c in num_cols if not c.startswith("_lag") and
                   not c.startswith("_roll") and not c.startswith("_enc") and
                   not c.startswith("_days")]

    if len(display_num) < 2:
        st.info("Not enough numeric columns for correlation analysis.")
    else:
        corr = df_pos[display_num].corr()

        fig_corr = go.Figure(go.Heatmap(
            z=corr.values,
            x=corr.columns.tolist(), y=corr.columns.tolist(),
            colorscale=[[0,"#F72585"],[0.5,"#141720"],[1,"#4CC9F0"]],
            zmin=-1, zmax=1,
            text=corr.round(2).values,
            texttemplate="%{text}",
            textfont=dict(size=11),
        ))
        fig_corr.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter", color="#e0e0e0"),
            height=max(350, len(display_num)*50+80),
            margin=dict(l=10,r=10,t=30,b=10),
        )
        st.plotly_chart(fig_corr, use_container_width=True)

        # Target correlations bar
        if target_col in corr.columns:
            st.markdown(f"#### Correlation with {target_col}")
            tc = corr[target_col].drop(target_col).sort_values(key=abs, ascending=False)
            fig_tc = go.Figure(go.Bar(
                x=tc.index.tolist(), y=tc.values,
                marker=dict(color=["#4CC9F0" if v >= 0 else "#F72585" for v in tc.values]),
                text=[f"{v:.3f}" for v in tc.values], textposition="auto",
            ))
            fig_tc.update_layout(**PLOTLY_LAYOUT, height=300,
                                 yaxis=dict(gridcolor="#1e2130", range=[-1,1]),
                                 showlegend=False)
            st.plotly_chart(fig_tc, use_container_width=True)


# ===========================================================================
# TAB 5 — DISTRIBUTION
# ===========================================================================
with tab_dist:
    st.markdown(f"### 📉 {target_col} Distribution")

    col_d1, col_d2 = st.columns(2)

    with col_d1:
        fig_hist = go.Figure(go.Histogram(
            x=df_pos[target_col], nbinsx=60,
            marker=dict(color="#7209B7", opacity=0.85,
                        line=dict(color="#0e1117", width=0.4)),
        ))
        fig_hist.update_layout(**PLOTLY_LAYOUT, height=320,
                               xaxis_title=target_col,
                               xaxis_tickformat=",.0f",
                               yaxis_title="Frequency", showlegend=False)
        st.plotly_chart(fig_hist, use_container_width=True)

    with col_d2:
        fig_box = go.Figure(go.Box(
            y=df_pos[target_col],
            marker=dict(color="#4CC9F0"),
            line=dict(color="#F72585"),
            fillcolor="rgba(76,201,240,0.15)",
            name=target_col,
        ))
        fig_box.update_layout(**PLOTLY_LAYOUT, height=320,
                              yaxis_title=target_col,
                              yaxis_tickformat=",.0f", showlegend=False)
        st.plotly_chart(fig_box, use_container_width=True)

    # Summary stats
    st.markdown("#### Descriptive Statistics")
    desc = df_pos[target_col].describe()
    stat_cols = st.columns(len(desc))
    for i, (stat, val) in enumerate(desc.items()):
        with stat_cols[i]:
            st.metric(stat.upper(), f"{val:,.2f}")
