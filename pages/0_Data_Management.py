"""
pages/0_Data_Management.py
--------------------------
Business Data Management — upload any sales CSV, the system
understands YOUR dataset structure and builds the model around it.
"""

import sys
import json
import subprocess
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
import streamlit as st

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATASET_DIR = ROOT / "dataset"
MODELS_DIR  = ROOT / "models"
DATASET_DIR.mkdir(exist_ok=True)
(ROOT / "reports").mkdir(exist_ok=True)

st.set_page_config(page_title="Data Management", page_icon="📂", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; }
.stApp { background: linear-gradient(135deg, #0a0c14, #0e1117, #111520); }
section[data-testid="stSidebar"] { background: linear-gradient(180deg,#0d0f1a,#12151f); border-right:1px solid #1e2130; }
div[data-testid="metric-container"] { background:linear-gradient(135deg,#1a1d2e,#1e2136); border:1px solid #2a2d40; border-radius:14px; padding:16px 20px; }
.gradient-title { font-size:2.2rem; font-weight:800; background:linear-gradient(90deg,#4CC9F0,#7209B7,#F72585); -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
.stTabs [data-baseweb="tab-list"] { background:rgba(14,17,23,0.6); border-radius:12px; padding:4px; }
.stTabs [data-baseweb="tab"] { color:#aaa; border-radius:8px; }
.stTabs [data-baseweb="tab"][aria-selected="true"] { background:linear-gradient(135deg,#1a1d2e,#1e2136); color:#4CC9F0; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""<div style="text-align:center;padding:12px 0;">
    <div style="font-size:2rem;">📂</div>
    <div style="font-size:1rem;font-weight:700;color:#4CC9F0;">Data Management</div>
    </div><hr style="border-color:#1e2130;">""", unsafe_allow_html=True)
    st.page_link("app.py",                       label="🏠 Home")
    st.page_link("pages/0_Data_Management.py",   label="📂 Data Management")
    st.page_link("pages/1_Forecast.py",          label="🔮 Sales Forecast")
    st.page_link("pages/2_Analytics.py",         label="📊 Analytics")
    st.page_link("pages/3_Model_Performance.py", label="🤖 Model Performance")
    st.page_link("pages/4_Business_Insights.py", label="💡 Business Insights")
    st.page_link("pages/5_About_Project.py",     label="ℹ️ About")

st.markdown('<p class="gradient-title">📂 Data Management</p>', unsafe_allow_html=True)
st.markdown("Upload your data, define what to predict, and let the system build a model around your exact dataset structure.")
st.markdown("---")


# ── Helpers ───────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_existing():
    schema_path = DATASET_DIR / "schema.json"
    raw_path    = DATASET_DIR / "raw_data.csv"
    schema  = json.loads(schema_path.read_text(encoding='utf-8')) if schema_path.exists() else None
    raw_df  = pd.read_csv(raw_path, low_memory=False) if raw_path.exists() else None
    return schema, raw_df, None


def save_raw(df: pd.DataFrame):
    df.to_csv(DATASET_DIR / "raw_data.csv", index=False)
    st.cache_data.clear()


def save_schema(schema: dict):
    (DATASET_DIR / "schema.json").write_text(json.dumps(schema, indent=2))
    st.cache_data.clear()


# ── Auto-detection helpers ────────────────────────────────────────────────────
def _is_date(series, n=50):
    sample = series.dropna().astype(str).head(n)
    if len(sample) == 0: return 0.0
    ok = 0
    for v in sample:
        try: pd.to_datetime(v); ok += 1
        except: pass
    return ok / len(sample)

def _num_frac(series):
    return pd.to_numeric(series.dropna().head(200), errors="coerce").notna().mean()

def detect_schema(df: pd.DataFrame) -> dict:
    """
    Analyse a DataFrame and return a suggested schema:
      target_col, date_col, entity_cols, numeric_feature_cols, categorical_feature_cols
    """
    cols = list(df.columns)

    # ── Date column ──────────────────────────────────────────────────────
    date_scores = {c: _is_date(df[c]) for c in cols}
    date_col = max(date_scores, key=date_scores.get)
    if date_scores[date_col] < 0.5:
        date_col = None

    # ── Numeric columns ──────────────────────────────────────────────────
    num_cols = [c for c in cols if c != date_col and _num_frac(df[c]) > 0.7]

    # ── Target column (highest-value numeric = revenue/sales) ────────────
    target_col = None
    best_score = -1
    TARGET_ALIASES = ["sales","revenue","amount","total","price","income","value",
                      "gmv","turnover","gross","net","order_value","total_price",
                      "total_sales","total_revenue","sale_amount","selling_price"]
    for c in num_cols:
        name  = c.lower()
        vals  = pd.to_numeric(df[c], errors="coerce").dropna()
        score = 0
        if any(a in name for a in TARGET_ALIASES): score += 30
        if vals.mean() > 500:  score += 20
        elif vals.mean() > 50: score += 10
        if vals.std() > 10:    score += 5
        if (vals >= 0).all():  score += 5
        if score > best_score:
            best_score = score
            target_col = c

    # ── Entity columns (low-cardinality non-numeric, non-date) ───────────
    entity_candidates = []
    ENTITY_ALIASES = ["store","region","product","category","channel","brand",
                      "department","location","shop","branch","segment","type",
                      "salesperson","agent","territory","zone","district","market"]
    for c in cols:
        if c in (date_col, target_col): continue
        n_unique   = df[c].nunique()
        n_rows     = max(len(df), 1)
        cardinality = n_unique / n_rows
        name       = c.lower()
        score      = 0
        if any(a in name for a in ENTITY_ALIASES): score += 20
        if 1 < n_unique < 500:   score += 15
        if cardinality < 0.05:   score += 10
        if cardinality < 0.01:   score += 10
        if _num_frac(df[c]) < 0.5: score += 5   # string columns
        if score > 15:
            entity_candidates.append((c, score))

    entity_candidates.sort(key=lambda x: x[1], reverse=True)
    entity_cols = [c for c, _ in entity_candidates[:4]]  # top-4

    # ── Extra numeric features ───────────────────────────────────────────
    used = {date_col, target_col} | set(entity_cols)
    numeric_features = [c for c in num_cols if c not in used][:8]

    # ── Categorical features ─────────────────────────────────────────────
    cat_features = [c for c in cols
                    if c not in used and c not in numeric_features
                    and _num_frac(df[c]) < 0.5 and df[c].nunique() < 100][:5]

    return {
        "target_col":           target_col or "",
        "date_col":             date_col or "",
        "entity_cols":          entity_cols,
        "numeric_feature_cols": numeric_features,
        "categorical_feature_cols": cat_features,
        "aggregation":          "sum",
    }


# ── Status banner ─────────────────────────────────────────────────────────────
schema, raw_df, train_df = load_existing()
has_raw    = raw_df    is not None
has_schema = schema    is not None
has_models = (MODELS_DIR / "best_model.pkl").exists()

c1, c2, c3, c4 = st.columns(4)
with c1: st.metric("📋 Rows",         f"{len(raw_df):,}" if has_raw else "No data")
with c2:
    if has_schema and has_raw:
        ec = schema.get("entity_cols",[])
        st.metric("🗂️ Entity Cols", ", ".join(ec) if ec else "None")
    else:
        st.metric("🗂️ Entity Cols", "—")
with c3: st.metric("🎯 Target",       schema.get("target_col","—") if has_schema else "—")
with c4:
    if has_models:
        meta_p = MODELS_DIR / "model_metadata.json"
        m = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        st.metric("🤖 Best Model", m.get("best_model","Ready"))
    else:
        st.metric("🤖 Best Model", "Not trained")

st.markdown("---")


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_upload, tab_schema, tab_preview, tab_synthetic, tab_retrain = st.tabs([
    "📤 Upload Dataset",
    "🧬 Define Schema",
    "🔍 Preview & Stats",
    "🔄 Synthetic Data",
    "🚀 Train Models",
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Upload Dataset  (any CSV, save raw)
# ══════════════════════════════════════════════════════════════════════════════
with tab_upload:
    st.markdown("### 📤 Upload Your Sales Dataset")
    st.markdown(
        "Upload **any sales CSV file**. The system will automatically understand its structure — "
        "no reformatting, no fixed column names required."
    )

    uploaded = st.file_uploader(
        "Drop any CSV file here",
        type=["csv"], key="main_upload",
    )

    if uploaded:
        try:
            df = pd.read_csv(uploaded, low_memory=False)

            st.success(f"✅ **{uploaded.name}** loaded — {len(df):,} rows × {len(df.columns)} columns")

            with st.expander("👁️ Preview first 8 rows"):
                st.dataframe(df.head(8), use_container_width=True, hide_index=True)

            # Column summary
            st.markdown("#### 📋 Column Summary")
            summary_rows = []
            for c in df.columns:
                dtype  = str(df[c].dtype)
                n_uniq = df[c].nunique()
                n_null = df[c].isna().sum()
                sample = df[c].dropna().astype(str).head(3).tolist()
                summary_rows.append({
                    "Column": c, "Type": dtype,
                    "Unique": n_uniq, "Nulls": n_null,
                    "Sample values": ", ".join(sample),
                })
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

            st.markdown("---")
            if st.button("💾 Save Dataset & Auto-Detect Schema", type="primary", key="save_raw_btn"):
                save_raw(df)
                # Auto-detect and save schema
                detected = detect_schema(df)
                save_schema(detected)
                st.success("✅ Dataset saved! Schema auto-detected — go to **🧬 Define Schema** tab to review.")
                st.info(f"**Detected:** Predict `{detected['target_col']}` over `{detected['date_col']}` "
                        f"grouped by: {detected['entity_cols'] or 'overall total'}")
                st.rerun()

        except Exception as e:
            st.error(f"❌ Could not read file: {e}")
            import traceback; st.code(traceback.format_exc())

    elif has_raw:
        st.info(f"✅ Dataset already loaded: **{len(raw_df):,} rows × {len(raw_df.columns)} columns**. "
                "Upload a new file above to replace it.")
        with st.expander("👁️ Current dataset preview"):
            st.dataframe(raw_df.head(8), use_container_width=True, hide_index=True)

    # Download current
    if has_raw:
        st.markdown("---")
        st.download_button("⬇️ Download current dataset",
                           data=raw_df.to_csv(index=False).encode(),
                           file_name="dataset.csv", mime="text/csv")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Define Schema  (the 3 key questions)
# ══════════════════════════════════════════════════════════════════════════════
with tab_schema:
    st.markdown("### 🧬 Define Your Dataset Schema")
    st.markdown("""
    The system builds a **fully custom ML model** based on **YOUR** dataset structure.
    Just answer 3 questions — everything else is handled automatically.
    """)

    if not has_raw:
        st.warning("⚠️ Upload a dataset first (📤 Upload Dataset tab).")
    else:
        cols = list(raw_df.columns)
        cur  = schema or {}

        st.markdown("---")

        # ── Question 1: What are you predicting? ─────────────────────────
        st.markdown("#### 1️⃣ What do you want to **predict**?")
        st.caption("This is your revenue / sales / profit column — the number the model will forecast.")

        # Auto-rank numeric columns by likely-target score
        num_cols = [c for c in cols if _num_frac(raw_df[c]) > 0.5]
        TARGET_ALIASES = ["sales","revenue","amount","total","price","income","value",
                          "gmv","turnover","gross","net","order_value","total_price"]

        def target_rank(c):
            score = 0
            if any(a in c.lower() for a in TARGET_ALIASES): score += 20
            vals = pd.to_numeric(raw_df[c], errors="coerce").dropna()
            if len(vals) and vals.mean() > 500: score += 15
            return score

        ranked_num = sorted(num_cols, key=target_rank, reverse=True)
        default_target = cur.get("target_col", ranked_num[0] if ranked_num else cols[0])
        target_idx = ranked_num.index(default_target) if default_target in ranked_num else 0

        target_col = st.selectbox(
            "📊 Target column (what to predict)",
            ranked_num, index=target_idx, key="schema_target",
            help="Pick the column that contains the value you want to forecast (e.g. Revenue, Sales, TotalPrice)"
        )

        if target_col:
            vals = pd.to_numeric(raw_df[target_col], errors="coerce").dropna()
            tv1, tv2, tv3, tv4 = st.columns(4)
            with tv1: st.metric("Min",  f"{vals.min():,.0f}")
            with tv2: st.metric("Max",  f"{vals.max():,.0f}")
            with tv3: st.metric("Mean", f"{vals.mean():,.0f}")
            with tv4: st.metric("Rows", f"{len(vals):,}")

        st.markdown("---")

        # ── Question 2: What's the time column? ─────────────────────────
        st.markdown("#### 2️⃣ What is your **time / date** column?")
        st.caption("The column that tells us WHEN each sale happened.")

        date_scores  = {c: _is_date(raw_df[c]) for c in cols}
        date_ranked  = sorted(cols, key=lambda c: date_scores[c], reverse=True)
        default_date = cur.get("date_col", date_ranked[0] if date_ranked else cols[0])
        date_idx     = date_ranked.index(default_date) if default_date in date_ranked else 0

        date_col = st.selectbox(
            "📅 Date / Time column",
            date_ranked, index=date_idx, key="schema_date",
            help="Pick the column containing transaction dates or timestamps"
        )

        if date_col:
            sample_dates = pd.to_datetime(raw_df[date_col], errors="coerce").dropna()
            if len(sample_dates):
                d1, d2, d3 = st.columns(3)
                with d1: st.metric("Earliest", str(sample_dates.min().date()))
                with d2: st.metric("Latest",   str(sample_dates.max().date()))
                with d3: st.metric("Span", f"{(sample_dates.max()-sample_dates.min()).days} days")

        st.markdown("---")

        # ── Question 3: What groups your data? ───────────────────────────
        st.markdown("#### 3️⃣ What **groups** or **segments** does your data have?")
        st.caption(
            "These are columns like Region, Product, Store, Category, Salesperson — "
            "the system will forecast separately for each combination. "
            "Leave empty to forecast just one overall total."
        )

        avail_entity = [c for c in cols if c not in (target_col, date_col)]
        ENTITY_ALIASES = ["store","region","product","category","channel","brand",
                          "department","location","shop","branch","salesperson",
                          "segment","type","territory","zone","market","area"]

        def entity_rank(c):
            score = 0
            if any(a in c.lower() for a in ENTITY_ALIASES): score += 15
            n_uniq = raw_df[c].nunique()
            if 1 < n_uniq < 200: score += 10
            if _num_frac(raw_df[c]) < 0.5: score += 5
            return score

        entity_sorted = sorted(avail_entity, key=entity_rank, reverse=True)
        default_entity = cur.get("entity_cols", entity_sorted[:2])
        default_entity = [c for c in default_entity if c in avail_entity]

        entity_cols = st.multiselect(
            "🗂️ Entity / Grouping columns (select one or more, or none)",
            entity_sorted, default=default_entity, key="schema_entity",
            help="e.g. select 'Region' + 'Product' to forecast per Region-Product combination"
        )

        # Entity preview
        if entity_cols:
            combos = raw_df[entity_cols].drop_duplicates()
            st.caption(f"→ **{len(combos):,}** unique entity combinations found")
            with st.expander(f"👁️ Sample entity combinations ({min(10,len(combos))} shown)"):
                st.dataframe(combos.head(10), use_container_width=True, hide_index=True)
        else:
            st.caption("→ No grouping: will forecast one **overall total** trend")

        st.markdown("---")

        # ── Extra features (optional, advanced) ──────────────────────────
        with st.expander("⚙️ Advanced: select extra numeric features (optional)"):
            st.caption("These columns will be used as additional model inputs. Leave empty for auto-selection.")
            avail_num = [c for c in cols
                         if c not in ([target_col, date_col] + entity_cols)
                         and _num_frac(raw_df[c]) > 0.5]
            default_num = cur.get("numeric_feature_cols", avail_num[:4])
            default_num = [c for c in default_num if c in avail_num]
            numeric_features = st.multiselect("Extra numeric features", avail_num,
                                               default=default_num, key="schema_num_feat")
        st.markdown("---")

        # ── What the model will auto-build ───────────────────────────────
        st.markdown("#### 🤖 Auto-Generated Features (included automatically)")
        auto_feat_col1, auto_feat_col2, auto_feat_col3 = st.columns(3)
        with auto_feat_col1:
            st.markdown("""
            **📅 From your date column:**
            - Year, Month, Day
            - Day of week
            - Quarter, Week of year
            - Month start/end flags
            - Cyclical sin/cos encodings
            """)
        with auto_feat_col2:
            st.markdown("""
            **📈 Lag & rolling features:**
            - Sales 7 days ago
            - Sales 14 days ago
            - Sales 30 days ago
            - 7-day rolling average
            - 14-day rolling average
            - 30-day rolling average
            """)
        with auto_feat_col3:
            st.markdown("""
            **🗂️ From your entity columns:**
            - Each entity column is encoded
            - Entity-level rolling stats
            - Per-entity lag features
            - Trend per entity group
            """)

        if numeric_features:
            st.info(f"**Extra features included:** {', '.join(numeric_features)}")

        st.markdown("---")

        # ── Save schema ───────────────────────────────────────────────────
        if st.button("💾 Save Schema & Go to Training", type="primary", key="save_schema_btn"):
            if not target_col:
                st.error("❌ Please select a target column.")
            elif not date_col:
                st.error("❌ Please select a date column.")
            else:
                new_schema = {
                    "target_col":            target_col,
                    "date_col":              date_col,
                    "entity_cols":           entity_cols,
                    "numeric_feature_cols":  numeric_features if 'numeric_features' in dir() else [],
                    "categorical_feature_cols": [],
                    "aggregation":           "sum",
                }
                save_schema(new_schema)
                st.success(f"✅ Schema saved! Now go to **🚀 Train Models** to build your forecasting model.")
                st.balloons()
                st.rerun()

        # Show current schema if exists
        if has_schema:
            with st.expander("📄 Current saved schema"):
                st.json(schema)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Preview & Stats
# ══════════════════════════════════════════════════════════════════════════════
with tab_preview:
    st.markdown("### 🔍 Dataset Preview & Statistics")

    if not has_raw:
        st.warning("⚠️ No dataset found. Upload data first.")
    else:
        df_p = raw_df.copy()

        m1, m2, m3, m4 = st.columns(4)
        with m1: st.metric("Total Rows",    f"{len(df_p):,}")
        with m2: st.metric("Columns",       len(df_p.columns))
        with m3: st.metric("Missing Values",f"{df_p.isnull().sum().sum():,}")
        with m4:
            mem = df_p.memory_usage(deep=True).sum() / 1024**2
            st.metric("Memory",         f"{mem:.1f} MB")

        st.markdown("#### 📊 Column Statistics")
        stats_rows = []
        for c in df_p.columns:
            n_uniq = df_p[c].nunique()
            n_null = df_p[c].isna().sum()
            num_f  = _num_frac(df_p[c])
            dt_f   = _is_date(df_p[c])
            col_type = "Numeric" if num_f > 0.7 else ("Date" if dt_f > 0.7 else "Categorical")
            row = {"Column": c, "Type": col_type, "Unique": n_uniq, "Nulls%": f"{n_null/len(df_p)*100:.1f}%"}
            if num_f > 0.5:
                v = pd.to_numeric(df_p[c], errors="coerce")
                row["Min"]  = f"{v.min():,.2f}"
                row["Max"]  = f"{v.max():,.2f}"
                row["Mean"] = f"{v.mean():,.2f}"
            stats_rows.append(row)
        st.dataframe(pd.DataFrame(stats_rows), use_container_width=True, hide_index=True)

        st.markdown("#### 🔎 Browse Data")
        n_rows = st.slider("Rows to show", 10, 500, 50)
        if has_schema:
            entity_cols_cur = schema.get("entity_cols", [])
            if entity_cols_cur:
                avail = [c for c in entity_cols_cur if c in df_p.columns]
                if avail:
                    filt = st.multiselect("Filter by entity", df_p[avail[0]].unique(), default=None)
                    if filt:
                        df_p = df_p[df_p[avail[0]].isin(filt)]
        st.dataframe(df_p.head(n_rows), use_container_width=True, hide_index=True)

        # Download
        st.download_button("⬇️ Download dataset",
                           data=raw_df.to_csv(index=False).encode(),
                           file_name="dataset.csv", mime="text/csv")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Synthetic Data
# ══════════════════════════════════════════════════════════════════════════════
with tab_synthetic:
    st.markdown("### 🔄 Generate Synthetic Dataset")
    st.markdown("Don't have real data? Generate a realistic synthetic dataset for testing.")

    col_syn1, col_syn2, col_syn3 = st.columns(3)
    with col_syn1: syn_stores = st.number_input("🏪 Stores", 10, 1000, 200, 10)
    with col_syn2:
        syn_years = st.slider("📅 Years of history", 1, 7, 5)
        syn_days  = syn_years * 365
    with col_syn3: syn_seed = st.number_input("🎲 Random seed", 0, 9999, 42)

    st.info(f"Will generate **{syn_stores * syn_days:,}** records ({syn_stores} stores × {syn_days} days, ending today)")

    if st.button("⚙️ Generate Dataset", type="primary"):
        with st.spinner("Generating..."):
            try:
                import importlib.util
                spec = importlib.util.spec_from_file_location("main_mod", ROOT / "main.py")
                mod  = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                mod.generate_synthetic_dataset(n_stores=int(syn_stores),
                                               days=int(syn_days), seed=int(syn_seed))
                # Copy generated CSV to raw_data.csv
                train_csv = DATASET_DIR / "train.csv"
                if train_csv.exists():
                    import shutil
                    shutil.copy(train_csv, DATASET_DIR / "raw_data.csv")
                # Auto-create schema for generated Rossmann-style data
                generated_schema = {
                    "target_col": "Sales", "date_col": "Date",
                    "entity_cols": ["Store"],
                    "numeric_feature_cols": ["Customers", "Promo", "Open"],
                    "categorical_feature_cols": [], "aggregation": "sum",
                }
                save_schema(generated_schema)
                st.success(f"✅ Generated {syn_stores * syn_days:,} records!")
                st.cache_data.clear()
                st.rerun()
            except Exception as e:
                st.error(f"❌ {e}")
                import traceback; st.code(traceback.format_exc())


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — Train Models
# ══════════════════════════════════════════════════════════════════════════════
with tab_retrain:
    st.markdown("### 🚀 Train Forecasting Models")

    if not has_raw:
        st.error("❌ No dataset found. Upload data first (📤 Upload Dataset tab).")
    elif not has_schema:
        st.error("❌ No schema defined. Set up your schema first (🧬 Define Schema tab).")
    else:
        # Show what will be done
        st.markdown("#### 📋 Training Plan")
        t1, t2, t3 = st.columns(3)
        with t1:
            st.markdown(f"""
            <div style="background:#141720;border:1px solid #4CC9F0;border-left:4px solid #4CC9F0;
                        border-radius:10px;padding:14px 18px;">
              <div style="color:#888;font-size:0.7rem;">PREDICT</div>
              <div style="color:#e0e0e0;font-size:1.1rem;font-weight:700;">💰 {schema.get('target_col','?')}</div>
            </div>""", unsafe_allow_html=True)
        with t2:
            st.markdown(f"""
            <div style="background:#141720;border:1px solid #7209B7;border-left:4px solid #7209B7;
                        border-radius:10px;padding:14px 18px;">
              <div style="color:#888;font-size:0.7rem;">TIME AXIS</div>
              <div style="color:#e0e0e0;font-size:1.1rem;font-weight:700;">📅 {schema.get('date_col','?')}</div>
            </div>""", unsafe_allow_html=True)
        with t3:
            ent = schema.get("entity_cols",[])
            ent_disp = ", ".join(ent) if ent else "Overall total"
            st.markdown(f"""
            <div style="background:#141720;border:1px solid #F72585;border-left:4px solid #F72585;
                        border-radius:10px;padding:14px 18px;">
              <div style="color:#888;font-size:0.7rem;">GROUPED BY</div>
              <div style="color:#e0e0e0;font-size:1.1rem;font-weight:700;">🗂️ {ent_disp}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("""
        **Models to train:** Linear Regression · Random Forest · XGBoost · LightGBM  
        **Features auto-built:** date features, lag features (7/14/30/60d), rolling averages, entity encodings  
        **Split:** 80% train / 20% test (time-based, no leakage)
        """)
        st.warning("⏱️ Training takes ~30-90 seconds depending on dataset size.")

        if st.button("🚀 Start Training Now", type="primary", key="train_adaptive"):
            progress = st.progress(0, text="Starting adaptive pipeline…")
            log_box  = st.empty()
            logs     = []

            try:
                process = subprocess.Popen(
                    [sys.executable, "-c",
                     "import sys; sys.path.insert(0,'.');"
                     "from src.adaptive_pipeline import run_adaptive_pipeline;"
                     "run_adaptive_pipeline(verbose=True)"],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace", cwd=str(ROOT),
                )
                STEPS = {"Loading":10,"cleaning":20,"aggregation":30,"Feature":45,
                         "Lag":55,"training":65,"LinearRegression":70,"RandomForest":78,
                         "XGBoost":85,"LightGBM":90,"Best model":95,"complete":100}
                pct = 5
                for line in iter(process.stdout.readline, ""):
                    line = line.rstrip()
                    if line:
                        logs.append(line)
                        log_box.code("\n".join(logs[-25:]), language="text")
                        for kw, p in STEPS.items():
                            if kw.lower() in line.lower():
                                pct = p; break
                        progress.progress(pct / 100, text=line[:80])

                process.wait()
                if process.returncode == 0:
                    progress.progress(1.0, text="✅ Training complete!")
                    st.success("✅ Models trained! Refresh Analytics and Forecast pages to see results.")
                    st.balloons()
                    st.cache_data.clear()
                else:
                    st.error(f"❌ Training failed. See log above.")
            except Exception as e:
                st.error(f"❌ {e}")

        # Show last training results if available
        meta_path = MODELS_DIR / "model_metadata.json"
        if meta_path.exists():
            st.markdown("---")
            st.markdown("#### 📊 Last Training Results")
            meta = json.loads(meta_path.read_text())
            if "metrics" in meta:
                rows = []
                for name, m in meta["metrics"].items():
                    rows.append({"Model": name,
                                 "RMSE":  f"{m.get('rmse',0):,.1f}",
                                 "MAE":   f"{m.get('mae',0):,.1f}",
                                 "R²":    f"{m.get('r2',0):.4f}",
                                 "MAPE":  f"{m.get('mape',0):.2f}%"})
                results_df = pd.DataFrame(rows)
                st.dataframe(results_df, use_container_width=True, hide_index=True)
                st.success(f"🏆 Best model: **{meta.get('best_model','?')}** | "
                           f"Trained: {meta.get('timestamp','?')}")
