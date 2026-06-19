"""
pages/5_About_Project.py — Project Overview & Documentation
"""

import sys
import json
from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="About Project", page_icon="ℹ️", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; }
.stApp { background: linear-gradient(135deg, #0a0c14, #0e1117, #111520); }
section[data-testid="stSidebar"] { background: linear-gradient(180deg,#0d0f1a,#12151f); border-right:1px solid #1e2130; }
.gradient-title { font-size:2.4rem; font-weight:800; background:linear-gradient(90deg,#4CC9F0,#7209B7,#F72585); -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
.tech-card { background:linear-gradient(135deg,#141720,#1a1d2e); border:1px solid #1e2130; border-radius:12px; padding:18px 20px; text-align:center; transition:transform 0.2s ease; }
.tech-card:hover { transform:translateY(-4px); }
.tech-icon { font-size:2rem; margin-bottom:8px; }
.tech-name { font-size:1rem; font-weight:700; color:#4CC9F0; }
.tech-desc { font-size:0.78rem; color:#666; margin-top:4px; }
.step-card { background:linear-gradient(135deg,#141720,#1a1d2e); border:1px solid #1e2130; border-left:3px solid #4CC9F0; border-radius:8px; padding:16px 20px; margin:8px 0; }
.step-num  { font-size:1.5rem; font-weight:800; color:#7209B7; }
.step-title { font-size:1rem; font-weight:600; color:#e0e0e0; }
.step-body  { font-size:0.85rem; color:#888; margin-top:4px; }
.page-badge { display:inline-block; background:rgba(76,201,240,0.1); border:1px solid rgba(76,201,240,0.3); border-radius:20px; padding:5px 14px; font-size:0.8rem; color:#4CC9F0; margin:4px; }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("""<div style="text-align:center;padding:12px 0;">
    <div style="font-size:2rem;">ℹ️</div>
    <div style="font-size:1rem;font-weight:700;color:#4CC9F0;">About</div>
    </div><hr style="border-color:#1e2130;">""", unsafe_allow_html=True)
    st.page_link("app.py",                       label="🏠 Home")
    st.page_link("pages/1_Forecast.py",          label="🔮 Sales Forecast")
    st.page_link("pages/2_Analytics.py",         label="📊 Analytics")
    st.page_link("pages/3_Model_Performance.py", label="🤖 Model Performance")
    st.page_link("pages/4_Business_Insights.py", label="💡 Business Insights")
    st.page_link("pages/5_About_Project.py",     label="ℹ️ About")


# Header
st.markdown('<p class="gradient-title">📈 Sales Forecasting & Business Intelligence System</p>', unsafe_allow_html=True)
st.markdown("""
<p style="color:#8892a4;font-size:1.1rem;max-width:750px;line-height:1.7;">
A production-ready machine learning platform for retail sales forecasting, 
providing executive-level analytics and actionable business intelligence through
an interactive, multi-page Streamlit dashboard.
</p>
""", unsafe_allow_html=True)

st.markdown("---")

# ── Tech Stack ────────────────────────────────────────────────────────────────
st.markdown("### 🛠 Technology Stack")

tech_items = [
    ("🐍", "Python 3.11", "Core language"),
    ("🤖", "Scikit-Learn", "ML framework"),
    ("⚡", "XGBoost", "Gradient boosting"),
    ("💡", "LightGBM", "Fast gradient boosting"),
    ("🐼", "Pandas", "Data processing"),
    ("🔢", "NumPy", "Numerical computing"),
    ("📊", "Plotly", "Interactive charts"),
    ("🎛️", "Streamlit", "Dashboard framework"),
    ("💾", "Joblib", "Model serialization"),
    ("🔬", "SciPy", "Statistical tools"),
    ("🎨", "Matplotlib", "Static charts"),
    ("📈", "Seaborn", "Statistical plots"),
]

cols = st.columns(4)
for i, (icon, name, desc) in enumerate(tech_items):
    with cols[i % 4]:
        st.markdown(f"""
        <div class="tech-card">
            <div class="tech-icon">{icon}</div>
            <div class="tech-name">{name}</div>
            <div class="tech-desc">{desc}</div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

# ── ML Pipeline ───────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### ⚙️ ML Pipeline Architecture")

steps = [
    ("01", "Data Generation", "Auto-generates a Rossmann-style synthetic dataset with 200 stores, 730 days (~500K rows). Includes realistic seasonality, promotions, holidays, store types, and competition data."),
    ("02", "Preprocessing", "Merges train + store CSV files. Removes closed/zero-sales rows. Encodes categoricals. Handles missing CompetitionDistance and Promo2 fields."),
    ("03", "Feature Engineering", "Creates 30+ features: date decomposition (Year/Month/Day/Quarter), Fourier seasonal encodings, lag features (1,7,14,30 days), rolling means/stds (7,14,30), EMA trends, competition distance transforms."),
    ("04", "Train/Test Split", "Time-based 80/20 split to prevent data leakage. Training subsampled to 80K rows for computational efficiency while preserving temporal integrity."),
    ("05", "Model Training", "Trains 4 models: Ridge Regression, Random Forest, XGBoost, LightGBM. Each uses RandomizedSearchCV with TimeSeriesSplit cross-validation and 8 iterations of hyperparameter search."),
    ("06", "Model Selection", "Compares all models on RMSE, MAE, R², and MAPE. Automatically selects the best-performing model and saves it as best_model.pkl."),
    ("07", "Evaluation & Reports", "Generates Actual vs Predicted chart, residual analysis, feature importance plot, and model comparison bar charts. Produces HTML executive report."),
    ("08", "Forecasting", "Generates 30-day forward forecasts for top 10 stores using historical sales as lag/rolling seeds. Exports forecast.csv."),
]

for num, title, body in steps:
    st.markdown(f"""
    <div class="step-card">
        <div style="display:flex;align-items:flex-start;gap:16px;">
            <div class="step-num">{num}</div>
            <div>
                <div class="step-title">{title}</div>
                <div class="step-body">{body}</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ── Dashboard Pages ───────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 🖥️ Dashboard Pages")

pages = [
    ("🏠", "Home", "Executive KPI overview, revenue trends, top stores, model summary, download buttons"),
    ("🔮", "Sales Forecast", "Interactive store selection, configurable forecast horizon, confidence bands, CSV download"),
    ("📊", "Analytics", "6-tab EDA: Sales Trends, Monthly, Seasonal, Store Performance, Regional, Correlation"),
    ("🤖", "Model Performance", "Model cards, comparison charts, radar chart, Actual vs Predicted, residuals, feature importance"),
    ("💡", "Business Insights", "Growth analysis, seasonal patterns, promo analytics, forecast outlook, AI recommendations"),
    ("ℹ️", "About", "System documentation, tech stack, pipeline architecture, deployment guide"),
]

col1, col2 = st.columns(2)
for i, (icon, name, desc) in enumerate(pages):
    with (col1 if i % 2 == 0 else col2):
        st.markdown(f"""
        <div class="step-card" style="margin:6px 0;">
            <div style="font-size:1.2rem;font-weight:700;color:#4CC9F0;">{icon} {name}</div>
            <div style="font-size:0.85rem;color:#888;margin-top:4px;">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

# ── Dataset Info ──────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 📊 Dataset Information")

col_d1, col_d2 = st.columns(2)
with col_d1:
    train_path = ROOT / "dataset" / "train.csv"
    store_path = ROOT / "dataset" / "store.csv"
    st.markdown("""
    **Rossmann-Style Synthetic Dataset**
    
    Generated automatically when Kaggle data is unavailable.
    Statistically faithful to the real Rossmann Store Sales dataset with:
    """)
    
    items = [
        "200 stores across 4 store types (A, B, C, D)",
        "3 assortment levels (Basic, Extra, Extended)",
        "730 days of daily sales records (~2 years)",
        "Realistic promotional patterns (40% promo days)",
        "State & school holidays with sales adjustments",
        "Seasonal trends: Christmas boost, summer dip",
        "Competition distance & Promo2 metadata",
    ]
    for item in items:
        st.markdown(f"- {item}")

with col_d2:
    if train_path.exists():
        import pandas as pd
        try:
            df = pd.read_csv(train_path, nrows=5)
            st.markdown("**Sample Dataset (first 5 rows)**")
            st.dataframe(df, use_container_width=True, hide_index=True)
            
            # File stats
            size_mb = train_path.stat().st_size / 1024 / 1024
            store_size_mb = store_path.stat().st_size / 1024 / 1024
            st.markdown(f"""
            **File Statistics:**
            - `train.csv`: {size_mb:.1f} MB
            - `store.csv`: {store_size_mb:.2f} MB
            """)
        except:
            pass
    else:
        st.info("Dataset will be auto-generated when you run `python main.py`")

# ── Quick Start ───────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 🚀 Quick Start Guide")

col_q1, col_q2, col_q3 = st.columns(3)

with col_q1:
    st.markdown("""
    **Step 1: Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```
    Install all required Python packages including Streamlit, Plotly, XGBoost, LightGBM.
    """)

with col_q2:
    st.markdown("""
    **Step 2: Run ML Pipeline**
    ```bash
    python main.py
    ```
    This generates the dataset, trains all models (~3-5 min), evaluates performance, and exports reports.
    """)

with col_q3:
    st.markdown("""
    **Step 3: Launch Dashboard**
    ```bash
    streamlit run app.py
    ```
    Opens the interactive dashboard at `localhost:8501`. All pages are immediately accessible.
    """)

# ── Deployment ────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### ☁️ Deployment")

st.markdown("""
**Streamlit Cloud Deployment:**

1. Push project to GitHub
2. Visit [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repository
4. Set **Main file**: `app.py`
5. Click **Deploy** — Streamlit auto-installs `requirements.txt`

> **Note:** You'll need to commit model artifacts (`models/`, `reports/`, `dataset/`) or run `main.py` in a setup script.

**Local Network Deployment:**
```bash
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```
""")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center;padding:20px 0;">
    <div style="font-size:1.5rem;font-weight:800;background:linear-gradient(90deg,#4CC9F0,#F72585);
    -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
        Sales Forecasting & Business Intelligence System
    </div>
    <div style="color:#444;font-size:0.85rem;margin-top:8px;">
        Built with ❤️ using Python · Streamlit · Plotly · XGBoost · LightGBM
    </div>
    <div style="color:#333;font-size:0.75rem;margin-top:4px;">
        Production-Ready ML Platform · MIT License
    </div>
</div>
""", unsafe_allow_html=True)
