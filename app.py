"""
app.py — Home / Executive Dashboard
Sales Forecasting & Business Intelligence System
Premium UI with animated particle background, schema-agnostic.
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
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

st.set_page_config(
    page_title="Sales Forecasting BI System",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Premium CSS + Animated Background ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; }

/* ── Animated particle canvas background ── */
.stApp {
    background: #050709 !important;
    overflow-x: hidden;
}

/* ── Particle canvas ── */
#particle-canvas {
    position: fixed;
    top: 0; left: 0;
    width: 100vw; height: 100vh;
    z-index: 0;
    pointer-events: none;
}

/* ── Ensure content sits above canvas ── */
section.main > div { position: relative; z-index: 1; }
section[data-testid="stSidebar"] { position: relative; z-index: 10; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: rgba(8, 10, 18, 0.95) !important;
    backdrop-filter: blur(20px);
    border-right: 1px solid rgba(76,201,240,0.15) !important;
}

/* ── Metric cards with glow ── */
div[data-testid="metric-container"] {
    background: rgba(22, 26, 46, 0.8) !important;
    border: 1px solid rgba(76,201,240,0.2) !important;
    border-radius: 16px !important;
    padding: 18px 22px !important;
    backdrop-filter: blur(12px);
    transition: transform 0.3s ease, box-shadow 0.3s ease, border-color 0.3s ease;
}
div[data-testid="metric-container"]:hover {
    transform: translateY(-4px) !important;
    box-shadow: 0 12px 40px rgba(76,201,240,0.25) !important;
    border-color: rgba(76,201,240,0.5) !important;
}

/* ── Plotly charts ── */
.js-plotly-plot .plotly { border-radius: 16px; }

/* ── Gradient title ── */
.gradient-title {
    font-size: 3rem; font-weight: 900;
    background: linear-gradient(90deg, #4CC9F0 0%, #7209B7 45%, #F72585 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    line-height: 1.15; letter-spacing: -0.5px;
    animation: titlePulse 4s ease-in-out infinite;
}
@keyframes titlePulse {
    0%, 100% { filter: brightness(1); }
    50%       { filter: brightness(1.2); }
}

.subtitle { color: #6b7a99; font-size: 1.05rem; margin-top: 8px; }

/* ── Badges ── */
.badge { display:inline-block; padding:5px 14px; border-radius:20px; font-size:0.75rem; font-weight:700; text-transform:uppercase; letter-spacing:0.8px; }
.badge-green  { background:rgba(0,255,127,0.12); color:#00FF7F; border:1px solid rgba(0,255,127,0.35); }
.badge-blue   { background:rgba(76,201,240,0.12); color:#4CC9F0; border:1px solid rgba(76,201,240,0.35); }
.badge-purple { background:rgba(114,9,183,0.15); color:#b06ef3; border:1px solid rgba(114,9,183,0.35); }

/* ── Glowing section cards ── */
.glass-card {
    background: rgba(16, 20, 36, 0.75);
    border: 1px solid rgba(76,201,240,0.15);
    border-radius: 20px; padding: 28px;
    backdrop-filter: blur(16px);
    transition: border-color 0.3s, box-shadow 0.3s;
}
.glass-card:hover {
    border-color: rgba(76,201,240,0.35);
    box-shadow: 0 8px 40px rgba(76,201,240,0.1);
}

/* ── KPI hero ── */
.kpi-hero {
    background: rgba(14, 18, 32, 0.85);
    border: 1px solid rgba(76,201,240,0.2);
    border-radius: 18px; padding: 22px 28px;
    text-align: center; backdrop-filter: blur(16px);
    transition: transform 0.3s, box-shadow 0.3s;
}
.kpi-hero:hover {
    transform: translateY(-3px);
    box-shadow: 0 10px 35px rgba(76,201,240,0.2);
}
.kpi-value {
    font-size: 2.2rem; font-weight: 800;
    background: linear-gradient(90deg, #4CC9F0, #7209B7);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.kpi-label { font-size: 0.75rem; color: #555; text-transform: uppercase; letter-spacing: 1px; margin-top: 4px; }
.kpi-delta { font-size: 0.9rem; color: #4CC9F0; margin-top: 4px; }

/* ── Scrollbar styling ── */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: #0a0c14; }
::-webkit-scrollbar-thumb { background: #7209B7; border-radius: 3px; }

/* ── Animated divider ── */
.neon-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, #4CC9F0, #7209B7, #F72585, transparent);
    margin: 24px 0;
    animation: scanline 3s linear infinite;
    background-size: 200% 100%;
}
@keyframes scanline {
    0%   { background-position: -100% 0; }
    100% { background-position: 200% 0; }
}

/* ── Status indicator ── */
.status-dot {
    display: inline-block; width: 8px; height: 8px;
    border-radius: 50%; background: #00FF7F;
    margin-right: 6px;
    animation: pulse-dot 2s ease-in-out infinite;
}
@keyframes pulse-dot {
    0%, 100% { opacity: 1; transform: scale(1); }
    50%       { opacity: 0.5; transform: scale(1.3); }
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] { background: rgba(14,17,23,0.7); border-radius: 14px; padding: 4px; backdrop-filter: blur(8px); }
.stTabs [data-baseweb="tab"] { color: #666; border-radius: 10px; transition: all 0.2s; }
.stTabs [data-baseweb="tab"][aria-selected="true"] { background: linear-gradient(135deg,#1a1d2e,#1e2136); color: #4CC9F0; }

/* ── Download buttons ── */
.stDownloadButton > button {
    background: linear-gradient(135deg, rgba(76,201,240,0.15), rgba(114,9,183,0.15)) !important;
    border: 1px solid rgba(76,201,240,0.3) !important;
    color: #4CC9F0 !important; border-radius: 10px !important;
    transition: all 0.3s !important;
}
.stDownloadButton > button:hover {
    background: linear-gradient(135deg, rgba(76,201,240,0.3), rgba(114,9,183,0.3)) !important;
    box-shadow: 0 6px 24px rgba(76,201,240,0.2) !important;
    transform: translateY(-2px) !important;
}

hr { border-color: rgba(76,201,240,0.1) !important; }
</style>

<!-- Animated Particle Background -->
<canvas id="particle-canvas"></canvas>
<script>
(function() {
    const canvas = document.getElementById('particle-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');

    let W = canvas.width  = window.innerWidth;
    let H = canvas.height = window.innerHeight;

    window.addEventListener('resize', () => {
        W = canvas.width  = window.innerWidth;
        H = canvas.height = window.innerHeight;
    });

    // Colour palette: cyan, purple, pink
    const COLORS = ['rgba(76,201,240,', 'rgba(114,9,183,', 'rgba(247,37,133,', 'rgba(67,97,238,'];

    // ── Floating particles ──
    const N_PARTICLES = 90;
    const particles = Array.from({length: N_PARTICLES}, () => ({
        x:  Math.random() * W,
        y:  Math.random() * H,
        r:  Math.random() * 2 + 0.5,
        vx: (Math.random() - 0.5) * 0.35,
        vy: (Math.random() - 0.5) * 0.35,
        c:  COLORS[Math.floor(Math.random() * COLORS.length)],
        a:  Math.random() * 0.5 + 0.1,
    }));

    // ── Shooting stars ──
    const stars = [];
    function spawnStar() {
        stars.push({
            x: Math.random() * W,
            y: Math.random() * H * 0.5,
            len: Math.random() * 100 + 60,
            speed: Math.random() * 6 + 4,
            angle: Math.PI / 4 + (Math.random() - 0.5) * 0.3,
            life: 1.0,
            c: COLORS[Math.floor(Math.random() * COLORS.length)],
        });
    }
    setInterval(spawnStar, 2200);

    // ── Grid lines (data-grid effect) ──
    function drawGrid() {
        ctx.strokeStyle = 'rgba(76,201,240,0.025)';
        ctx.lineWidth = 0.5;
        const step = 60;
        for (let x = 0; x < W; x += step) {
            ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
        }
        for (let y = 0; y < H; y += step) {
            ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
        }
    }

    // ── Connection lines between nearby particles ──
    function drawConnections() {
        const MAX_DIST = 120;
        for (let i = 0; i < particles.length; i++) {
            for (let j = i+1; j < particles.length; j++) {
                const dx = particles[i].x - particles[j].x;
                const dy = particles[i].y - particles[j].y;
                const d  = Math.sqrt(dx*dx + dy*dy);
                if (d < MAX_DIST) {
                    const alpha = (1 - d/MAX_DIST) * 0.12;
                    ctx.strokeStyle = `rgba(76,201,240,${alpha})`;
                    ctx.lineWidth = 0.5;
                    ctx.beginPath();
                    ctx.moveTo(particles[i].x, particles[i].y);
                    ctx.lineTo(particles[j].x, particles[j].y);
                    ctx.stroke();
                }
            }
        }
    }

    function animate() {
        ctx.clearRect(0, 0, W, H);

        // Dark gradient base
        const grad = ctx.createRadialGradient(W/2, H/2, 0, W/2, H/2, Math.max(W,H)*0.7);
        grad.addColorStop(0, 'rgba(8,6,20,1)');
        grad.addColorStop(0.5, 'rgba(5,7,15,1)');
        grad.addColorStop(1, 'rgba(2,3,8,1)');
        ctx.fillStyle = grad;
        ctx.fillRect(0, 0, W, H);

        drawGrid();
        drawConnections();

        // Particles
        particles.forEach(p => {
            p.x += p.vx; p.y += p.vy;
            if (p.x < 0) p.x = W; if (p.x > W) p.x = 0;
            if (p.y < 0) p.y = H; if (p.y > H) p.y = 0;

            ctx.beginPath();
            ctx.arc(p.x, p.y, p.r, 0, Math.PI*2);
            ctx.fillStyle = p.c + p.a + ')';
            ctx.fill();

            // Glow
            const grd = ctx.createRadialGradient(p.x, p.y, 0, p.x, p.y, p.r*6);
            grd.addColorStop(0, p.c + (p.a*0.4) + ')');
            grd.addColorStop(1, p.c + '0)');
            ctx.beginPath();
            ctx.arc(p.x, p.y, p.r*6, 0, Math.PI*2);
            ctx.fillStyle = grd;
            ctx.fill();
        });

        // Shooting stars
        for (let i = stars.length-1; i >= 0; i--) {
            const s = stars[i];
            const tx = s.x + Math.cos(s.angle) * s.len * (1 - s.life);
            const ty = s.y + Math.sin(s.angle) * s.len * (1 - s.life);
            const ex = tx + Math.cos(s.angle) * s.speed;
            const ey = ty + Math.sin(s.angle) * s.speed;

            const grd = ctx.createLinearGradient(tx, ty, ex, ey);
            grd.addColorStop(0, s.c + '0)');
            grd.addColorStop(1, s.c + (s.life * 0.9) + ')');
            ctx.beginPath();
            ctx.moveTo(tx, ty);
            ctx.lineTo(ex, ey);
            ctx.strokeStyle = grd;
            ctx.lineWidth = 1.5;
            ctx.stroke();

            s.life -= 0.012;
            if (s.life <= 0) stars.splice(i, 1);
        }

        requestAnimationFrame(animate);
    }
    animate();
})();
</script>
""", unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(12,14,24,0.85)",
    font=dict(family="Inter", color="#c8d0e0"),
    xaxis=dict(gridcolor="rgba(76,201,240,0.08)", zerolinecolor="rgba(76,201,240,0.15)"),
    yaxis=dict(gridcolor="rgba(76,201,240,0.08)", zerolinecolor="rgba(76,201,240,0.15)"),
    margin=dict(l=20, r=20, t=45, b=20),
)
PALETTE = ["#4CC9F0","#F72585","#7209B7","#4361EE","#06d6a0","#ffd166","#ef476f","#118ab2"]


def fmt_num(n, prefix="", suffix=""):
    try:
        if n >= 1_000_000_000: return f"{prefix}{n/1_000_000_000:.2f}B{suffix}"
        if n >= 1_000_000:     return f"{prefix}{n/1_000_000:.2f}M{suffix}"
        if n >= 1_000:         return f"{prefix}{n/1_000:.1f}K{suffix}"
        return f"{prefix}{n:.1f}{suffix}"
    except Exception:
        return "—"


# ── Schema-aware data loading ─────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_all():
    schema_p = ROOT / "dataset" / "schema.json"
    proc_p   = ROOT / "dataset" / "processed_data.csv"
    raw_p    = ROOT / "dataset" / "raw_data.csv"
    meta_p   = ROOT / "models"  / "model_metadata.json"
    metr_p   = ROOT / "reports" / "model_metrics.csv"
    fc_p     = ROOT / "reports" / "forecast.csv"

    schema   = json.loads(schema_p.read_text(encoding="utf-8")) if schema_p.exists() else {}
    meta     = json.loads(meta_p.read_text(encoding="utf-8"))   if meta_p.exists()   else {}
    metrics  = pd.read_csv(metr_p) if metr_p.exists() else None
    forecast = pd.read_csv(fc_p)   if fc_p.exists()   else None

    src = proc_p if proc_p.exists() else (raw_p if raw_p.exists() else None)
    df  = pd.read_csv(src, low_memory=False) if src else None

    date_col   = schema.get("date_col",   "Date")
    target_col = schema.get("target_col", "Sales")

    if df is not None:
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        if target_col in df.columns:
            df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
            df = df[df[target_col] > 0].copy()

    # Ensure forecast date is parsed
    if forecast is not None:
        for col in forecast.columns:
            if "date" in col.lower():
                forecast[col] = pd.to_datetime(forecast[col], errors="coerce")
                break

    return schema, df, meta, metrics, forecast


schema, df, meta, metrics_df, forecast_df = load_all()

target_col  = schema.get("target_col",  "Sales")
date_col    = schema.get("date_col",    "Date")
entity_cols = schema.get("entity_cols", [])
best_model  = meta.get("best_model",    "")
pipeline_ready = metrics_df is not None

# Determine forecast column safely
def _get_fc_col(fdf):
    if fdf is None: return None
    if "ForecastedSales" in fdf.columns: return "ForecastedSales"
    for c in fdf.columns:
        if "forecast" in c.lower() or "predict" in c.lower(): return c
    nums = fdf.select_dtypes(include=[np.number]).columns.tolist()
    return nums[0] if nums else None


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:20px 0 12px;">
        <div style="font-size:2.8rem;filter:drop-shadow(0 0 12px rgba(76,201,240,0.6));">📈</div>
        <div style="font-size:1.1rem;font-weight:800;color:#4CC9F0;letter-spacing:0.5px;">Sales BI System</div>
        <div style="font-size:0.7rem;color:#444;margin-top:4px;letter-spacing:1px;">ADAPTIVE ML PLATFORM</div>
    </div>
    <div style="height:1px;background:linear-gradient(90deg,transparent,rgba(76,201,240,0.4),transparent);margin:8px 0 16px;"></div>
    """, unsafe_allow_html=True)

    st.markdown("**🧭 Navigation**")
    st.page_link("app.py",                          label="🏠 Home")
    st.page_link("pages/0_Data_Management.py",      label="📂 Data Management")
    st.page_link("pages/1_Forecast.py",             label="🔮 Sales Forecast")
    st.page_link("pages/2_Analytics.py",            label="📊 Analytics")
    st.page_link("pages/3_Model_Performance.py",    label="🤖 Model Performance")
    st.page_link("pages/4_Business_Insights.py",    label="💡 Business Insights")
    st.page_link("pages/5_About_Project.py",        label="ℹ️ About")

    st.markdown("<div style='height:1px;background:linear-gradient(90deg,transparent,rgba(76,201,240,0.3),transparent);margin:14px 0;'></div>", unsafe_allow_html=True)

    if meta:
        st.markdown("**🏆 Active Model**")
        bm = meta.get("best_model","—")
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(f"<span class='badge badge-green'>{bm}</span>", unsafe_allow_html=True)
        with col_b:
            r2 = meta.get("metrics",{}).get(bm,{}).get("r2","")
            if r2: st.markdown(f"<span style='color:#4CC9F0;font-size:0.8rem;font-weight:700;'>R²={float(r2):.3f}</span>", unsafe_allow_html=True)
        ts = meta.get("timestamp","")
        if ts: st.caption(f"🕐 {ts}")
        ntr = meta.get("n_train",""); nte = meta.get("n_test","")
        if ntr: st.caption(f"Train: {ntr:,}  Test: {nte:,}")

    if schema:
        st.markdown("<div style='height:1px;background:linear-gradient(90deg,transparent,rgba(76,201,240,0.3),transparent);margin:14px 0;'></div>", unsafe_allow_html=True)
        st.caption(f"🎯 Target: `{target_col}`")
        st.caption(f"📅 Date: `{date_col}`")
        if entity_cols:
            st.caption(f"🗂️ Groups: {', '.join(entity_cols)}")

    st.markdown("<div style='height:1px;background:linear-gradient(90deg,transparent,rgba(76,201,240,0.3),transparent);margin:14px 0;'></div>", unsafe_allow_html=True)
    st.caption("⚡ Sales Forecasting System v2.0")


# ══════════════════════════════════════════════════════════════════════════════
# HERO HEADER
# ══════════════════════════════════════════════════════════════════════════════
col_title, col_status = st.columns([3, 1])
with col_title:
    st.markdown("""
    <p class="gradient-title">📈 Sales Forecasting<br>&amp; Business Intelligence</p>
    <p class="subtitle">Executive Dashboard · Adaptive ML · Works with any sales dataset · Real-time insights</p>
    """, unsafe_allow_html=True)
with col_status:
    st.markdown("<br><br>", unsafe_allow_html=True)
    if pipeline_ready:
        st.markdown("<span class='badge badge-green'><span class='status-dot'></span>Live</span>",
                    unsafe_allow_html=True)
        if best_model:
            st.markdown(f"<span class='badge badge-blue'>🏆 {best_model}</span>",
                        unsafe_allow_html=True)
    else:
        st.markdown("<span class='badge badge-purple'>⚙ Setup Required</span>",
                    unsafe_allow_html=True)

st.markdown('<div class="neon-divider"></div>', unsafe_allow_html=True)

# ── Onboarding ────────────────────────────────────────────────────────────────
if not pipeline_ready or df is None:
    st.markdown("""
    <div class="glass-card">
    <h3 style="color:#4CC9F0;margin-top:0;">👋 Welcome! Get started in 3 steps</h3>
    <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:16px;margin-top:16px;">
        <div style="background:rgba(76,201,240,0.06);border:1px solid rgba(76,201,240,0.2);border-radius:12px;padding:16px;">
            <div style="font-size:1.8rem;">📂</div>
            <div style="font-weight:700;color:#4CC9F0;margin:8px 0 4px;">Step 1</div>
            <div style="color:#888;font-size:0.85rem;">Go to <b style="color:#ccc;">Data Management</b> → Upload your sales CSV</div>
        </div>
        <div style="background:rgba(114,9,183,0.06);border:1px solid rgba(114,9,183,0.2);border-radius:12px;padding:16px;">
            <div style="font-size:1.8rem;">🧬</div>
            <div style="font-weight:700;color:#b06ef3;margin:8px 0 4px;">Step 2</div>
            <div style="color:#888;font-size:0.85rem;">Define Schema — pick target, date &amp; entity columns</div>
        </div>
        <div style="background:rgba(247,37,133,0.06);border:1px solid rgba(247,37,133,0.2);border-radius:12px;padding:16px;">
            <div style="font-size:1.8rem;">🚀</div>
            <div style="font-weight:700;color:#F72585;margin:8px 0 4px;">Step 3</div>
            <div style="color:#888;font-size:0.85rem;">Train Models — 4 ML models train automatically</div>
        </div>
    </div>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# KPI CARDS — Schema-Aware
# ══════════════════════════════════════════════════════════════════════════════
if df is not None and target_col in df.columns:
    st.markdown("### 📊 Key Performance Indicators")

    total_val = df[target_col].sum()
    avg_val   = df[target_col].mean()
    n_records = len(df)

    # YoY growth
    yoy = None
    if date_col in df.columns:
        df["_yr"] = df[date_col].dt.year
        yearly = df.groupby("_yr")[target_col].sum()
        if len(yearly) >= 2:
            yrs = sorted(yearly.index)
            yoy = (yearly[yrs[-1]] - yearly[yrs[-2]]) / (yearly[yrs[-2]] + 1e-9) * 100
        df.drop(columns=["_yr"], inplace=True, errors="ignore")

    n_ent = None
    first_ent = entity_cols[0] if entity_cols else None
    if first_ent and first_ent in df.columns:
        n_ent = df[first_ent].nunique()
    elif "_entity_key" in df.columns:
        n_ent = df["_entity_key"].nunique()

    span_days = None
    if date_col in df.columns:
        span_days = (df[date_col].max() - df[date_col].min()).days

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.metric(f"💰 Total {target_col}", fmt_num(total_val),
                  delta=f"{yoy:+.1f}% YoY" if yoy is not None else None)
    with k2:
        ent_label = first_ent if first_ent else "Entities"
        st.metric(f"🗂️ {ent_label}s", f"{n_ent:,}" if n_ent else "—")
    with k3:
        st.metric(f"📈 Avg {target_col}", fmt_num(avg_val))
    with k4:
        st.metric("📋 Records", f"{n_records:,}")
    with k5:
        if span_days is not None:
            st.metric("📅 Date Span", f"{span_days} days")
        else:
            st.metric(f"🔝 Max {target_col}", fmt_num(df[target_col].max()))

    st.markdown('<div class="neon-divider"></div>', unsafe_allow_html=True)

    # ── Chart Row 1 ───────────────────────────────────────────────────────────
    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.markdown(f"#### 📈 {target_col} Trend Over Time")
        if date_col in df.columns:
            ts = df.groupby(date_col)[target_col].sum().reset_index().sort_values(date_col)
            if len(ts) > 300:
                ts = ts.set_index(date_col)[target_col].resample("W").sum().reset_index()
                ts.columns = [date_col, target_col]
            roll = max(4, len(ts) // 15)
            ts["_ma"] = ts[target_col].rolling(roll, min_periods=1).mean()

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=ts[date_col], y=ts[target_col],
                mode="lines", name=target_col,
                line=dict(color="rgba(76,201,240,0.4)", width=1.5),
                fill="tozeroy", fillcolor="rgba(76,201,240,0.04)",
            ))
            fig.add_trace(go.Scatter(
                x=ts[date_col], y=ts["_ma"],
                mode="lines", name=f"{roll}-pt MA",
                line=dict(color="#F72585", width=2.5),
            ))
            fig.update_layout(**PLOTLY_LAYOUT, height=320,
                              yaxis_tickformat=",.0f",
                              legend=dict(orientation="h", y=1.08, x=0, bgcolor="rgba(0,0,0,0)"))
            st.plotly_chart(fig, use_container_width=True)

    with col_right:
        if first_ent and first_ent in df.columns:
            st.markdown(f"#### 🗂️ {target_col} by {first_ent}")
            top_ent = df.groupby(first_ent)[target_col].sum().nlargest(8).reset_index()
            fig2 = go.Figure(go.Pie(
                labels=top_ent[first_ent].astype(str), values=top_ent[target_col],
                hole=0.55,
                marker=dict(colors=PALETTE[:len(top_ent)], line=dict(color="rgba(0,0,0,0.5)", width=2)),
                textinfo="label+percent",
                textfont=dict(size=11, color="#d0d8f0"),
            ))
            fig2.update_layout(
                **PLOTLY_LAYOUT, height=320,
                legend=dict(orientation="h", yanchor="bottom", y=-0.25, bgcolor="rgba(0,0,0,0)"),
            )
            st.plotly_chart(fig2, use_container_width=True)
        elif date_col in df.columns:
            st.markdown(f"#### 📅 Monthly {target_col}")
            df["_mo"] = df[date_col].dt.to_period("M").astype(str)
            monthly = df.groupby("_mo")[target_col].sum().reset_index().sort_values("_mo").tail(24)
            fig2 = go.Figure(go.Bar(
                x=monthly["_mo"], y=monthly[target_col],
                marker=dict(color=monthly[target_col],
                            colorscale=[[0,"#1a1d2e"],[0.5,"#7209B7"],[1,"#4CC9F0"]],
                            showscale=False),
            ))
            fig2.update_layout(**PLOTLY_LAYOUT, height=320,
                               yaxis_tickformat=",.0f", showlegend=False)
            st.plotly_chart(fig2, use_container_width=True)
            df.drop(columns=["_mo"], inplace=True, errors="ignore")

    # ── Chart Row 2 ───────────────────────────────────────────────────────────
    col_a, col_b = st.columns(2)

    with col_a:
        if date_col in df.columns:
            st.markdown(f"#### 📅 Avg {target_col} by Day of Week")
            df["_dow"] = df[date_col].dt.day_name()
            dow_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
            dow = df.groupby("_dow")[target_col].mean().reindex(dow_order).dropna().reset_index()
            fig3 = go.Figure(go.Bar(
                x=dow["_dow"], y=dow[target_col],
                marker=dict(color=dow[target_col],
                            colorscale=[[0,"#1a1d2e"],[0.5,"#4361EE"],[1,"#F72585"]],
                            showscale=False),
                text=dow[target_col].apply(lambda x: f"{x:,.0f}"),
                textposition="auto", textfont=dict(size=10, color="#d0d8f0"),
            ))
            fig3.update_layout(**PLOTLY_LAYOUT, height=300,
                               yaxis_tickformat=",.0f", showlegend=False)
            st.plotly_chart(fig3, use_container_width=True)
            df.drop(columns=["_dow"], inplace=True, errors="ignore")

    with col_b:
        if first_ent and first_ent in df.columns:
            st.markdown(f"#### 🏆 Top 10 {first_ent} by {target_col}")
            top10 = df.groupby(first_ent)[target_col].sum().nlargest(10).reset_index().sort_values(target_col)
            fig4 = go.Figure(go.Bar(
                x=top10[target_col], y=top10[first_ent].astype(str),
                orientation="h",
                marker=dict(color=top10[target_col],
                            colorscale=[[0,"#1a1d2e"],[0.5,"#7209B7"],[1,"#4CC9F0"]],
                            showscale=False),
                text=top10[target_col].apply(lambda x: fmt_num(x)),
                textposition="auto", textfont=dict(size=10, color="#d0d8f0"),
            ))
            fig4.update_layout(**PLOTLY_LAYOUT, height=300,
                               xaxis_tickformat=",.0f", showlegend=False)
            st.plotly_chart(fig4, use_container_width=True)
        elif date_col in df.columns:
            st.markdown(f"#### 📊 Quarterly {target_col}")
            df["_q"] = df[date_col].dt.to_period("Q").astype(str)
            qtly = df.groupby("_q")[target_col].sum().reset_index().sort_values("_q").tail(12)
            fig4 = go.Figure(go.Bar(
                x=qtly["_q"], y=qtly[target_col],
                marker=dict(color=PALETTE[:len(qtly)]),
                text=qtly[target_col].apply(lambda x: fmt_num(x)),
                textposition="auto", textfont=dict(size=10),
            ))
            fig4.update_layout(**PLOTLY_LAYOUT, height=300,
                               yaxis_tickformat=",.0f", showlegend=False)
            st.plotly_chart(fig4, use_container_width=True)
            df.drop(columns=["_q"], inplace=True, errors="ignore")


# ══════════════════════════════════════════════════════════════════════════════
# MODEL PERFORMANCE SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
if metrics_df is not None:
    st.markdown('<div class="neon-divider"></div>', unsafe_allow_html=True)
    st.markdown("### 🤖 Model Performance Overview")
    col_m1, col_m2 = st.columns([2, 3])

    with col_m1:
        best_row = metrics_df.sort_values("RMSE").iloc[0]
        r2_pct   = float(best_row["R2"]) * 100
        st.markdown(f"""
        <div class="glass-card">
        <div style="font-size:0.75rem;color:#555;text-transform:uppercase;letter-spacing:1.5px;margin-bottom:8px;">🏆 Best Model</div>
        <div style="font-size:2.2rem;font-weight:900;color:#4CC9F0;margin:6px 0;">{best_row['Model']}</div>
        <div style="display:flex;gap:14px;flex-wrap:wrap;margin-top:16px;">
            <div style="flex:1;min-width:80px;background:rgba(247,37,133,0.08);border-radius:10px;padding:10px;text-align:center;">
                <div style="color:#777;font-size:0.65rem;text-transform:uppercase;letter-spacing:1px;">RMSE</div>
                <div style="font-size:1.3rem;font-weight:800;color:#F72585;">{best_row['RMSE']:,.0f}</div>
            </div>
            <div style="flex:1;min-width:80px;background:rgba(114,9,183,0.08);border-radius:10px;padding:10px;text-align:center;">
                <div style="color:#777;font-size:0.65rem;text-transform:uppercase;letter-spacing:1px;">MAE</div>
                <div style="font-size:1.3rem;font-weight:800;color:#b06ef3;">{best_row['MAE']:,.0f}</div>
            </div>
            <div style="flex:1;min-width:80px;background:rgba(76,201,240,0.08);border-radius:10px;padding:10px;text-align:center;">
                <div style="color:#777;font-size:0.65rem;text-transform:uppercase;letter-spacing:1px;">R²</div>
                <div style="font-size:1.3rem;font-weight:800;color:#4CC9F0;">{best_row['R2']:.4f}</div>
            </div>
            <div style="flex:1;min-width:80px;background:rgba(67,97,238,0.08);border-radius:10px;padding:10px;text-align:center;">
                <div style="color:#777;font-size:0.65rem;text-transform:uppercase;letter-spacing:1px;">MAPE</div>
                <div style="font-size:1.3rem;font-weight:800;color:#4361EE;">{best_row['MAPE']:.2f}%</div>
            </div>
        </div>
        <div style="margin-top:18px;">
            <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
                <span style="color:#888;font-size:0.75rem;">Accuracy (R²)</span>
                <span style="color:#4CC9F0;font-size:0.75rem;font-weight:700;">{r2_pct:.1f}%</span>
            </div>
            <div style="height:6px;background:rgba(255,255,255,0.06);border-radius:3px;overflow:hidden;">
                <div style="height:100%;width:{r2_pct:.1f}%;background:linear-gradient(90deg,#4CC9F0,#7209B7);border-radius:3px;transition:width 1s;"></div>
            </div>
        </div>
        <div style="margin-top:12px;color:#444;font-size:0.75rem;">
            Predicting: <span style="color:#4CC9F0;">{target_col}</span> &nbsp;·&nbsp;
            {meta.get('timestamp','—')}
        </div>
        </div>
        """, unsafe_allow_html=True)

    with col_m2:
        # All models comparison
        colors_m = ["#4CC9F0","#4361EE","#F72585","#7209B7","#06d6a0","#ffd166"]
        fig_m = go.Figure()
        for i, (_, row) in enumerate(metrics_df.iterrows()):
            fig_m.add_trace(go.Bar(
                name=row["Model"],
                x=["RMSE","MAE","MAPE"],
                y=[row["RMSE"], row["MAE"], row["MAPE"]],
                marker_color=colors_m[i % len(colors_m)],
            ))
        fig_m.update_layout(**PLOTLY_LAYOUT, height=290, barmode="group",
                            legend=dict(orientation="h", y=-0.28, bgcolor="rgba(0,0,0,0)"),
                            yaxis_tickformat=",.0f")
        st.plotly_chart(fig_m, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# FORECAST PREVIEW
# ══════════════════════════════════════════════════════════════════════════════
fc_col = _get_fc_col(forecast_df)
if forecast_df is not None and not forecast_df.empty and fc_col:
    # Find the date column in forecast_df
    fc_date_col = date_col if date_col in forecast_df.columns else None
    if fc_date_col is None:
        for c in forecast_df.columns:
            if pd.api.types.is_datetime64_any_dtype(forecast_df[c]) or "date" in c.lower():
                fc_date_col = c
                break

    if fc_date_col:
        st.markdown('<div class="neon-divider"></div>', unsafe_allow_html=True)
        st.markdown("### 🔮 30-Day Sales Forecast Preview")

        agg_fc = (forecast_df.groupby(fc_date_col)[fc_col]
                  .sum().reset_index().sort_values(fc_date_col))

        fig_fc = go.Figure()
        # Confidence band (±10%)
        fig_fc.add_trace(go.Scatter(
            x=pd.concat([agg_fc[fc_date_col], agg_fc[fc_date_col][::-1]]),
            y=pd.concat([agg_fc[fc_col]*1.1, (agg_fc[fc_col]*0.9)[::-1]]),
            fill="toself", fillcolor="rgba(247,37,133,0.07)",
            line=dict(color="rgba(0,0,0,0)"),
            hoverinfo="skip", name="±10% Band",
        ))
        fig_fc.add_trace(go.Scatter(
            x=agg_fc[fc_date_col], y=agg_fc[fc_col],
            mode="lines+markers",
            line=dict(color="#F72585", width=3),
            marker=dict(size=7, color="#F72585",
                        line=dict(color="#fff", width=1.5)),
            fill="tozeroy", fillcolor="rgba(247,37,133,0.05)",
            name=f"Forecast {target_col}",
        ))
        fig_fc.update_layout(
            **PLOTLY_LAYOUT, height=300, showlegend=True,
            legend=dict(orientation="h", y=1.08, bgcolor="rgba(0,0,0,0)"),
            xaxis_title="Date", yaxis_title=f"Forecasted {target_col}",
            yaxis_tickformat=",.0f",
        )
        st.plotly_chart(fig_fc, use_container_width=True)

        fc1, fc2, fc3 = st.columns(3)
        with fc1: st.metric("🔮 Total Forecast",  fmt_num(agg_fc[fc_col].sum()))
        with fc2: st.metric("📈 Daily Average",    fmt_num(agg_fc[fc_col].mean()))
        with fc3: st.metric("🔝 Peak Day",         fmt_num(agg_fc[fc_col].max()))


# ══════════════════════════════════════════════════════════════════════════════
# DOWNLOADS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="neon-divider"></div>', unsafe_allow_html=True)
st.markdown("### 📥 Downloads")
dcol1, dcol2, dcol3 = st.columns(3)

with dcol1:
    rp = ROOT / "reports" / "executive_report.html"
    if rp.exists():
        st.download_button("📄 Executive Report (HTML)", data=open(rp,"rb").read(),
                           file_name="executive_report.html", mime="text/html",
                           use_container_width=True)
    else:
        st.button("📄 Report Not Generated", disabled=True, use_container_width=True)

with dcol2:
    fp = ROOT / "reports" / "forecast.csv"
    if fp.exists():
        st.download_button("📊 Forecast Data (CSV)", data=open(fp,"rb").read(),
                           file_name="forecast.csv", mime="text/csv",
                           use_container_width=True)
    else:
        st.button("📊 Train models first", disabled=True, use_container_width=True)

with dcol3:
    mp = ROOT / "reports" / "model_metrics.csv"
    if mp.exists():
        st.download_button("📈 Model Metrics (CSV)", data=open(mp,"rb").read(),
                           file_name="model_metrics.csv", mime="text/csv",
                           use_container_width=True)
    else:
        st.button("📈 Train models first", disabled=True, use_container_width=True)

st.markdown("""
<br>
<div style="text-align:center;color:rgba(255,255,255,0.1);font-size:0.75rem;letter-spacing:1px;">
    SALES FORECASTING &amp; BI SYSTEM &nbsp;·&nbsp; ADAPTIVE ML &nbsp;·&nbsp;
    STREAMLIT + PLOTLY + SKLEARN + XGBOOST + LIGHTGBM
</div>
""", unsafe_allow_html=True)
