"""Shared premium CSS injector for all sub-pages."""

PREMIUM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; }
.stApp { background: linear-gradient(135deg, #050709 0%, #080b14 50%, #060810 100%) !important; }
section[data-testid="stSidebar"] {
    background: rgba(6,8,18,0.97) !important;
    backdrop-filter: blur(20px);
    border-right: 1px solid rgba(76,201,240,0.12) !important;
}
div[data-testid="metric-container"] {
    background: rgba(16,20,36,0.8) !important;
    border: 1px solid rgba(76,201,240,0.18) !important;
    border-radius: 16px !important; padding: 18px 22px !important;
    backdrop-filter: blur(12px);
    transition: transform 0.3s ease, box-shadow 0.3s ease, border-color 0.3s ease;
}
div[data-testid="metric-container"]:hover {
    transform: translateY(-4px) !important;
    box-shadow: 0 12px 40px rgba(76,201,240,0.2) !important;
    border-color: rgba(76,201,240,0.45) !important;
}
.gradient-title {
    font-size: 2.4rem; font-weight: 900;
    background: linear-gradient(90deg, #4CC9F0 0%, #7209B7 50%, #F72585 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    line-height: 1.2; letter-spacing: -0.3px;
}
.glass-card {
    background: rgba(14,18,32,0.75);
    border: 1px solid rgba(76,201,240,0.14);
    border-radius: 18px; padding: 24px;
    backdrop-filter: blur(14px);
    transition: border-color 0.3s, box-shadow 0.3s;
}
.glass-card:hover {
    border-color: rgba(76,201,240,0.32);
    box-shadow: 0 8px 36px rgba(76,201,240,0.1);
}
.neon-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, #4CC9F0, #7209B7, #F72585, transparent);
    margin: 20px 0; background-size: 200% 100%;
    animation: scanline 3s linear infinite;
}
@keyframes scanline {
    0%   { background-position: -100% 0; }
    100% { background-position: 200% 0; }
}
.badge { display:inline-block; padding:4px 12px; border-radius:20px; font-size:0.72rem; font-weight:700; text-transform:uppercase; letter-spacing:0.8px; }
.badge-green  { background:rgba(0,255,127,0.1); color:#00FF7F; border:1px solid rgba(0,255,127,0.3); }
.badge-blue   { background:rgba(76,201,240,0.1); color:#4CC9F0; border:1px solid rgba(76,201,240,0.3); }
.badge-purple { background:rgba(114,9,183,0.12); color:#b06ef3; border:1px solid rgba(114,9,183,0.3); }
.stTabs [data-baseweb="tab-list"] { background: rgba(10,12,20,0.8); border-radius:14px; padding:4px; backdrop-filter:blur(8px); }
.stTabs [data-baseweb="tab"] { color: #555; border-radius:10px; transition: all 0.2s; }
.stTabs [data-baseweb="tab"][aria-selected="true"] { background: linear-gradient(135deg,#1a1d2e,#1e2136); color:#4CC9F0; }
.stDownloadButton > button {
    background: linear-gradient(135deg,rgba(76,201,240,0.12),rgba(114,9,183,0.12)) !important;
    border: 1px solid rgba(76,201,240,0.28) !important; color:#4CC9F0 !important;
    border-radius:10px !important; transition: all 0.3s !important;
}
.stDownloadButton > button:hover {
    box-shadow: 0 6px 24px rgba(76,201,240,0.2) !important;
    transform: translateY(-2px) !important;
}
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: #0a0c14; }
::-webkit-scrollbar-thumb { background: #7209B7; border-radius: 3px; }
hr { border-color: rgba(76,201,240,0.08) !important; }
h1, h2, h3 { color: #d8e0f0 !important; }
</style>

<!-- Subtle floating particles for sub-pages -->
<canvas id="bg-canvas" style="position:fixed;top:0;left:0;width:100vw;height:100vh;z-index:0;pointer-events:none;opacity:0.6;"></canvas>
<script>
(function(){
    const c = document.getElementById('bg-canvas');
    if(!c) return;
    const ctx = c.getContext('2d');
    let W = c.width = window.innerWidth, H = c.height = window.innerHeight;
    window.addEventListener('resize',()=>{ W=c.width=window.innerWidth; H=c.height=window.innerHeight; });
    const pts = Array.from({length:55},()=>({
        x:Math.random()*W, y:Math.random()*H,
        r:Math.random()*1.5+0.3,
        vx:(Math.random()-0.5)*0.25, vy:(Math.random()-0.5)*0.25,
        c:['76,201,240','114,9,183','247,37,133'][Math.floor(Math.random()*3)],
        a:Math.random()*0.35+0.08,
    }));
    function frame(){
        ctx.clearRect(0,0,W,H);
        ctx.fillStyle='rgba(5,7,14,0.25)';
        ctx.fillRect(0,0,W,H);
        pts.forEach(p=>{
            p.x+=p.vx; p.y+=p.vy;
            if(p.x<0)p.x=W; if(p.x>W)p.x=0;
            if(p.y<0)p.y=H; if(p.y>H)p.y=0;
            ctx.beginPath();
            ctx.arc(p.x,p.y,p.r,0,Math.PI*2);
            ctx.fillStyle='rgba('+p.c+','+p.a+')';
            ctx.fill();
        });
        requestAnimationFrame(frame);
    }
    frame();
})();
</script>
<style>
section.main > div, .block-container { position:relative; z-index:1; }
</style>
"""

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(10,12,22,0.85)",
    font=dict(family="Inter", color="#c0c8e0"),
    xaxis=dict(gridcolor="rgba(76,201,240,0.07)", zerolinecolor="rgba(76,201,240,0.12)"),
    yaxis=dict(gridcolor="rgba(76,201,240,0.07)", zerolinecolor="rgba(76,201,240,0.12)"),
    margin=dict(l=20, r=20, t=45, b=20),
)

PALETTE = ["#4CC9F0","#F72585","#7209B7","#4361EE","#06d6a0","#ffd166","#ef476f","#118ab2"]
