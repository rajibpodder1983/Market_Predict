import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime, date
import textwrap
import requests
import json
import os
import warnings
warnings.filterwarnings("ignore")

# ── Load .env if present (keeps API key out of code) ─────────────────────────
_env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
if os.path.exists(_env_path):
    for _line in open(_env_path):
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip())

# ── Confidence Agent (background AI scorer) ───────────────────────────────────
try:
    from confidence_agent import score_tickers_background, load_scores as load_confidence_scores
    AGENT_AVAILABLE = True
except Exception:
    AGENT_AVAILABLE = False
    def load_confidence_scores(): return {}
    def score_tickers_background(tickers, on_done=None): pass

PREDICTIONS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "predictions")

def html(s: str):
    """Dedent + strip a multi-line HTML string then render it."""
    st.markdown(textwrap.dedent(s).strip(), unsafe_allow_html=True)


@st.cache_data(ttl=8)
def get_live_prices(tickers: list) -> dict:
    """Batch fetch live prices for multiple tickers in one request."""
    if not tickers:
        return {}
    syms = ",".join(tickers)
    try:
        r = requests.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{syms}"
            "?interval=1m&range=1d",
            headers={"User-Agent": "Mozilla/5.0"}, timeout=6)
        results = r.json().get("chart", {}).get("result") or []
        out = {}
        for res in results:
            meta = res.get("meta", {})
            sym  = meta.get("symbol", "")
            p    = meta.get("regularMarketPrice")
            if sym and p:
                out[sym.upper()] = float(p)
        return out
    except Exception:
        # Fallback: individual calls (get_live_price defined below)
        out = {}
        for t in tickers:
            try:
                r2 = requests.get(
                    f"https://query1.finance.yahoo.com/v8/finance/chart/{t}?interval=1m&range=1d",
                    headers={"User-Agent": "Mozilla/5.0"}, timeout=4)
                meta2 = r2.json().get("chart", {}).get("result", [{}])[0].get("meta", {})
                p2 = meta2.get("regularMarketPrice")
                if p2:
                    out[t.upper()] = float(p2)
            except Exception:
                pass
        return out


@st.cache_data(ttl=8)
def get_live_price(ticker: str) -> float:
    """
    Fetch the most current price using Yahoo's v8 chart API directly —
    the same endpoint Yahoo Finance website uses. Returns prices within
    seconds of Robinhood, much faster than yf.download or fast_info.
    Cascade: v8 chart → fast_info → 1m download → 5m download.
    """
    # Primary: Yahoo v8 chart meta (fastest, same feed as yahoo.com)
    try:
        r = requests.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
            "?interval=1m&range=1d",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=4)
        meta = r.json().get("chart", {}).get("result", [{}])[0].get("meta", {})
        p = meta.get("regularMarketPrice")
        if p and float(p) > 0:
            return float(p)
    except Exception:
        pass
    # Fallback 1: yfinance fast_info
    try:
        p = getattr(yf.Ticker(ticker).fast_info, "last_price", None)
        if p and float(p) > 0:
            return float(p)
    except Exception:
        pass
    # Fallback 2: 1-min bar
    try:
        df = yf.download(ticker, period="1d", interval="1m",
                         auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.dropna()
        if not df.empty:
            return float(df["Close"].iloc[-1])
    except Exception:
        pass
    # Fallback 3: 5-min bar
    try:
        df = yf.download(ticker, period="1d", interval="5m",
                         auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.dropna()
        if not df.empty:
            return float(df["Close"].iloc[-1])
    except Exception:
        pass
    return 0.0

st.set_page_config(
    page_title="US Stock Market Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── AI Agent Toggle — shown once per session as a startup popup ───────────────
if "agent_toggle_set" not in st.session_state:
    st.session_state["agent_enabled"] = True   # default ON
    st.session_state["agent_toggle_set"] = False

if not st.session_state["agent_toggle_set"]:
    # Darken entire page behind popup
    st.markdown("""
<style>
div[data-testid="stVerticalBlock"]:has(> div > div[data-testid="stVerticalBlock"] > .agent-popup) {
    filter: blur(2px);
}
</style>""", unsafe_allow_html=True)

    with st.container():
        st.markdown("<div class='agent-popup'></div>", unsafe_allow_html=True)
        _, mid, _ = st.columns([1, 2, 1])
        with mid:
            st.markdown("""
<div style='background:#1e2235;border:2px solid #6272a4;border-radius:16px;
            padding:32px 36px;text-align:center;box-shadow:0 8px 40px rgba(0,0,0,0.7);
            margin-top:80px'>
  <div style='font-size:2.2rem;margin-bottom:8px'>🤖</div>
  <div style='font-size:1.3rem;font-weight:800;color:#c5cae9;margin-bottom:8px'>
    AI Confidence Agent</div>
  <div style='font-size:0.9rem;color:#7a82a8;line-height:1.6;margin-bottom:20px'>
    The agent mines live news for each stock in the Day Trade scanner<br>
    and gives an <b style='color:#4caf82'>AI confidence score (0–100)</b> in the background.<br><br>
    <span style='color:#5a6080;font-size:0.8rem'>
      Uses Claude Haiku · ~0.4¢ per scan · Requires ANTHROPIC_API_KEY
    </span>
  </div>
</div>""", unsafe_allow_html=True)

            # Toggle
            agent_on = st.toggle(
                "Enable AI Confidence Scoring",
                value=True,
                key="agent_startup_toggle",
                help="You can change this any time in the sidebar."
            )

            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
            col1, col2 = st.columns(2)
            with col1:
                if st.button("✅ Confirm & Launch", type="primary", use_container_width=True):
                    st.session_state["agent_enabled"]     = agent_on
                    st.session_state["agent_toggle_set"]  = True
                    st.rerun()
            with col2:
                if st.button("🚫 Launch Without Agent", use_container_width=True):
                    st.session_state["agent_enabled"]     = False
                    st.session_state["agent_toggle_set"]  = True
                    st.rerun()

    st.stop()   # block rest of app until user confirms


st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* ── Palette (low-contrast, easy on the eye)
       bg:        #16192a   card-bg:  #1e2235   card-alt: #222640
       border:    #2a2f4a   text:     #cdd2ee   muted:    #7a82a8
       label:     #5a6080   green:    #4caf82   red:      #e05c5c
       amber:     #c9924a   blue:     #6272a4   teal:     #3fa8a0
    ── */

    .main { background-color: #16192a; }

    .metric-card {
        background: #1e2235;
        border: 1px solid #2a2f4a; border-radius: 10px;
        padding: 14px 18px; text-align: center; transition: transform 0.18s;
    }
    .metric-card:hover { transform: translateY(-2px); background: #222640; }
    .metric-label { font-size: 0.7rem; color: #5a6080; text-transform: uppercase;
                    letter-spacing: 1px; margin-bottom: 4px; font-weight: 500; }
    .metric-value { font-size: 1.35rem; font-weight: 600; color: #cdd2ee; }

    .section-header {
        font-size: 1rem; font-weight: 600; color: #a8aece;
        border-left: 3px solid #6272a4; padding-left: 10px; margin: 8px 0 14px 0;
    }

    /* Prediction cards */
    .pred-card {
        background: #1e2235; border-radius: 12px;
        padding: 16px 18px; margin-bottom: 12px;
    }
    .pred-card-up   { border-left: 4px solid #4caf82; }
    .pred-card-down { border-left: 4px solid #e05c5c; }
    .pred-ticker { font-size: 1.2rem; font-weight: 700; color: #cdd2ee; }
    .pred-price  { font-size: 0.92rem; color: #7a82a8; }

    /* News items */
    .news-item {
        background: #1a1d30; border-radius: 7px;
        padding: 9px 13px; margin: 5px 0;
        border-left: 3px solid #2a2f4a;
    }
    .news-title { font-size: 0.86rem; color: #b0b8d8; font-weight: 500; line-height: 1.45; }
    .news-meta  { font-size: 0.73rem; color: #5a6080; margin-top: 3px; }
    .signal-bull { color: #4caf82; font-size: 0.73rem; font-weight: 600; }
    .signal-bear { color: #e05c5c; font-size: 0.73rem; font-weight: 600; }

    .score-bar-wrap { background: #232740; border-radius: 5px; height: 7px; margin: 6px 0; overflow: hidden; }
    .score-bar-fill { height: 7px; border-radius: 5px; }

    .stButton > button {
        background: #3a4270;
        color: #cdd2ee; border: 1px solid #4a5280; border-radius: 8px;
        padding: 8px 20px; font-weight: 600; transition: 0.18s;
    }
    .stButton > button:hover { background: #4a5280; }

    .badge {
        display: inline-block; border-radius: 5px;
        padding: 2px 9px; font-size: 0.72rem; font-weight: 600;
        margin-left: 8px; vertical-align: middle;
    }
    div[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }

    /* ── Day Trade Tab ── */
    .dt-card {
        background: #1e2235; border-radius: 12px;
        padding: 15px 17px; margin-bottom: 11px;
    }
    .dt-card-long  { border-left: 4px solid #4caf82; }
    .dt-card-short { border-left: 4px solid #e05c5c; }
    .dt-ticker { font-size: 1.2rem; font-weight: 700; color: #cdd2ee; }
    .dt-price  { font-size: 1.05rem; font-weight: 600; }
    .dt-tag {
        display: inline-block; border-radius: 4px;
        padding: 1px 7px; font-size: 0.68rem; font-weight: 600;
        margin: 2px 3px 2px 0; vertical-align: middle;
    }
    .tag-gap   { background:#21264a; color:#8892c8; border:1px solid #3a4270; }
    .tag-vol   { background:#1a2e2c; color:#3fa8a0; border:1px solid #2a4a48; }
    .tag-news  { background:#2a1e22; color:#c08090; border:1px solid #4a2a32; }
    .tag-penny { background:#2a2010; color:#c9924a; border:1px solid #4a3820; }
    .tag-momo  { background:#1a2a1a; color:#4caf82; border:1px solid #2a4a2a; }
    .tag-short { background:#2a1a1a; color:#e05c5c; border:1px solid #4a2a2a; }
    .level-row  { display:flex; gap:16px; margin:10px 0 6px 0; flex-wrap:wrap; }
    .level-box  { text-align:center; min-width:76px; }
    .level-lbl  { font-size:0.63rem; color:#5a6080; text-transform:uppercase; letter-spacing:1px; }
    .level-val  { font-size:1rem; font-weight:600; }
    .rr-pill {
        display:inline-block; background:#1a1d30; border-radius:20px;
        padding:3px 11px; font-size:0.78rem; color:#a8aece; margin-top:4px;
        border:1px solid #2a2f4a;
    }
    .strategy-label {
        font-size:0.7rem; color:#5a6080; text-transform:uppercase;
        letter-spacing:1px; margin-bottom:5px;
    }
    .gap-badge {
        font-size:0.82rem; font-weight:600; padding:2px 9px;
        border-radius:5px; display:inline-block;
    }

    /* Move projection panel */
    .move-panel {
        background:#1a1d30; border-radius:9px;
        padding:11px 13px; margin:10px 0 8px 0;
        border:1px solid #2a2f4a;
    }
    .move-panel-title {
        font-size:0.68rem; color:#5a6080; text-transform:uppercase;
        letter-spacing:1px; margin-bottom:9px;
    }
    .move-row { display:flex; align-items:center; margin-bottom:6px; gap:10px; }
    .move-lbl { font-size:0.7rem; color:#7a82a8; width:110px; flex-shrink:0; }
    .move-bar-track {
        flex:1; background:#232740; border-radius:3px;
        height:9px; overflow:hidden;
    }
    .move-bar-fill { height:9px; border-radius:3px; opacity:0.85; }
    .move-val   { font-size:0.8rem; font-weight:600; width:56px; text-align:right; flex-shrink:0; }
    .move-dollar{ font-size:0.7rem; color:#5a6080; width:64px; text-align:right; flex-shrink:0; }

    /* ── Stock Analyzer Tab ── */
    .anal-section {
        background:#1e2235; border-radius:12px;
        padding:16px 18px; margin-bottom:14px;
    }
    .anal-section-bull    { border-left:4px solid #4caf82; }
    .anal-section-bear    { border-left:4px solid #e05c5c; }
    .anal-section-neutral { border-left:4px solid #6272a4; }
    .anal-title { font-size:0.95rem; font-weight:600; color:#a8aece; margin-bottom:10px; }
    .verdict-box {
        border-radius:10px; padding:15px 18px; text-align:center; margin-bottom:14px;
    }
    .verdict-bull    { background:#172420; border:1px solid #4caf8240; }
    .verdict-bear    { background:#241818; border:1px solid #e05c5c40; }
    .verdict-neutral { background:#1a1d2e; border:1px solid #6272a440; }
    .verdict-label { font-size:0.72rem; color:#5a6080; text-transform:uppercase; letter-spacing:1px; }
    .verdict-text  { font-size:1.5rem; font-weight:700; margin:4px 0; }
    .verdict-sub   { font-size:0.82rem; color:#7a82a8; }
    .fund-grid { display:grid; grid-template-columns:1fr 1fr; gap:9px; }
    .fund-item { background:#1a1d30; border-radius:7px; padding:9px 12px; border:1px solid #2a2f4a; }
    .fund-key  { font-size:0.66rem; color:#5a6080; text-transform:uppercase; letter-spacing:1px; }
    .fund-val  { font-size:1rem; font-weight:600; color:#cdd2ee; margin-top:2px; }
    .fund-note { font-size:0.7rem; color:#7a82a8; margin-top:2px; }
    .horizon-bar-track {
        background:#232740; border-radius:5px; height:12px;
        overflow:hidden; margin:5px 0 2px 0;
    }
    .horizon-bar-fill { height:12px; border-radius:5px; opacity:0.8; }
    .reason-item {
        display:flex; align-items:flex-start; gap:9px;
        padding:7px 0; border-bottom:1px solid #222540;
        font-size:0.82rem; color:#b0b8d8; line-height:1.5;
    }
    .reason-icon { flex-shrink:0; font-size:0.95rem; }
    .ta-row {
        display:flex; justify-content:space-between; align-items:center;
        padding:6px 0; border-bottom:1px solid #1e2235; font-size:0.82rem;
    }
    .ta-key { color:#7a82a8; }
    .ta-val { font-weight:600; }

    /* ── Dynamic Live Picks Sections ── */
    .dt-section-ready {
        background: linear-gradient(135deg, #0d1f14 0%, #132010 100%);
        border: 2px solid #4caf82;
        border-radius: 14px;
        padding: 18px 20px;
        margin-bottom: 18px;
        box-shadow: 0 0 28px rgba(76,175,130,0.15);
    }
    .dt-section-watching {
        background: #1a1d2e;
        border: 1px solid rgba(201,146,74,0.4);
        border-radius: 14px;
        padding: 16px 18px;
        margin-bottom: 18px;
    }
    .dt-section-header {
        font-size: 1.05rem;
        font-weight: 800;
        letter-spacing: 0.5px;
        margin-bottom: 14px;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .dt-ready-pulse {
        display: inline-block;
        width: 11px; height: 11px;
        border-radius: 50%;
        background: #4caf82;
        flex-shrink: 0;
        animation: dt-pulse 1.5s infinite;
    }
    @keyframes dt-pulse {
        0%   { box-shadow: 0 0 0 0 rgba(76,175,130,0.8); }
        70%  { box-shadow: 0 0 0 9px rgba(76,175,130,0); }
        100% { box-shadow: 0 0 0 0 rgba(76,175,130,0); }
    }
    .skip-row {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 6px 4px;
        border-bottom: 1px solid #1e2235;
        font-size: 0.82rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Floating Refresh Button ───────────────────────────────────────────────────
components.html("""
<script>
(function() {
    var btn = document.createElement('button');
    btn.innerText = '🔄 Refresh';
    btn.style.cssText = [
        'position:fixed',
        'bottom:28px',
        'right:28px',
        'z-index:99999',
        'background:#3a4270',
        'color:#cdd2ee',
        'border:1px solid #6272a4',
        'border-radius:50px',
        'padding:10px 22px',
        'font-size:0.88rem',
        'font-weight:600',
        'cursor:pointer',
        'box-shadow:0 4px 18px rgba(0,0,0,0.5)',
        'font-family:Inter,sans-serif',
        'transition:background 0.18s'
    ].join(';');
    btn.onmouseover = function(){ this.style.background='#4a5280'; };
    btn.onmouseout  = function(){ this.style.background='#3a4270'; };
    btn.onclick = function(){ window.parent.location.reload(); };
    document.body.appendChild(btn);
})();
</script>
""", height=0)

# ── Trading Clock ─────────────────────────────────────────────────────────────
components.html("""
<script>
(function() {
    var OPEN_H=9, OPEN_M=30, CLOSE_H=16, CLOSE_M=0;
    var doc = window.parent.document;

    // Remove any old clock first
    var old = doc.getElementById('trading-clock');
    if (old) old.remove();

    var clock = doc.createElement('div');
    clock.id = 'trading-clock';
    clock.style.cssText = [
        'position:fixed','top:16px','right:28px','z-index:99999',
        'background:#1e2235','border:1px solid #2a2f4a','border-radius:10px',
        'padding:6px 16px','font-family:Inter,monospace,sans-serif',
        'font-size:0.82rem','color:#cdd2ee','box-shadow:0 2px 12px rgba(0,0,0,0.5)',
        'display:flex','flex-direction:column','align-items:center',
        'min-width:168px','line-height:1.4','cursor:default','user-select:none'
    ].join(';');
    doc.body.appendChild(clock);

    function pad(n){ return n<10?'0'+n:''+n; }

    function tick(){
        var now   = new Date();
        var etStr = now.toLocaleString('en-US',{timeZone:'America/New_York',
            hour:'2-digit',minute:'2-digit',second:'2-digit',hour12:false});
        var p = etStr.split(':');
        var h=parseInt(p[0]), m=parseInt(p[1]), s=parseInt(p[2]);
        var dow = now.toLocaleString('en-US',{timeZone:'America/New_York',weekday:'short'});
        var isWeekend = (dow==='Sat'||dow==='Sun');
        var tot=h*60+m, openT=OPEN_H*60+OPEN_M, closeT=CLOSE_H*60+CLOSE_M;
        var isOpen   = !isWeekend && tot>=openT && tot<closeT;
        var isPreMkt = !isWeekend && tot>=240   && tot<openT;
        var isAfter  = !isWeekend && tot>=closeT && tot<1200;

        var label,dot,bdr,bg,sub;
        if(isOpen){
            var rem=closeT-tot, rh=Math.floor(rem/60), rm=rem%60;
            label='🟢 MARKET OPEN'; dot='#4caf82'; bdr='#4caf82'; bg='rgba(76,175,130,0.08)';
            sub='Closes in '+rh+'h '+pad(rm)+'m';
        } else if(isPreMkt){
            var rem=openT-tot, rh=Math.floor(rem/60), rm=rem%60;
            label='🟡 PRE-MARKET'; dot='#c9924a'; bdr='#c9924a'; bg='rgba(201,146,74,0.08)';
            sub='Opens in '+rh+'h '+pad(rm)+'m';
        } else if(isAfter){
            label='🔵 AFTER HOURS'; dot='#6272a4'; bdr='#6272a4'; bg='rgba(98,114,164,0.08)';
            sub='Pre-market at 4:00 AM ET';
        } else {
            label='🔴 CLOSED'; dot='#e05c5c'; bdr='#2a2f4a'; bg='#1e2235';
            sub=isWeekend?'Opens Monday 9:30 AM ET':'Opens 9:30 AM ET';
        }
        clock.style.background  = bg;
        clock.style.borderColor = bdr;
        clock.innerHTML =
            '<div style="font-size:0.65rem;font-weight:700;color:'+dot+
            ';letter-spacing:1.2px;text-transform:uppercase">'+label+'</div>'+
            '<div style="font-size:1.1rem;font-weight:800;color:#cdd2ee;'+
            'letter-spacing:2px;font-family:monospace">'+
            pad(h)+':'+pad(m)+':'+pad(s)+' ET</div>'+
            '<div style="font-size:0.67rem;color:#7a82a8">'+sub+'</div>';
    }
    tick();
    setInterval(tick,1000);
})();
</script>
""", height=0)

# ── Ticker Lists ──────────────────────────────────────────────────────────────
WATCHLISTS = {
    "🏆 Dow Jones 30": [
        "AAPL","AMGN","AXP","BA","CAT","CRM","CSCO","CVX","DIS","DOW",
        "GS","HD","HON","IBM","INTC","JNJ","JPM","KO","MCD","MMM",
        "MRK","MSFT","NKE","PG","TRV","UNH","V","VZ","WMT","SHW"
    ],
    "🚀 Nasdaq 100 (Top 30)": [
        "AAPL","MSFT","NVDA","AMZN","META","TSLA","GOOGL","AVGO","ADBE",
        "COST","CSCO","NFLX","AMD","INTC","QCOM","INTU","AMGN","TXN","AMAT",
        "ISRG","MU","LRCX","KLAC","MRVL","PANW","REGN","CDNS","SNPS","ASML"
    ],
    "💰 S&P 500 (Large Cap)": [
        "AAPL","MSFT","AMZN","NVDA","GOOGL","META","TSLA","BRK-B","UNH","JNJ",
        "JPM","V","PG","XOM","MA","HD","CVX","ABBV","MRK","LLY",
        "PEP","KO","AVGO","TMO","COST","ACN","MCD","BAC","DHR","NEE"
    ],
    "🏦 Banking & Finance": [
        "JPM","BAC","WFC","GS","MS","C","BLK","AXP","USB","PNC",
        "TFC","SCHW","COF","BK","STT","FITB","KEY","RF","HBAN","CFG"
    ],
    "💻 Technology": [
        "AAPL","MSFT","NVDA","GOOGL","META","TSLA","AMZN","AMD","INTC","QCOM",
        "AVGO","AMAT","MU","LRCX","TXN","ADBE","CRM","ORCL","IBM","KLAC"
    ],
    "🏥 Healthcare": [
        "UNH","JNJ","LLY","PFE","ABBV","MRK","TMO","ABT","BMY","AMGN",
        "GILD","CVS","MDT","ISRG","DHR","REGN","VRTX","ZTS","BIIB","ILMN"
    ],
}

INDEX_TICKERS = {
    "S&P 500": "^GSPC",
    "Dow Jones": "^DJI",
    "Nasdaq": "^IXIC",
    "Russell 2000": "^RUT",
    "VIX": "^VIX",
}

# ── News Sentiment Signals ────────────────────────────────────────────────────
BULLISH_SIGNALS = {
    "beat": 3, "beats": 3, "earnings beat": 4, "revenue beat": 3, "beat estimates": 4,
    "record earnings": 4, "record revenue": 4, "record profit": 4, "record sales": 3,
    "raised guidance": 4, "raises guidance": 4, "guidance raised": 4, "raised outlook": 3,
    "raises outlook": 3, "positive outlook": 2,
    "upgrade": 3, "upgraded": 3, "buy rating": 3, "overweight": 2, "outperform": 2,
    "price target raised": 3, "target raised": 3, "target increase": 2,
    "acquisition": 2, "buyback": 3, "share repurchase": 3,
    "dividend increase": 3, "dividend hike": 3, "special dividend": 3,
    "fda approval": 5, "fda approved": 5, "fda clears": 4, "approved": 2,
    "surge": 2, "soar": 2, "jump": 2, "rally": 2, "gain": 1, "climbs": 2,
    "bullish": 2, "strong earnings": 3, "strong demand": 2,
    "partnership": 2, "contract win": 3, "new contract": 2, "major deal": 3,
    "market share gain": 3, "expansion": 1, "launches": 1,
    "ai demand": 3, "artificial intelligence growth": 2,
}

BEARISH_SIGNALS = {
    "miss": 3, "misses": 3, "earnings miss": 4, "revenue miss": 3, "missed estimates": 4,
    "below estimates": 3, "below expectations": 3, "disappoints": 3,
    "lowered guidance": 4, "guidance cut": 4, "guidance lowered": 4, "lowered outlook": 3,
    "lowers outlook": 3, "profit warning": 4, "earnings warning": 4,
    "downgrade": 3, "downgraded": 3, "sell rating": 3, "underperform": 2, "underweight": 2,
    "price target cut": 3, "target lowered": 3, "target cut": 3,
    "lawsuit": 3, "investigation": 3, "probe": 3, "recall": 3,
    "layoffs": 2, "job cuts": 2, "restructuring": 1, "mass layoff": 3,
    "bankruptcy": 5, "default": 4, "debt crisis": 4,
    "fda rejection": 5, "fda rejects": 5, "rejected": 3, "clinical failure": 4,
    "fall": 2, "drop": 2, "decline": 2, "plunge": 3, "tumble": 3, "slump": 2,
    "bearish": 2, "weak results": 3, "weak demand": 2, "disappointing": 2,
    "loss": 2, "losses": 2, "net loss": 3, "operating loss": 3,
    "fine": 2, "penalty": 2, "regulatory action": 3, "antitrust": 3,
    "supply chain issues": 2, "margin pressure": 2,
}

# ── Day Trade Universe ────────────────────────────────────────────────────────
# High-beta anchor tickers (always included — liquid, well-known movers)
@st.cache_data(ttl=300)   # refresh every 5 min — universe changes during trading day
def fetch_dynamic_universe() -> list:
    """
    Build a fully dynamic scan universe from live sources — no static lists.
    Sources (all run in parallel / fallback):
      1. yf.screen() EquityQuery — top movers by volume + % change
      2. Yahoo predefined screens — most_actives, small_cap_gainers, day_gainers
      3. NASDAQ screener API — top volume + top gainers
      4. Penny stock screener — price < $5, high volume
    Returns deduplicated list of tickers sorted by relevance.
    """
    symbols = {}   # ticker -> score (higher = more relevant)

    # ── Source 1: yf.screen — multiple passes, catches PBK-style stocks ──────
    _screen_queries = [
        # Large/mid movers
        ("and", [("gt","dayvolume",500_000), ("gt","percentchange",3.0),
                 ("btwn","intradayprice",5.0,500.0), ("eq","region","us")], 20),
        # Penny movers — standard threshold
        ("and", [("gt","dayvolume",200_000), ("gt","percentchange",10.0),
                 ("btwn","intradayprice",0.3,5.0),   ("eq","region","us")], 25),
        # Lower threshold catches 8–15% gap stocks with huge volume (e.g. PBK)
        ("and", [("gt","dayvolume",1_000_000), ("gt","percentchange",5.0),
                 ("btwn","intradayprice",0.3,20.0),  ("eq","region","us")], 22),
        # Extreme volume regardless of % (>5M vol = something happening)
        ("and", [("gt","dayvolume",5_000_000), ("gt","percentchange",1.0),
                 ("eq","region","us")], 18),
    ]
    for logic, conditions, score in _screen_queries:
        try:
            parts = [yf.EquityQuery(op, [field, val] if not isinstance(val, list)
                                   else [field] + val)
                     for op, field, val in
                     [(c[0], c[1], c[2]) for c in conditions]]
            q   = yf.EquityQuery(logic, parts)
            res = yf.screen(q, sortField="dayvolume", sortAsc=False, size=100)
            for row in (res.get("quotes") or []):
                sym = (row.get("symbol") or "").strip().upper()
                if sym and sym.isalpha():
                    symbols[sym] = symbols.get(sym, 0) + score
        except Exception:
            pass

    # ── Source 2: Yahoo predefined screens ───────────────────────────────────
    _predefined = [
        ("most_actives",       15),
        ("day_gainers",        20),
        ("small_cap_gainers",  25),
        ("aggressive_small_caps", 20),
    ]
    for name, score in _predefined:
        try:
            res = yf.screen(name, count=100)
            for row in (res.get("quotes") or []):
                sym = (row.get("symbol") or "").strip().upper()
                if sym and sym.isalpha():
                    symbols[sym] = symbols.get(sym, 0) + score
        except Exception:
            continue

    # ── Source 3: NASDAQ screener — top volume + top gainers ─────────────────
    _nasdaq_urls = [
        ("https://api.nasdaq.com/api/screener/stocks"
         "?tableonly=true&limit=100&offset=0&download=true", 15),
        ("https://api.nasdaq.com/api/quote/list-type/premarket", 20),
    ]
    for url, score in _nasdaq_urls:
        try:
            r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=8)
            rows = (r.json().get("data", {}) or {}).get("rows", []) or []
            for row in rows:
                sym = (row.get("symbol") or "").strip().upper()
                try:
                    pct = float((row.get("pctchange","0") or "0").replace("%",""))
                    vol = int(row.get("volume","0") or 0)
                except Exception:
                    pct = 0; vol = 0
                if sym and sym.isalpha() and vol > 50_000:
                    symbols[sym] = symbols.get(sym, 0) + score + (5 if abs(pct) > 5 else 0)
        except Exception:
            continue

    # ── Source 4: Finviz top gainers (no auth needed) ────────────────────────
    try:
        import re as _re
        r = requests.get(
            "https://finviz.com/screener.ashx?v=111&s=ta_topgainers"
            "&f=sh_avgvol_o100&ft=4&o=-change",
            headers={"User-Agent": "Mozilla/5.0"}, timeout=8)
        syms = _re.findall(r'quote\.ashx\?t=([A-Z]+)"', r.text)
        for sym in syms[:60]:
            symbols[sym] = symbols.get(sym, 0) + 20
    except Exception:
        pass

    # Sort by relevance score, return tickers
    sorted_syms = sorted(symbols, key=lambda s: symbols[s], reverse=True)
    return sorted_syms[:200]   # cap at 200 for performance


# ── Pre-Market Intelligence ────────────────────────────────────────────────────

@st.cache_data(ttl=3600)   # refresh every hour — earnings don't change mid-day
def fetch_earnings_calendar(days_ahead: int = 1) -> list:
    """
    Pull stocks reporting earnings today + tomorrow from Yahoo Finance
    earnings calendar. Returns list of dicts with ticker, company, time,
    eps_estimate so we know which gaps are catalyst-driven.
    """
    import zoneinfo
    et = zoneinfo.ZoneInfo("America/New_York")
    today = datetime.now(et).date()
    results = []

    for offset in range(days_ahead + 1):
        target = today + __import__("datetime").timedelta(days=offset)
        label  = "TODAY" if offset == 0 else "TOMORROW"
        try:
            url = (f"https://finance.yahoo.com/calendar/earnings"
                   f"?day={target.isoformat()}")
            r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=8)
            import re
            # Extract JSON embedded in the page
            m = re.search(r'"earningsCalendar":\s*(\[.*?\])\s*,\s*"[a-zA-Z]', r.text, re.DOTALL)
            if not m:
                # Try alternate extraction from root.App.main
                m2 = re.search(r'"rows":\s*(\[.*?\])\s*\}', r.text, re.DOTALL)
                raw_items = []
            else:
                try:
                    raw_items = json.loads(m.group(1))
                except Exception:
                    raw_items = []

            for item in raw_items[:50]:
                sym   = item.get("ticker","") or item.get("symbol","")
                if not sym:
                    continue
                results.append({
                    "ticker":       sym.upper(),
                    "company":      item.get("companyshortname", sym),
                    "time":         item.get("startdatetimetype","?"),   # BMO / AMC / TNS
                    "eps_est":      item.get("epsestimate",""),
                    "date_label":   label,
                    "date":         target.isoformat(),
                })
        except Exception:
            pass

    # Fallback: use yfinance per-ticker earnings dates for our universe
    if not results:
        all_tickers = fetch_dynamic_universe()
        for sym in all_tickers[:80]:
            try:
                cal = yf.Ticker(sym).calendar
                if cal is None:
                    continue
                # calendar is a dict with "Earnings Date" key
                ed = cal.get("Earnings Date", [])
                if not ed:
                    continue
                ed_date = ed[0].date() if hasattr(ed[0], "date") else None
                if ed_date and abs((ed_date - today).days) <= 1:
                    results.append({
                        "ticker":     sym,
                        "company":    sym,
                        "time":       "?",
                        "eps_est":    "",
                        "date_label": "TODAY" if ed_date == today else "TOMORROW",
                        "date":       ed_date.isoformat(),
                    })
            except Exception:
                continue

    return results


@st.cache_data(ttl=180)   # refresh every 3 min — pre-market prices change fast
def fetch_premarket_gaps(top_n: int = 40) -> list:
    """
    Fetch pre-market movers: biggest gap-up stocks before the open.
    Uses Finviz screener (no auth needed) + NASDAQ API as fallback.
    Returns list sorted by pre-market gap % descending.
    """
    results = []

    # ── Source 1: Finviz pre-market screener ──────────────────────────────────
    try:
        url = ("https://finviz.com/screener.ashx?v=111&s=ta_topgainers"
               "&f=sh_price_u20,sh_avgvol_o100&ft=4&o=-prechange")
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=8)
        import re
        # Extract ticker symbols and pre-market change from HTML table
        rows = re.findall(
            r'quote\.ashx\?t=([A-Z]+)".*?class="[^"]*">\s*([\d\.\-\+]+)%',
            r.text)
        for sym, pct_str in rows[:top_n]:
            try:
                results.append({"ticker": sym, "pm_gap_pct": float(pct_str),
                                 "source": "finviz"})
            except Exception:
                continue
    except Exception:
        pass

    # ── Source 2: NASDAQ most-active pre-market ───────────────────────────────
    if len(results) < 10:
        try:
            r2 = requests.get(
                "https://api.nasdaq.com/api/market-info/pre-market"
                "?type=gainers&assetClass=stocks",
                headers={"User-Agent": "Mozilla/5.0"}, timeout=8)
            rows2 = (r2.json().get("data", {}) or {}).get("rows", []) or []
            for row in rows2[:top_n]:
                sym = (row.get("symbol","") or "").strip().upper()
                try:
                    pct = float((row.get("percentChange","0") or "0")
                                .replace("%","").replace("+",""))
                except Exception:
                    pct = 0.0
                if sym and pct != 0:
                    if not any(x["ticker"] == sym for x in results):
                        results.append({"ticker": sym, "pm_gap_pct": pct,
                                        "source": "nasdaq"})
        except Exception:
            pass

    # ── Source 3: yfinance pre-market for known universe if still empty ───────
    if len(results) < 5:
        all_tickers = fetch_dynamic_universe()
        import zoneinfo
        et = zoneinfo.ZoneInfo("America/New_York")
        for sym in all_tickers:
            try:
                tk  = yf.Ticker(sym)
                inf = tk.fast_info
                pm_price    = getattr(inf, "pre_market_price", None)
                prev_close  = getattr(inf, "previous_close", None)
                if pm_price and prev_close and prev_close > 0:
                    gap = (pm_price - prev_close) / prev_close * 100
                    if gap >= 10:
                        results.append({"ticker": sym, "pm_gap_pct": round(gap, 1),
                                        "source": "yfinance", "pm_price": pm_price})
            except Exception:
                continue

    results.sort(key=lambda x: x.get("pm_gap_pct", 0), reverse=True)
    return results[:top_n]


def _is_premarket_window() -> bool:
    """True between 4:00 AM and 9:30 AM ET."""
    try:
        import zoneinfo
        et  = zoneinfo.ZoneInfo("America/New_York")
        now = datetime.now(et)
        total = now.hour * 60 + now.minute
        return 4 * 60 <= total < 9 * 60 + 30
    except Exception:
        return False


def _is_market_open() -> bool:
    """True between 9:30 AM and 4:00 PM ET, weekdays."""
    try:
        import zoneinfo
        et  = zoneinfo.ZoneInfo("America/New_York")
        now = datetime.now(et)
        if now.weekday() >= 5:
            return False
        total = now.hour * 60 + now.minute
        return 9 * 60 + 30 <= total < 16 * 60
    except Exception:
        return True



# ── Pump & Dump Radar ─────────────────────────────────────────────────────────

CHINA_CITIES = {
    "Shanghai","Beijing","Shenzhen","Hangzhou","Guangzhou","Chengdu",
    "Qingdao","Nanjing","Wuhan","Tianjin","Suzhou","Xiamen","Dongguan",
    "Foshan","Chongqing","Hong Kong","Taipei","Cayman Islands"
}

def _is_china_origin(info: dict) -> bool:
    country  = info.get("country", "") or ""
    city     = info.get("city", "") or ""
    currency = info.get("financialCurrency", "") or ""
    summary  = info.get("longBusinessSummary", "") or ""
    return (
        country in ("China", "Hong Kong") or
        city in CHINA_CITIES or
        currency == "CNY" or
        "People's Republic of China" in summary or
        "PRC" in summary
    )


@st.cache_data(ttl=300)   # refresh every 5 min
def fetch_pump_dump_candidates(top_n: int = 30) -> list:
    """
    Scan for pump-and-dump candidates using yf.screen() EquityQuery first
    (fast — no per-ticker downloads) then parallel .info for China/float data.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    symbols = set()

    # ── Source 1: yf.screen() — multiple passes to catch all movers ─────────
    _eq_passes = [
        # Pass 1: strong % movers, any size
        [("gt","dayvolume",200_000), ("gt","percentchange",15.0),
         ("btwn","intradayprice",0.5,500.0), ("eq","region","us")],
        # Pass 2: lower threshold catches PBK-style stocks (10–15% gap, huge volume)
        [("gt","dayvolume",1_000_000), ("gt","percentchange",8.0),
         ("btwn","intradayprice",0.3,20.0),  ("eq","region","us")],
        # Pass 3: extreme volume any % move (>5M vol is unusual regardless of %)
        [("gt","dayvolume",5_000_000), ("gt","percentchange",3.0),
         ("eq","region","us")],
        # Pass 4: penny stocks specifically — lower vol threshold
        [("gt","dayvolume",500_000),   ("gt","percentchange",10.0),
         ("btwn","intradayprice",0.1,5.0),   ("eq","region","us")],
    ]
    for conditions in _eq_passes:
        try:
            parts = [yf.EquityQuery(op, [field, val])
                     for op, field, val in conditions]
            q   = yf.EquityQuery("and", parts)
            res = yf.screen(q, sortField="dayvolume", sortAsc=False, size=100)
            for row in (res.get("quotes") or []):
                sym = (row.get("symbol") or "").strip().upper()
                if sym and sym.isalpha():
                    symbols.add(sym)
        except Exception:
            pass

    # ── Source 2: Yahoo predefined screens ───────────────────────────────────
    for screen_name in ("most_actives", "small_cap_gainers", "aggressive_small_caps"):
        try:
            res2 = yf.screen(screen_name, size=50)
            for row in (res2.get("quotes") or []):
                sym = (row.get("symbol") or "").strip().upper()
                if sym:
                    symbols.add(sym)
        except Exception:
            continue

    # ── Source 3: China micro-cap watchlist (always scan) ────────────────────
    CHINA_WATCHLIST = [
        "NTSC","AIXI","HOLO","SOS","CNEY","MDJH","RETO","CLPS","AEYE",
        "ACMR","EDTK","CIFS","GFAI","METX","GOTU","MBOT","CODA","TCBP",
        "EZGO","FTFT","KNDI","LKCO","CLEU","CHNR","HKIT","MLGO","NCTY",
        "BTBT","DPST","EAST","FEDU","HUYA","JMIA","MANU","MMYT","NVNI",
    ]
    symbols.update(CHINA_WATCHLIST)

    # ── Source 4: NASDAQ screener fallback ────────────────────────────────────
    try:
        r = requests.get(
            "https://api.nasdaq.com/api/screener/stocks"
            "?tableonly=true&limit=100&offset=0&download=true",
            headers={"User-Agent": "Mozilla/5.0"}, timeout=8)
        for row in (r.json().get("data", {}).get("rows", []) or []):
            sym = (row.get("symbol") or "").strip().upper()
            try:
                pct = float((row.get("pctchange") or "0").replace("%",""))
                vol = int(row.get("volume") or 0)
                prc = float((row.get("lastsale") or "0").replace("$",""))
            except Exception:
                continue
            if sym and abs(pct) >= 15 and vol > 100_000 and 0.5 <= prc <= 50:
                symbols.add(sym)
    except Exception:
        pass

    symbols = list(symbols)[:140]

    # ── Bulk OHLCV download ───────────────────────────────────────────────────
    try:
        bulk = yf.download(symbols, period="10d", interval="1d",
                           auto_adjust=True, progress=False, threads=True)
    except Exception:
        return []

    is_multi = isinstance(bulk.columns, pd.MultiIndex)

    # Pre-compute OHLCV per ticker — filter to active ones
    active = {}
    for sym in symbols:
        try:
            df = (bulk.xs(sym, level=1, axis=1).dropna()
                  if is_multi and sym in bulk.columns.get_level_values(1)
                  else bulk.dropna())
            if len(df) < 3:
                continue
            curr_close = float(df["Close"].iloc[-1])
            prev_close = float(df["Close"].iloc[-2])
            curr_open  = float(df["Open"].iloc[-1])
            curr_vol   = float(df["Volume"].iloc[-1])
            avg_vol    = float(df["Volume"].iloc[:-1].values[-10:].mean())
            gap_pct    = (curr_open - prev_close) / prev_close * 100 if prev_close else 0
            vol_ratio  = curr_vol / avg_vol if avg_vol > 0 else 1.0
            run_3d     = (curr_close / float(df["Close"].iloc[-4]) - 1)*100 if len(df)>=4 else 0
            run_5d     = (curr_close / float(df["Close"].iloc[-6]) - 1)*100 if len(df)>=6 else 0
            # Only keep stocks with unusual activity
            if vol_ratio >= 3 or abs(gap_pct) >= 15 or abs(run_3d) >= 30:
                active[sym] = dict(curr_close=curr_close, prev_close=prev_close,
                                   curr_open=curr_open, curr_vol=curr_vol,
                                   avg_vol=avg_vol, gap_pct=gap_pct,
                                   vol_ratio=vol_ratio, run_3d=run_3d, run_5d=run_5d)
        except Exception:
            continue

    # ── Parallel .info fetch for active tickers ───────────────────────────────
    def _fetch_info(sym):
        try:
            info = yf.Ticker(sym).info or {}
            return sym, info
        except Exception:
            return sym, {}

    info_map = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(_fetch_info, s): s for s in active}
        for f in as_completed(futs):
            sym, info = f.result()
            info_map[sym] = info

    # ── Score each candidate ──────────────────────────────────────────────────
    results = []
    for sym, v in active.items():
        info       = info_map.get(sym, {})
        float_sh   = info.get("floatShares") or info.get("impliedSharesOutstanding") or 0
        mkt_cap    = info.get("marketCap", 0) or 0
        shares_out = info.get("sharesOutstanding", 0) or 0
        company    = info.get("longName", sym)
        sector     = info.get("sector", "")
        country    = info.get("country", "")
        city       = info.get("city", "")
        is_china   = _is_china_origin(info)

        float_m        = float_sh / 1_000_000 if float_sh > 0 else 999
        float_rotation = v["curr_vol"] / float_sh if float_sh > 0 else 0

        score = 0
        if is_china:                   score += 30
        if float_m < 1:                score += 25
        elif float_m < 2:              score += 20
        elif float_m < 5:              score += 12
        elif float_m < 15:             score += 5
        if v["vol_ratio"] >= 50:       score += 20
        elif v["vol_ratio"] >= 20:     score += 15
        elif v["vol_ratio"] >= 10:     score += 10
        elif v["vol_ratio"] >= 5:      score += 5
        if v["gap_pct"] >= 100:        score += 15
        elif v["gap_pct"] >= 50:       score += 12
        elif v["gap_pct"] >= 20:       score += 8
        if v["run_3d"] >= 200:         score += 10
        elif v["run_3d"] >= 100:       score += 7
        elif v["run_3d"] >= 50:        score += 4
        if shares_out > 0 and float_sh > 0:
            lr = shares_out / float_sh
            if lr > 20:                score += 8
            elif lr > 10:              score += 4

        if score < 20:
            continue

        if float_rotation >= 3 or v["run_3d"] >= 300 or v["run_5d"] >= 500:
            stage = "LATE / DUMP RISK";    stage_clr = "#e05c5c"
        elif float_rotation >= 1 or v["run_3d"] >= 100 or v["vol_ratio"] >= 20:
            stage = "MID — RIDE CAREFULLY"; stage_clr = "#c9924a"
        else:
            stage = "EARLY — WATCH NOW";   stage_clr = "#4caf82"

        results.append({
            "ticker": sym, "company": company, "country": country,
            "city": city, "sector": sector, "is_china": is_china,
            "price":         round(v["curr_close"], 4 if v["curr_close"]<5 else 2),
            "gap_pct":       round(v["gap_pct"], 1),
            "vol_ratio":     round(v["vol_ratio"], 1),
            "run_3d":        round(v["run_3d"], 1),
            "run_5d":        round(v["run_5d"], 1),
            "float_m":       round(float_m, 2),
            "float_rotation":round(float_rotation, 2),
            "mkt_cap":       mkt_cap,
            "score":         min(score, 100),
            "stage":         stage,
            "stage_clr":     stage_clr,
        })

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_n]


@st.cache_data(ttl=300)
def fetch_pump_profile(ticker: str) -> dict:
    """Full profile + price history for a pump candidate."""
    out = {"ticker": ticker, "error": None}
    try:
        tk   = yf.Ticker(ticker)
        info = tk.info or {}

        hist_1y = tk.history(period="1y",  interval="1d")
        hist_5d = tk.history(period="5d",  interval="5m")

        if hist_1y.empty:
            out["error"] = "No data"
            return out

        curr = float(hist_1y["Close"].iloc[-1])
        dp   = 4 if curr < 5 else 2

        # Key metrics
        out.update({
            "name":         info.get("longName", ticker),
            "country":      info.get("country", ""),
            "city":         info.get("city", ""),
            "exchange":     info.get("exchange", ""),
            "sector":       info.get("sector", ""),
            "industry":     info.get("industry", ""),
            "summary":      (info.get("longBusinessSummary","") or "")[:400],
            "price":        curr,
            "dp":           dp,
            "mkt_cap":      info.get("marketCap", 0) or 0,
            "float_sh":     info.get("floatShares", 0) or 0,
            "shares_out":   info.get("sharesOutstanding", 0) or 0,
            "short_pct":    info.get("shortPercentOfFloat", 0) or 0,
            "hi52":         info.get("fiftyTwoWeekHigh", curr),
            "lo52":         info.get("fiftyTwoWeekLow", curr),
            "beta":         info.get("beta", 0) or 0,
            "is_china":     _is_china_origin(info),
            "hist_1y":      hist_1y,
            "hist_5d":      hist_5d,
            "news":         [_parse_news_item(n) for n in (tk.news or [])[:8]],
        })
    except Exception as e:
        out["error"] = str(e)[:80]
    return out


@st.cache_data(ttl=600)   # refresh every 10 min during market hours
def fetch_live_volume_movers(top_n: int = 60) -> list:
    """Pull today's top volume movers from NASDAQ screener — catches stocks
    like CAST that spike unexpectedly and aren't in any static list."""
    try:
        r = requests.get(
            "https://api.nasdaq.com/api/screener/stocks"
            "?tableonly=true&limit=25&offset=0&download=true",
            headers={"User-Agent": "Mozilla/5.0"}, timeout=10
        )
        rows = r.json().get("data", {}).get("rows", []) or []
        scored = []
        for s in rows:
            try:
                vol   = int(s.get("volume","0") or 0)
                price = float(s.get("lastsale","0").replace("$","") or 0)
                cap   = float(s.get("marketCap","0") or 0)
                pct   = float(s.get("pctchange","0").replace("%","") or 0)
                sym   = s.get("symbol","").strip()
                if not sym or price <= 0 or vol < 50_000:
                    continue
                # Score by volume × abs(% change) — biggest movers bubble up
                move_score = vol * abs(pct)
                scored.append((move_score, sym))
            except Exception:
                continue
        scored.sort(reverse=True)
        return [sym for _, sym in scored[:top_n]]
    except Exception:
        return []


MOMENTUM_SIGNALS  = ["surge","soar","spike","rally","breakout","short squeeze",
                     "halt","resumed trading","circuit","fda approval","fda approved",
                     "record","beat","upgrade","buy","strong buy","partnership","deal"]
REVERSAL_SIGNALS  = ["oversold","bounce","support","recovery","rebound","bottom"]
SHORT_SIGNALS     = ["miss","downgrade","recall","investigation","fda reject",
                     "loss","bankruptcy","debt","dilution","offering","secondary"]


@st.cache_data(ttl=180)
def fetch_daytrade_candidates(universe: list) -> pd.DataFrame:
    rows = []
    try:
        data = yf.download(
            universe, period="5d", interval="1d",
            auto_adjust=True, progress=False, threads=True
        )
    except Exception:
        return pd.DataFrame()

    is_multi = isinstance(data.columns, pd.MultiIndex)

    for ticker in universe:
        try:
            if is_multi:
                if ticker not in data.columns.get_level_values(1):
                    continue
                t_df = data.xs(ticker, level=1, axis=1).dropna()
            else:
                t_df = data.dropna()

            if len(t_df) < 3:
                continue

            closes   = t_df["Close"].values
            volumes  = t_df["Volume"].values
            curr_close  = float(closes[-1])
            prev_close  = float(closes[-2])
            prev2_close = float(closes[-3])
            curr_open   = float(t_df["Open"].iloc[-1])
            curr_high   = float(t_df["High"].iloc[-1])
            curr_low    = float(t_df["Low"].iloc[-1])
            curr_vol    = float(volumes[-1])
            # Exclude today from the average — compare today against prior days
            hist_vols   = volumes[:-1]
            avg_vol     = float(hist_vols[-10:].mean()) if len(hist_vols) >= 3 else float(hist_vols.mean())

            gap_pct     = (curr_open - prev_close) / prev_close * 100
            chg_pct     = (curr_close - prev_close) / prev_close * 100
            vol_ratio   = curr_vol / avg_vol if avg_vol > 0 else 1.0

            # ATR-based day range
            day_range_pct = (curr_high - curr_low) / prev_close * 100 if prev_close > 0 else 0
            # 3-day momentum
            momentum_3d = (curr_close - prev2_close) / prev2_close * 100

            is_penny = curr_close < 10.0

            rows.append({
                "Ticker":       ticker,
                "Price":        round(curr_close, 4 if is_penny else 2),
                "Open":         round(curr_open, 2),
                "Prev Close":   round(prev_close, 2),
                "Gap %":        round(gap_pct, 2),
                "Change %":     round(chg_pct, 2),
                "Vol Ratio":    round(vol_ratio, 1),
                "Day Range %":  round(day_range_pct, 2),
                "Momentum 3D":  round(momentum_3d, 2),
                "Volume":       int(curr_vol),
                "Is Penny":     is_penny,
                "High":         round(curr_high, 2),
                "Low":          round(curr_low, 2),
            })
        except Exception:
            continue

    return pd.DataFrame(rows)


@st.cache_data(ttl=1800)
def fetch_daytrade_news(ticker: str) -> dict:
    base = {"ticker": ticker, "articles": [], "signals": [],
            "momentum": 0, "reversal": 0, "short_signal": 0}
    try:
        raw  = yf.Ticker(ticker).news or []
        arts = [_parse_news_item(n) for n in raw[:8]]
        mom = rev = shrt = 0
        sigs = []
        for art in arts:
            text = (art["title"] + " " + art.get("summary","")).lower()
            for s in MOMENTUM_SIGNALS:
                if s in text:
                    mom += 2
                    sigs.append(("momentum", s))
            for s in REVERSAL_SIGNALS:
                if s in text:
                    rev += 1
                    sigs.append(("reversal", s))
            for s in SHORT_SIGNALS:
                if s in text:
                    shrt += 2
                    sigs.append(("short", s))
        return {**base,
                "articles": arts[:4],
                "signals":  sigs[:6],
                "momentum": mom,
                "reversal": rev,
                "short_signal": shrt}
    except Exception:
        return base


@st.cache_data(ttl=3600)
def fetch_atr(ticker: str) -> float:
    """Fetch 14-day ATR for more accurate move projection."""
    try:
        df = yf.download(ticker, period="20d", interval="1d",
                         auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.dropna()
        if len(df) < 5:
            return 0.0
        highs  = df["High"].values
        lows   = df["Low"].values
        closes = df["Close"].values
        trs = [max(highs[i] - lows[i],
                   abs(highs[i] - closes[i-1]),
                   abs(lows[i]  - closes[i-1]))
               for i in range(1, len(df))]
        return float(sum(trs[-14:]) / min(14, len(trs)))
    except Exception:
        return 0.0


@st.cache_data(ttl=60)
def check_5min_candle_confirmation(ticker: str, entry_level: float) -> dict:
    """Check whether the latest closed 5-min candle closed above entry_level."""
    try:
        df = yf.download(ticker, period="1d", interval="5m",
                         auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.dropna()

        # Drop zero-volume bars (phantom/empty candles at market open)
        df = df[df["Volume"] > 0]

        if len(df) < 2:
            return {"confirmed": False, "status": "no_data",
                    "last_close": None, "candle_time": None}

        # The last fully closed candle is iloc[-2] (iloc[-1] is still forming)
        last_closed      = df.iloc[-2]
        last_close_price = float(last_closed["Close"])
        candle_time      = str(last_closed.name)[:16]
        current_live     = float(df.iloc[-1]["Close"])
        today_open       = float(df.iloc[0]["Open"])

        # Must be ABOVE entry level AND above today's open (not a falling stock)
        # A falling stock (current_live < today_open by >3%) should never confirm
        # Three independent falling conditions — any one disqualifies:
        # 1. Down >8% from open AND >15% from peak  (gradual fade — AHMA, SUGP)
        # 2. Down >18% from peak regardless of open  (spike-and-dump — IVDA: +55% then -22%)
        # 3. Peak was in first 25% of bars AND dropped >8% from peak since
        #    (early spike fade — LASE: peaked bar 2/17, then -10% all morning)
        peak_price    = float(df["High"].max()) if not df.empty else current_live
        peak_bar      = int(df["High"].values.argmax()) if not df.empty else 0
        total_bars    = len(df)
        drop_vs_open  = (current_live - today_open) / today_open * 100
        drop_vs_peak  = (current_live - peak_price) / peak_price * 100
        early_spike_fade = (peak_bar < total_bars * 0.25 and drop_vs_peak < -8
                            and total_bars >= 6)
        falling = (
            (drop_vs_open < -8 and drop_vs_peak < -15)  # gradual fade
            or (drop_vs_peak < -18)                      # hard spike-and-dump
            or early_spike_fade                          # peaked early, fading since
        )

        if last_close_price > entry_level and not falling:
            return {"confirmed": True,  "status": "confirmed",
                    "last_close": last_close_price, "candle_time": candle_time,
                    "live_price": current_live}
        elif falling:
            drop_pct = round(drop_vs_peak, 1)
            if early_spike_fade:
                _fall_detail = f"Peaked in first {round(peak_bar/max(total_bars,1)*100)}% of the day, then dropped {drop_pct}% — momentum is gone."
            else:
                _fall_detail = f"Price is {drop_pct}% below today's peak."
            return {"confirmed": False, "status": "falling",
                    "last_close": last_close_price, "candle_time": candle_time,
                    "live_price": current_live, "drop_pct": drop_pct,
                    "fall_detail": _fall_detail}
        else:
            return {"confirmed": False, "status": "not_yet",
                    "last_close": last_close_price, "candle_time": candle_time,
                    "live_price": current_live}
    except Exception:
        return {"confirmed": False, "status": "error",
                "last_close": None, "candle_time": None, "live_price": None}


def calc_trade_levels(row: dict, direction: str) -> dict:
    price    = row["Price"]
    high     = row["High"]
    low      = row["Low"]
    prev     = row["Prev Close"]
    dp       = 4 if price < 5 else 2

    # ── Use 5-day ATR instead of single-day range ──────────────────────────
    # Single-day range on a gap day is huge and makes T1 unreachable.
    # 5-day ATR gives a realistic daily move expectation.
    day_range = high - low                          # today's range (for reference)
    # Estimate 5-day ATR from prev close and day_range (we don't re-fetch here)
    # Use 40% of today's range as a conservative realistic move target
    realistic_atr = day_range * 0.4 if day_range > 0 else price * 0.05

    if direction == "LONG":
        entry   = round(price * 1.002, dp)
        # Tight T1: realistic_atr × 0.5 — achievable within 1-2 hours
        target1 = round(entry + realistic_atr * 0.5, dp)
        # T2: realistic_atr × 1.0
        target2 = round(entry + realistic_atr * 1.0, dp)
        # T3: realistic_atr × 1.8 — moonshot
        target3 = round(entry + realistic_atr * 1.8, dp)
        # Tight stop: max(low × 0.99, entry - realistic_atr × 0.35)
        # Tighter than before — risk no more than ~8-12% on entry
        stop    = round(max(low * 0.99, entry - realistic_atr * 0.35), dp)
    else:
        entry   = round(price * 0.998, dp)
        target1 = round(entry - realistic_atr * 0.5, dp)
        target2 = round(entry - realistic_atr * 1.0, dp)
        target3 = round(entry - realistic_atr * 1.8, dp)
        stop    = round(min(high * 1.01, entry + realistic_atr * 0.35), dp)

    risk    = abs(entry - stop)
    reward1 = abs(target1 - entry)
    rr1     = round(reward1 / risk, 1) if risk > 0 else 0

    def pct(t): return round(abs(t - entry) / entry * 100, 2) if entry else 0

    expected_move_pct = round(realistic_atr / prev * 100, 2) if prev > 0 else 0
    bull_case_pct     = round(realistic_atr * 1.0 / prev * 100, 2) if prev > 0 else 0
    bear_case_pct     = round(realistic_atr * 1.8 / prev * 100, 2) if prev > 0 else 0

    return {
        "entry": entry, "t1": target1, "t2": target2, "t3": target3,
        "stop": stop, "rr": rr1,
        "t1_pct": pct(target1), "t2_pct": pct(target2), "t3_pct": pct(target3),
        "stop_pct": pct(stop),
        "expected_move_pct": expected_move_pct,
        "bull_case_pct":     bull_case_pct,
        "bear_case_pct":     bear_case_pct,
        "day_range_usd":     round(day_range, dp),
    }


def evaluate_stock_live(row: dict, conf_scores: dict) -> dict:
    """Re-evaluate a stock's current real-time status. Pure — no yfinance calls."""
    levels     = calc_trade_levels(row, row["Direction"])
    candle     = check_5min_candle_confirmation(row["Ticker"], levels["entry"])
    ci         = conf_scores.get(row["Ticker"], {})
    conf_score = ci.get("score")

    skip_reason = None
    if candle["status"] == "falling":
        skip_reason = candle.get("fall_detail") or f"Falling {candle.get('drop_pct', '?')}% from peak"
    elif conf_score is not None and conf_score < 45:
        skip_reason = f"AI confidence LOW ({conf_score}/100)"

    tier         = "SKIP" if skip_reason else ("READY" if candle["status"] == "confirmed" else "WATCHING")
    tier_weight  = {"READY": 1000, "WATCHING": 500, "SKIP": 0}[tier]
    live_sort_key = tier_weight + (conf_score or 0) + row.get("Score", 0)

    return {
        **row,
        "levels":         levels,
        "candle_check":   candle,
        "candle_status":  candle["status"],
        "conf_score":     conf_score,
        "conf_grade":     ci.get("grade"),
        "conf_warnings":  ci.get("warnings", []),
        "conf_penalties": ci.get("penalties", {}),
        "conf_raw":       ci.get("raw_score", conf_score),
        "conf_reason":    ci.get("reason", ""),
        "conf_time":      ci.get("scored_at", "")[:16],
        "tier":           tier,
        "skip_reason":    skip_reason,
        "live_sort_key":  live_sort_key,
    }


def score_daytrade(row: dict, news: dict) -> tuple:
    score = 0
    tags  = []

    # Gap scoring
    gap = row["Gap %"]
    if abs(gap) >= 5:
        score += 4; tags.append(("GAP " + (f"+{gap:.1f}%" if gap > 0 else f"{gap:.1f}%"), "tag-gap"))
    elif abs(gap) >= 2:
        score += 2; tags.append(("GAP " + (f"+{gap:.1f}%" if gap > 0 else f"{gap:.1f}%"), "tag-gap"))

    # Volume spike
    vr = row["Vol Ratio"]
    if vr >= 5:
        score += 5; tags.append((f"VOL {vr:.0f}x", "tag-vol"))
    elif vr >= 2:
        score += 3; tags.append((f"VOL {vr:.1f}x", "tag-vol"))

    # Day range (volatility = opportunity)
    dr = row["Day Range %"]
    if dr >= 8:
        score += 3; tags.append((f"RANGE {dr:.1f}%", "tag-momo"))
    elif dr >= 4:
        score += 1

    # Penny premium
    if row["Is Penny"]:
        score += 2; tags.append(("PENNY", "tag-penny"))

    # Momentum
    m3 = row["Momentum 3D"]
    if abs(m3) >= 15:
        score += 3; tags.append((f"3D MOM {m3:+.1f}%", "tag-momo"))
    elif abs(m3) >= 8:
        score += 1

    # News signals
    if news["momentum"] >= 4:
        score += 3; tags.append(("HOT NEWS", "tag-news"))
    elif news["momentum"] >= 2:
        score += 1; tags.append(("NEWS", "tag-news"))
    if news["short_signal"] >= 4:
        score += 2; tags.append(("SHORT SQUEEZE?", "tag-short"))

    # Direction preference
    if gap > 0 and news["momentum"] > news["short_signal"]:
        direction = "LONG"
    elif gap < 0 or news["short_signal"] > news["momentum"]:
        direction = "SHORT"
    elif row["Change %"] > 0:
        direction = "LONG"
    else:
        direction = "SHORT"

    return score, direction, tags


# ── Data Functions ────────────────────────────────────────────────────────────
@st.cache_data(ttl=120)
def fetch_quotes(tickers: list) -> pd.DataFrame:
    rows = []
    try:
        data = yf.download(
            tickers, period="2d", interval="1d",
            auto_adjust=True, progress=False, threads=True
        )
    except Exception:
        return pd.DataFrame()

    is_multi = isinstance(data.columns, pd.MultiIndex)

    for ticker in tickers:
        try:
            if is_multi:
                if ticker not in data.columns.get_level_values(1):
                    continue
                t_df = data.xs(ticker, level=1, axis=1).dropna()
            else:
                t_df = data.dropna()

            if len(t_df) < 2:
                continue

            prev_close = float(t_df["Close"].iloc[-2])
            curr_close = float(t_df["Close"].iloc[-1])
            curr_open  = float(t_df["Open"].iloc[-1])
            curr_high  = float(t_df["High"].iloc[-1])
            curr_low   = float(t_df["Low"].iloc[-1])
            curr_vol   = float(t_df["Volume"].iloc[-1])
            chg        = curr_close - prev_close
            chg_pct    = (chg / prev_close) * 100

            rows.append({
                "Ticker":   ticker,
                "Price":    round(curr_close, 2),
                "Change":   round(chg, 2),
                "Change %": round(chg_pct, 2),
                "Open":     round(curr_open, 2),
                "High":     round(curr_high, 2),
                "Low":      round(curr_low, 2),
                "Volume":   int(curr_vol),
            })
        except Exception:
            continue

    return pd.DataFrame(rows)


@st.cache_data(ttl=120)
def fetch_index_quotes() -> dict:
    result = {}
    for name, sym in INDEX_TICKERS.items():
        try:
            df = yf.download(sym, period="2d", interval="1d", auto_adjust=True, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.dropna()
            if len(df) < 2:
                continue
            prev = float(df["Close"].iloc[-2])
            curr = float(df["Close"].iloc[-1])
            result[name] = {
                "price":   round(curr, 2),
                "chg_pct": round((curr - prev) / prev * 100, 2),
            }
        except Exception:
            continue
    return result


@st.cache_data(ttl=300)
def fetch_intraday(ticker: str) -> pd.DataFrame:
    try:
        df = yf.download(ticker, period="1d", interval="5m", auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.reset_index(inplace=True)
        return df
    except Exception:
        return pd.DataFrame()


def _parse_news_item(item: dict) -> dict:
    """Normalize yfinance news item across old and new API formats."""
    if "content" in item:
        c = item["content"]
        title = c.get("title", "")
        summary = c.get("summary", "")
        canonical = c.get("canonicalUrl", "")
        link = canonical.get("url", "") if isinstance(canonical, dict) else (canonical or "")
        provider = c.get("provider", {})
        publisher = provider.get("displayName", "") if isinstance(provider, dict) else ""
        pub_date = c.get("pubDate", "")
    else:
        title     = item.get("title", "")
        summary   = ""
        link      = item.get("link", "")
        publisher = item.get("publisher", "")
        pub_date  = item.get("providerPublishTime", "")

    return {"title": title, "summary": summary, "link": link,
            "publisher": publisher, "pub_date": pub_date}


@st.cache_data(ttl=1800)
def fetch_news_and_score(ticker: str) -> dict:
    base = {"ticker": ticker, "articles": [], "matched": [],
            "bull_score": 0, "bear_score": 0, "net_score": 0, "article_count": 0}
    try:
        raw = yf.Ticker(ticker).news or []
        articles = [_parse_news_item(n) for n in raw[:10]]
        bull_total = bear_total = 0
        matched = []

        for art in articles:
            text = (art["title"] + " " + art["summary"]).lower()
            b_score = sum(w for s, w in BULLISH_SIGNALS.items() if s in text)
            r_score = sum(w for s, w in BEARISH_SIGNALS.items() if s in text)
            b_found = [s for s in BULLISH_SIGNALS if s in text]
            r_found = [s for s in BEARISH_SIGNALS if s in text]
            bull_total += b_score
            bear_total += r_score
            if b_score > 0 or r_score > 0:
                matched.append({**art, "bull": b_score, "bear": r_score,
                                 "bull_signals": b_found[:4], "bear_signals": r_found[:4]})

        return {**base,
                "articles":      articles[:5],
                "matched":       sorted(matched, key=lambda x: abs(x["bull"]-x["bear"]), reverse=True)[:3],
                "bull_score":    bull_total,
                "bear_score":    bear_total,
                "net_score":     bull_total - bear_total,
                "article_count": len(articles)}
    except Exception as e:
        return {**base, "error": str(e)}


def confidence_info(article_count: int, net_score: int):
    if article_count >= 5 and abs(net_score) >= 6:
        return "HIGH", "#4caf82" if net_score > 0 else "#e05c5c"
    if article_count >= 2 and abs(net_score) >= 2:
        return "MEDIUM", "#c9924a"
    return "LOW", "#6a7490"


def fmt_volume(v: int) -> str:
    if v >= 1_000_000: return f"{v/1_000_000:.1f}M"
    if v >= 1_000:     return f"{v/1_000:.0f}K"
    return str(v)


# ── Full Market Screener Functions ───────────────────────────────────────────
NASDAQ_SCREENER_URL = (
    "https://api.nasdaq.com/api/screener/stocks"
    "?tableonly=true&limit=25&offset=0&download=true"
)
_SCREENER_HEADERS = {"User-Agent": "Mozilla/5.0"}

@st.cache_data(ttl=900)   # 15-min cache — NASDAQ updates intraday
def fetch_full_market(min_price: float, max_price: float,
                      min_vol: int, max_mktcap_m: float,
                      sectors: list, search: str) -> pd.DataFrame:
    try:
        r = requests.get(NASDAQ_SCREENER_URL, headers=_SCREENER_HEADERS, timeout=15)
        rows = r.json().get("data", {}).get("rows", []) or []
    except Exception as e:
        return pd.DataFrame(), str(e)

    records = []
    for s in rows:
        try:
            sym    = s.get("symbol","").strip()
            name   = s.get("name","").strip()
            sector = s.get("sector","").strip() or "Unknown"
            indust = s.get("industry","").strip() or "—"
            country= s.get("country","").strip()

            # Include all NASDAQ-listed stocks regardless of country of incorporation
            # (MTEN, many Chinese ADRs etc. are listed on NASDAQ but show country=China)
            # Only exclude if clearly not a US market listing (no symbol or no price)


            price_str = s.get("lastsale","").replace("$","").strip()
            chg_str   = s.get("netchange","").strip()
            pct_str   = s.get("pctchange","").replace("%","").strip()
            vol_str   = s.get("volume","").strip()
            cap_str   = s.get("marketCap","").strip()

            price  = float(price_str)  if price_str  else 0.0
            chg    = float(chg_str)    if chg_str    else 0.0
            pct    = float(pct_str)    if pct_str    else 0.0
            vol    = int(vol_str)      if vol_str    else 0
            cap    = float(cap_str)    if cap_str    else 0.0

            if price <= 0:
                continue

            cap_m = cap / 1_000_000   # convert to millions

            records.append({
                "Symbol":   sym,
                "Name":     name[:45],
                "Price":    round(price, 4 if price < 1 else 2),
                "Change":   round(chg, 4 if price < 1 else 2),
                "Change %": round(pct, 2),
                "Volume":   vol,
                "Mkt Cap":  cap,
                "Cap ($M)": round(cap_m, 2),
                "Sector":   sector,
                "Industry": indust[:40],
            })
        except Exception:
            continue

    df = pd.DataFrame(records)
    if df.empty:
        return df, None

    # Apply filters
    mask = (
        (df["Price"]    >= min_price) &
        (df["Price"]    <= max_price) &
        (df["Volume"]   >= min_vol)   &
        (df["Cap ($M)"] <= max_mktcap_m)
    )
    if sectors:
        mask &= df["Sector"].isin(sectors)
    if search.strip():
        q = search.strip().upper()
        mask &= (df["Symbol"].str.upper().str.contains(q) |
                 df["Name"].str.upper().str.contains(q))

    return df[mask].reset_index(drop=True), None


# ── Stock Analyzer Functions ──────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def fetch_full_analysis(ticker: str) -> dict:
    result = {"ticker": ticker, "error": None}
    try:
        tk  = yf.Ticker(ticker)
        inf = tk.info or {}

        # ── Price history
        hist_5y = tk.history(period="5y",  interval="1wk")
        hist_1y = tk.history(period="1y",  interval="1d")
        hist_3m = tk.history(period="3mo", interval="1d")

        if hist_1y.empty:
            result["error"] = "No price history found. Check the ticker symbol."
            return result

        curr_price = float(hist_1y["Close"].iloc[-1])

        # ── 52-week high/low
        hi52 = float(hist_1y["High"].max())
        lo52 = float(hist_1y["Low"].min())
        pct_from_hi = round((curr_price - hi52) / hi52 * 100, 2)
        pct_from_lo = round((curr_price - lo52) / lo52 * 100, 2)

        # ── Moving averages
        closes = hist_1y["Close"]
        ma20   = float(closes.rolling(20).mean().iloc[-1])  if len(closes) >= 20  else None
        ma50   = float(closes.rolling(50).mean().iloc[-1])  if len(closes) >= 50  else None
        ma200  = float(closes.rolling(200).mean().iloc[-1]) if len(closes) >= 200 else None

        # ── RSI (14)
        delta = closes.diff()
        gain  = delta.clip(lower=0).rolling(14).mean()
        loss  = (-delta.clip(upper=0)).rolling(14).mean()
        rs    = gain / loss
        rsi   = float(100 - 100 / (1 + rs.iloc[-1])) if loss.iloc[-1] != 0 else 50.0

        # ── MACD
        ema12 = closes.ewm(span=12).mean()
        ema26 = closes.ewm(span=26).mean()
        macd_line   = ema12 - ema26
        signal_line = macd_line.ewm(span=9).mean()
        macd_val    = float(macd_line.iloc[-1])
        signal_val  = float(signal_line.iloc[-1])
        macd_cross  = "BULLISH" if macd_val > signal_val else "BEARISH"

        # ── Bollinger Bands
        bb_mid = closes.rolling(20).mean()
        bb_std = closes.rolling(20).std()
        bb_up  = float((bb_mid + 2 * bb_std).iloc[-1])
        bb_dn  = float((bb_mid - 2 * bb_std).iloc[-1])
        if curr_price >= bb_up:
            bb_pos = "OVERBOUGHT (above upper band)"
        elif curr_price <= bb_dn:
            bb_pos = "OVERSOLD (below lower band)"
        else:
            bb_pos = "NEUTRAL (within bands)"

        # ── Volume trend (20d avg vs 50d avg)
        vol_20  = float(hist_1y["Volume"].rolling(20).mean().iloc[-1])
        vol_50  = float(hist_1y["Volume"].rolling(50).mean().iloc[-1])
        vol_trend = "RISING" if vol_20 > vol_50 * 1.1 else ("FALLING" if vol_20 < vol_50 * 0.9 else "FLAT")

        # ── 5-year trend
        perf_1w = perf_1m = perf_3m_v = perf_1y = perf_5y = None
        if len(hist_1y) >= 5:
            perf_1w = round((curr_price / float(hist_1y["Close"].iloc[-5]) - 1) * 100, 2)
        if len(hist_1y) >= 21:
            perf_1m = round((curr_price / float(hist_1y["Close"].iloc[-21]) - 1) * 100, 2)
        if len(hist_3m) >= 2:
            perf_3m_v = round((curr_price / float(hist_3m["Close"].iloc[0]) - 1) * 100, 2)
        if len(hist_1y) >= 2:
            perf_1y = round((curr_price / float(hist_1y["Close"].iloc[0]) - 1) * 100, 2)
        if not hist_5y.empty:
            perf_5y = round((curr_price / float(hist_5y["Close"].iloc[0]) - 1) * 100, 2)

        # ── Fundamentals from info
        def _get(key, default=None):
            v = inf.get(key, default)
            return v if v not in (None, "N/A", "", "None") else None

        pe      = _get("trailingPE")
        fwd_pe  = _get("forwardPE")
        pb      = _get("priceToBook")
        ps      = _get("priceToSalesTrailing12Months")
        ev_ebit = _get("enterpriseToEbitda")
        eps_ttm = _get("trailingEps")
        eps_fwd = _get("forwardEps")
        rev_gr  = _get("revenueGrowth")
        earn_gr = _get("earningsGrowth")
        profit_margin = _get("profitMargins")
        roe     = _get("returnOnEquity")
        debt_eq = _get("debtToEquity")
        curr_ratio = _get("currentRatio")
        div_yield  = _get("dividendYield")
        beta       = _get("beta")
        mkt_cap    = _get("marketCap")
        sector     = _get("sector", "N/A")
        industry   = _get("industry", "N/A")
        name       = _get("longName", ticker)
        analyst_target = _get("targetMeanPrice")
        analyst_low    = _get("targetLowPrice")
        analyst_high   = _get("targetHighPrice")
        analyst_rec    = _get("recommendationKey", "N/A")
        num_analysts   = _get("numberOfAnalystOpinions", 0)
        summary        = _get("longBusinessSummary", "")

        # ── Analyst upside
        analyst_upside = None
        if analyst_target and curr_price:
            analyst_upside = round((analyst_target / curr_price - 1) * 100, 2)

        # ── News
        raw_news = tk.news or []
        news = [_parse_news_item(n) for n in raw_news[:8]]

        # ── Short-term outlook score (technical)
        st_score = 0
        st_reasons = []
        if ma20 and curr_price > ma20:
            st_score += 2; st_reasons.append(("bull", f"Price ${curr_price:.2f} above 20-day MA ${ma20:.2f} — short-term uptrend"))
        elif ma20:
            st_score -= 2; st_reasons.append(("bear", f"Price ${curr_price:.2f} below 20-day MA ${ma20:.2f} — short-term weakness"))
        if ma50 and curr_price > ma50:
            st_score += 2; st_reasons.append(("bull", f"Above 50-day MA ${ma50:.2f} — medium trend intact"))
        elif ma50:
            st_score -= 2; st_reasons.append(("bear", f"Below 50-day MA ${ma50:.2f} — medium trend broken"))
        if rsi < 30:
            st_score += 3; st_reasons.append(("bull", f"RSI {rsi:.1f} — oversold, potential bounce"))
        elif rsi > 70:
            st_score -= 2; st_reasons.append(("bear", f"RSI {rsi:.1f} — overbought, pullback risk"))
        else:
            st_reasons.append(("neutral", f"RSI {rsi:.1f} — neutral momentum"))
        if macd_cross == "BULLISH":
            st_score += 2; st_reasons.append(("bull", f"MACD bullish crossover — buying momentum building"))
        else:
            st_score -= 1; st_reasons.append(("bear", f"MACD bearish — selling pressure present"))
        if "OVERSOLD" in bb_pos:
            st_score += 2; st_reasons.append(("bull", f"Bollinger Band: {bb_pos}"))
        elif "OVERBOUGHT" in bb_pos:
            st_score -= 1; st_reasons.append(("bear", f"Bollinger Band: {bb_pos}"))
        if vol_trend == "RISING":
            st_score += 1; st_reasons.append(("bull", "Volume rising — institutional accumulation signal"))
        if perf_1w and perf_1w > 5:
            st_score += 1; st_reasons.append(("bull", f"Strong 1-week performance: {perf_1w:+.2f}%"))
        elif perf_1w and perf_1w < -5:
            st_score -= 1; st_reasons.append(("bear", f"Weak 1-week performance: {perf_1w:+.2f}%"))

        # ── Long-term outlook score (fundamental + trend)
        lt_score = 0
        lt_reasons = []
        if ma200 and curr_price > ma200:
            lt_score += 3; lt_reasons.append(("bull", f"Above 200-day MA ${ma200:.2f} — long-term bull structure"))
        elif ma200:
            lt_score -= 3; lt_reasons.append(("bear", f"Below 200-day MA ${ma200:.2f} — long-term bear structure"))
        if analyst_upside is not None:
            if analyst_upside > 20:
                lt_score += 4; lt_reasons.append(("bull", f"{num_analysts} analysts: avg target ${analyst_target:.2f} → {analyst_upside:+.1f}% upside"))
            elif analyst_upside > 0:
                lt_score += 2; lt_reasons.append(("bull", f"{num_analysts} analysts: avg target ${analyst_target:.2f} → {analyst_upside:+.1f}% upside"))
            else:
                lt_score -= 2; lt_reasons.append(("bear", f"{num_analysts} analysts: avg target ${analyst_target:.2f} → {analyst_upside:+.1f}% downside"))
        if earn_gr is not None:
            if earn_gr > 0.15:
                lt_score += 3; lt_reasons.append(("bull", f"Earnings growth {earn_gr*100:.1f}% YoY — accelerating profit"))
            elif earn_gr > 0:
                lt_score += 1; lt_reasons.append(("bull", f"Earnings growth {earn_gr*100:.1f}% YoY — positive trajectory"))
            else:
                lt_score -= 2; lt_reasons.append(("bear", f"Earnings declining {earn_gr*100:.1f}% — profitability concern"))
        if rev_gr is not None:
            if rev_gr > 0.15:
                lt_score += 2; lt_reasons.append(("bull", f"Revenue growth {rev_gr*100:.1f}% — strong topline expansion"))
            elif rev_gr > 0:
                lt_score += 1; lt_reasons.append(("bull", f"Revenue growing {rev_gr*100:.1f}%"))
            else:
                lt_score -= 2; lt_reasons.append(("bear", f"Revenue declining {rev_gr*100:.1f}%"))
        if pe is not None:
            if pe < 15:
                lt_score += 2; lt_reasons.append(("bull", f"P/E {pe:.1f}x — potentially undervalued vs market avg ~20x"))
            elif pe > 50:
                lt_score -= 1; lt_reasons.append(("bear", f"P/E {pe:.1f}x — expensive, priced for perfection"))
            else:
                lt_reasons.append(("neutral", f"P/E {pe:.1f}x — fair valuation range"))
        if profit_margin is not None:
            if profit_margin > 0.20:
                lt_score += 2; lt_reasons.append(("bull", f"Profit margin {profit_margin*100:.1f}% — high-quality business"))
            elif profit_margin < 0:
                lt_score -= 2; lt_reasons.append(("bear", f"Negative profit margin {profit_margin*100:.1f}% — not yet profitable"))
        if roe is not None and roe > 0.15:
            lt_score += 1; lt_reasons.append(("bull", f"ROE {roe*100:.1f}% — efficient capital use"))
        if debt_eq is not None:
            if debt_eq < 50:
                lt_score += 1; lt_reasons.append(("bull", f"Low debt/equity {debt_eq:.1f}% — strong balance sheet"))
            elif debt_eq > 200:
                lt_score -= 2; lt_reasons.append(("bear", f"High debt/equity {debt_eq:.1f}% — leverage risk"))
        if perf_5y is not None:
            if perf_5y > 100:
                lt_score += 2; lt_reasons.append(("bull", f"5-year return {perf_5y:+.1f}% — long-term value creator"))
            elif perf_5y < -20:
                lt_score -= 1; lt_reasons.append(("bear", f"5-year return {perf_5y:+.1f}% — value destruction"))
        if div_yield and div_yield > 0.02:
            lt_score += 1; lt_reasons.append(("bull", f"Dividend yield {div_yield*100:.2f}% — income + total return"))

        # ── Overall verdict
        def verdict(score):
            if score >= 8:  return "STRONG BUY",  "#4caf82", "bull"
            if score >= 4:  return "BUY",          "#6abf99", "bull"
            if score >= 1:  return "MILD BUY",     "#88c9a8", "bull"
            if score >= -1: return "NEUTRAL / HOLD","#6272a4", "neutral"
            if score >= -4: return "MILD SELL",    "#ef9a9a", "bear"
            if score >= -7: return "SELL",         "#e05c5c", "bear"
            return           "STRONG SELL",        "#b71c1c", "bear"

        st_verdict, st_color, st_cls = verdict(st_score)
        lt_verdict, lt_color, lt_cls = verdict(lt_score)

        # ── Price targets (simple projection)
        def proj(pct): return round(curr_price * (1 + pct / 100), 2)

        result.update({
            "name": name, "sector": sector, "industry": industry, "summary": summary,
            "curr_price": curr_price, "hi52": hi52, "lo52": lo52,
            "pct_from_hi": pct_from_hi, "pct_from_lo": pct_from_lo,
            "ma20": ma20, "ma50": ma50, "ma200": ma200,
            "rsi": rsi, "macd_cross": macd_cross, "bb_pos": bb_pos,
            "vol_trend": vol_trend,
            "perf_1w": perf_1w, "perf_1m": perf_1m, "perf_3m": perf_3m_v,
            "perf_1y": perf_1y, "perf_5y": perf_5y,
            "pe": pe, "fwd_pe": fwd_pe, "pb": pb, "ps": ps, "ev_ebit": ev_ebit,
            "eps_ttm": eps_ttm, "eps_fwd": eps_fwd,
            "rev_gr": rev_gr, "earn_gr": earn_gr,
            "profit_margin": profit_margin, "roe": roe, "debt_eq": debt_eq,
            "curr_ratio": curr_ratio, "div_yield": div_yield,
            "beta": beta, "mkt_cap": mkt_cap,
            "analyst_target": analyst_target, "analyst_low": analyst_low,
            "analyst_high": analyst_high, "analyst_rec": analyst_rec,
            "num_analysts": num_analysts, "analyst_upside": analyst_upside,
            "st_score": st_score, "st_verdict": st_verdict,
            "st_color": st_color, "st_cls": st_cls, "st_reasons": st_reasons,
            "lt_score": lt_score, "lt_verdict": lt_verdict,
            "lt_color": lt_color, "lt_cls": lt_cls, "lt_reasons": lt_reasons,
            "news": news,
            "hist_1y": hist_1y, "hist_5y": hist_5y,
        })
    except Exception as e:
        result["error"] = str(e)
    return result


def _fmt_large(v):
    if v is None: return "N/A"
    if v >= 1e12: return f"${v/1e12:.2f}T"
    if v >= 1e9:  return f"${v/1e9:.2f}B"
    if v >= 1e6:  return f"${v/1e6:.2f}M"
    return f"${v:,.0f}"

def _fmt_pct(v, scale=1):
    if v is None: return "N/A"
    return f"{v*scale:+.2f}%"

def _fmt_val(v, dp=2, prefix="", suffix=""):
    if v is None: return "N/A"
    return f"{prefix}{v:.{dp}f}{suffix}"


# ── Shared Stock Detail Panel ────────────────────────────────────────────────
def render_stock_detail_panel(ticker: str):
    """Fetch and render a compact detail panel for any ticker."""
    with st.spinner(f"Loading details for {ticker}..."):
        res = fetch_full_analysis(ticker)

    if res.get("error"):
        st.error(f"Could not load details for {ticker}: {res['error']}")
        return

    cp  = res["curr_price"]
    dp  = 4 if cp < 5 else 2
    mkt = _fmt_large(res["mkt_cap"])
    st_v, st_c = res["st_verdict"], res["st_color"]
    lt_v, lt_c = res["lt_verdict"], res["lt_color"]
    up  = res["analyst_upside"]
    up_s = f"{up:+.1f}%" if up is not None else "N/A"
    up_c = "#4caf82" if (up or 0) >= 0 else "#e05c5c"

    html(f"""
<div style='background:#1a1d30;border:1px solid #2a2f4a;border-radius:14px;padding:18px 20px;margin-bottom:6px'>
<div style='display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:10px'>
<div>
<span style='font-size:1.4rem;font-weight:800;color:#cdd2ee'>{res["name"]}</span>
<span style='font-size:0.9rem;color:#5a6080;margin-left:8px'>({ticker})</span>
<div style='font-size:0.75rem;color:#6272a4;margin-top:3px'>{res["sector"]} · {res["industry"]} · {mkt}</div>
</div>
<div style='text-align:right'>
<div style='font-size:1.6rem;font-weight:700;color:#cdd2ee'>${cp:.{dp}f}</div>
<div style='font-size:0.8rem;color:#5a6080'>{res["pct_from_hi"]:+.1f}% from 52W high</div>
</div>
</div>
<div style='display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-top:14px'>
<div style='background:#1e2235;border-radius:8px;padding:10px;text-align:center'>
<div style='font-size:0.65rem;color:#5a6080;text-transform:uppercase;letter-spacing:1px'>Short-Term</div>
<div style='font-size:0.95rem;font-weight:700;color:{st_c}'>{st_v}</div>
</div>
<div style='background:#1e2235;border-radius:8px;padding:10px;text-align:center'>
<div style='font-size:0.65rem;color:#5a6080;text-transform:uppercase;letter-spacing:1px'>Long-Term</div>
<div style='font-size:0.95rem;font-weight:700;color:{lt_c}'>{lt_v}</div>
</div>
<div style='background:#1e2235;border-radius:8px;padding:10px;text-align:center'>
<div style='font-size:0.65rem;color:#5a6080;text-transform:uppercase;letter-spacing:1px'>Analyst Target</div>
<div style='font-size:0.95rem;font-weight:700;color:{up_c}'>{f"${res['analyst_target']:.{dp}f}" if res["analyst_target"] else "N/A"}</div>
<div style='font-size:0.7rem;color:{up_c}'>{up_s} upside</div>
</div>
<div style='background:#1e2235;border-radius:8px;padding:10px;text-align:center'>
<div style='font-size:0.65rem;color:#5a6080;text-transform:uppercase;letter-spacing:1px'>RSI / MACD</div>
<div style='font-size:0.95rem;font-weight:700;color:{"#4caf82" if res["rsi"]<40 else ("#e05c5c" if res["rsi"]>65 else "#c9924a")}'>{res["rsi"]:.0f}</div>
<div style='font-size:0.7rem;color:{"#4caf82" if res["macd_cross"]=="BULLISH" else "#e05c5c"}'>{res["macd_cross"]}</div>
</div>
</div>
<div style='display:grid;grid-template-columns:repeat(5,1fr);gap:8px;margin-top:8px'>
{"".join([
    f"<div style='background:#1e2235;border-radius:7px;padding:8px;text-align:center'>"
    f"<div style='font-size:0.62rem;color:#5a6080;text-transform:uppercase'>{lbl}</div>"
    f"<div style='font-size:0.88rem;font-weight:600;color:{'#4caf82' if (val or 0)>=0 else '#e05c5c'}'>{val:+.2f}%</div>"
    f"</div>"
    for lbl, val in [("1W", res["perf_1w"]), ("1M", res["perf_1m"]),
                     ("3M", res["perf_3m"]), ("1Y", res["perf_1y"]), ("5Y", res["perf_5y"])]
    if val is not None
])}
</div>
</div>""")

    if res["st_reasons"]:
        reasons_html = ""
        for rtype, rtxt in res["st_reasons"][:3]:
            icon = "🟢" if rtype=="bull" else ("🔴" if rtype=="bear" else "⚪")
            clr  = "#4caf82" if rtype=="bull" else ("#e05c5c" if rtype=="bear" else "#8892c8")
            reasons_html += (f"<div style='font-size:0.8rem;color:{clr};"
                             f"padding:4px 0;border-bottom:1px solid #1e2235'>"
                             f"{icon} {rtxt}</div>")
        html(f"""
<div style='background:#1a1d30;border:1px solid #2a2f4a;border-radius:10px;
padding:12px 16px;margin-bottom:6px'>
<div style='font-size:0.7rem;color:#5a6080;text-transform:uppercase;letter-spacing:1px;margin-bottom:6px'>
Key Technical Signals</div>
{reasons_html}
</div>""")

    if res.get("news"):
        news_html = ""
        for art in res["news"][:3]:
            t  = art.get("title","")[:90]
            l  = art.get("link","")
            p  = art.get("publisher","")
            lk = f'<a href="{l}" target="_blank" style="color:#6272a4;font-size:0.72rem">🔗 Read</a>' if l else ""
            news_html += (f"<div class='news-item'><div class='news-title'>📰 {t}</div>"
                          f"<div class='news-meta'>{p} &nbsp;{lk}</div></div>")
        html(f"""
<div style='background:#1a1d30;border:1px solid #2a2f4a;border-radius:10px;
padding:12px 16px;margin-bottom:6px'>
<div style='font-size:0.7rem;color:#5a6080;text-transform:uppercase;letter-spacing:1px;margin-bottom:6px'>
Latest News</div>{news_html}</div>""")

    st.caption(f"💡 For the full deep analysis, go to the **🔬 Stock Analyzer** tab and type `{ticker}`.")


# ── Prediction Store ──────────────────────────────────────────────────────────
def _pred_file(day: str) -> str:
    return os.path.join(PREDICTIONS_DIR, f"predictions_{day}.json")

def save_predictions(picks: list):
    """Persist today's picks to a dated JSON file."""
    os.makedirs(PREDICTIONS_DIR, exist_ok=True)
    day  = date.today().isoformat()
    path = _pred_file(day)
    with open(path, "w") as f:
        json.dump({"date": day, "picks": picks, "saved_at": datetime.now().isoformat()}, f, indent=2)
    return path

def load_predictions(day: str) -> list:
    path = _pred_file(day)
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return json.load(f).get("picks", [])

def list_prediction_days() -> list:
    os.makedirs(PREDICTIONS_DIR, exist_ok=True)
    files = sorted([f for f in os.listdir(PREDICTIONS_DIR) if f.startswith("predictions_")], reverse=True)
    return [f.replace("predictions_","").replace(".json","") for f in files]


# ── Simulator Persistence ─────────────────────────────────────────────────────
SIM_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "simulator_trades")

def _sim_file(trade_id: str) -> str:
    return os.path.join(SIM_DIR, f"sim_{trade_id}.json")

def save_sim_trade(state: dict, log: list):
    os.makedirs(SIM_DIR, exist_ok=True)
    trade_id = state.get("trade_id")
    if not trade_id:
        return
    path = _sim_file(trade_id)
    with open(path, "w") as f:
        json.dump({"state": state, "log": log, "saved_at": datetime.now().isoformat()}, f, indent=2)

def load_sim_trade(trade_id: str) -> tuple:
    path = _sim_file(trade_id)
    if not os.path.exists(path):
        return None, []
    with open(path) as f:
        data = json.load(f)
    return data.get("state"), data.get("log", [])

def list_sim_trades() -> list:
    os.makedirs(SIM_DIR, exist_ok=True)
    files = sorted([f for f in os.listdir(SIM_DIR) if f.startswith("sim_")], reverse=True)
    trades = []
    for fname in files:
        try:
            with open(os.path.join(SIM_DIR, fname)) as f:
                data = json.load(f)
            s = data.get("state", {})
            trades.append({
                "trade_id":  s.get("trade_id", ""),
                "ticker":    s.get("ticker", ""),
                "status":    s.get("status", ""),
                "invest":    s.get("actual_invest", 0),
                "entry":     s.get("entry", 0),
                "saved_at":  data.get("saved_at", ""),
                "log_count": len(data.get("log", [])),
            })
        except Exception:
            continue
    return trades

def strength_label(score: int) -> tuple:
    """Return (label, colour, stars) based on composite score."""
    if score >= 16: return "VERY HIGH",  "#4caf82", "★★★★★"
    if score >= 12: return "HIGH",       "#6abf99", "★★★★☆"
    if score >= 8:  return "MODERATE",   "#c9924a", "★★★☆☆"
    if score >= 4:  return "LOW",        "#8892c8", "★★☆☆☆"
    return               "SPECULATIVE",  "#7a82a8", "★☆☆☆☆"

def load_history_lessons() -> list:
    """Scan all past prediction files + simulator trades, find failures, return lessons."""
    lessons = []
    # From EOD predictions
    for day in list_prediction_days():
        picks = load_predictions(day)
        for p in picks:
            if p.get("eod_result") == "MISS":
                lessons.append({
                    "date":      day,
                    "ticker":    p["ticker"],
                    "direction": p["direction"],
                    "reason":    p.get("miss_reason", ""),
                    "score":     p.get("score", 0),
                    "source":    "prediction",
                })
    # From simulator trades
    _sim_learn_file = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "simulator_learnings.json")
    if os.path.exists(_sim_learn_file):
        try:
            _sim_lessons = json.load(open(_sim_learn_file))
            for sl in _sim_lessons:
                if sl.get("outcome") in ("STOP_HIT", "MISS"):
                    lessons.append({
                        "date":      sl.get("date", ""),
                        "ticker":    sl.get("ticker", ""),
                        "direction": sl.get("direction", "LONG"),
                        "reason":    " | ".join(sl.get("root_causes", [])[:2]),
                        "learnings": sl.get("learnings", []),
                        "pnl":       sl.get("pnl", 0),
                        "score":     0,
                        "source":    "simulator",
                    })
        except Exception:
            pass
    return lessons

def apply_history_penalty(score: int, ticker: str, direction: str, lessons: list) -> tuple:
    """Reduce score if this ticker+direction has failed recently. Return (adjusted_score, warning)."""
    recent_misses = [l for l in lessons
                     if l["ticker"] == ticker and l["direction"] == direction]
    if len(recent_misses) >= 2:
        penalty = min(len(recent_misses) * 2, 8)
        warning = (f"⚠️ Failed {len(recent_misses)}x recently — score penalised by {penalty}pts. "
                   f"Last miss: {recent_misses[-1]['reason'] or 'no detail'}")
        return score - penalty, warning
    if len(recent_misses) == 1:
        warning = (f"⚠️ Failed once on {recent_misses[0]['date']} — "
                   f"{recent_misses[0]['reason'] or 'review before entering'}")
        return score - 2, warning
    return score, None


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Controls")
    selected_list = st.selectbox("Watchlist", list(WATCHLISTS.keys()))
    tickers_input = st.text_area(
        "Custom Tickers (comma-separated)",
        placeholder="e.g. AAPL, TSLA, NVDA", height=80,
    )
    st.markdown("---")
    sort_by  = st.selectbox("Sort By", ["Change %", "Price", "Volume", "Ticker"])
    sort_asc = st.checkbox("Ascending", value=False)
    top_n    = st.slider("Show top N stocks", 5, 50, 20)
    st.markdown("---")
    detail_ticker = st.text_input("Intraday Chart For", placeholder="e.g. AAPL").upper().strip()
    st.markdown("---")
    # ── AI Agent Toggle (persistent, changeable any time) ─────────────────────
    agent_enabled_sidebar = st.toggle(
        "🤖 AI Confidence Agent",
        value=st.session_state.get("agent_enabled", True),
        key="agent_sidebar_toggle",
        help="Mines live news and gives each Day Trade pick an AI confidence score (0-100)."
    )
    st.session_state["agent_enabled"] = agent_enabled_sidebar
    if agent_enabled_sidebar:
        st.markdown(
            "<div style='font-size:0.72rem;color:#4caf82;margin-top:2px'>"
            "● Active — scores appear after scan</div>",
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            "<div style='font-size:0.72rem;color:#5a6080;margin-top:2px'>"
            "○ Disabled — no AI calls today</div>",
            unsafe_allow_html=True
        )
    st.markdown("---")
    if st.button("🔄 Refresh Data"):
        st.cache_data.clear()
        st.rerun()
    st.markdown(
        f"<div style='color:#555;font-size:0.72rem;margin-top:8px'>"
        f"Updated: {datetime.now().strftime('%H:%M:%S')}</div>",
        unsafe_allow_html=True
    )

# ── Resolve Tickers ───────────────────────────────────────────────────────────
if tickers_input.strip():
    tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]
else:
    tickers = WATCHLISTS[selected_list]

# ── Page Header ───────────────────────────────────────────────────────────────
st.markdown("""
<h1 style='font-size:2rem;font-weight:700;color:#e8eaf6;margin-bottom:4px'>
    📈 US Stock Market Dashboard
</h1>
<p style='color:#7986cb;margin-top:0'>NYSE · NASDAQ · Real-time overview powered by Yahoo Finance</p>
<hr style='border-color:#2d3154;margin-bottom:20px'>
""", unsafe_allow_html=True)



# ═══════════════════════════════════════════════════════════════════════════════
# PRE-MARKET INTELLIGENCE — auto-scan fragment
# ═══════════════════════════════════════════════════════════════════════════════

@st.fragment(run_every=60)
def render_premarket_intelligence():
    """
    Auto-refreshing pre-market panel — shows every day before 9:30 AM ET.
    Also stays visible during market hours as an early-warning reference.
    Shows:
      • Tomorrow's earnings calendar (know the night before)
      • Pre-market gap-up leaders right now
      • Watchlist for opening bell
    """
    import zoneinfo
    et  = zoneinfo.ZoneInfo("America/New_York")
    now = datetime.now(et)
    now_str   = now.strftime("%H:%M:%S ET")
    is_pm     = _is_premarket_window()
    is_open   = _is_market_open()
    total_min = now.hour * 60 + now.minute

    # Only show during pre-market and first 90 min of trading
    if is_open and total_min > 9 * 60 + 30 + 90:
        return

    st.markdown("""
<style>
.pm-panel {
    background: linear-gradient(135deg, #0d1628 0%, #12102a 100%);
    border: 1.5px solid #5c6bc0;
    border-radius: 12px;
    padding: 16px 20px 14px;
    margin-bottom: 18px;
}
.pm-header {
    display: flex; align-items: center; gap: 10px; margin-bottom: 12px;
}
.pm-dot {
    width: 10px; height: 10px; border-radius: 50%;
    background: #7c83f5; flex-shrink: 0;
    animation: dt-pulse 1.5s infinite;
    display: inline-block;
}
.pm-title {
    font-size: 1rem; font-weight: 800; color: #9fa8da; letter-spacing: 0.04em;
}
.pm-ts { font-size: 0.65rem; color: #3a3f6a; margin-left: auto; }
.pm-section-label {
    font-size: 0.68rem; color: #4a5080; text-transform: uppercase;
    letter-spacing: 0.1em; margin: 10px 0 6px;
}
.pm-earn-row {
    display: flex; align-items: center; gap: 10px;
    padding: 5px 0; border-bottom: 1px solid #1a1f3a;
    font-size: 0.82rem;
}
.pm-earn-ticker { font-weight: 800; color: #c5cae9; width: 60px; }
.pm-earn-name   { color: #6e7aaa; font-size: 0.75rem; flex: 1; }
.pm-earn-time   { font-size: 0.7rem; padding: 2px 6px; border-radius: 4px; font-weight: 700; }
.pm-earn-bmo    { background: #1a2e10; color: #69f0ae; }
.pm-earn-amc    { background: #2a1810; color: #ffab40; }
.pm-earn-tns    { background: #1e1e30; color: #9fa8da; }
.pm-gap-row {
    display: inline-flex; align-items: center; gap: 8px;
    background: #141830; border: 1px solid #2a2f5a;
    border-radius: 8px; padding: 6px 10px; margin: 3px;
    font-size: 0.8rem;
}
.pm-gap-ticker { font-weight: 800; color: #e8eaf6; }
.pm-gap-pct    { font-weight: 700; color: #69f0ae; }
</style>
""", unsafe_allow_html=True)

    # ── Earnings calendar ─────────────────────────────────────────────────────
    earnings = fetch_earnings_calendar(days_ahead=1)
    today_earn    = [e for e in earnings if e["date_label"] == "TODAY"]
    tomorrow_earn = [e for e in earnings if e["date_label"] == "TOMORROW"]

    # ── Pre-market gaps ───────────────────────────────────────────────────────
    pm_gaps = fetch_premarket_gaps(top_n=20) if is_pm else []

    earn_html = ""
    for section_label, section_items in [("Today", today_earn), ("Tomorrow", tomorrow_earn)]:
        if not section_items:
            continue
        earn_html += f"<div class='pm-section-label'>📅 {section_label}'s Earnings</div>"
        for e in section_items[:12]:
            t = e.get("time","?")
            time_cls = "pm-earn-bmo" if "BMO" in t else ("pm-earn-amc" if "AMC" in t else "pm-earn-tns")
            time_lbl = "PRE-OPEN" if "BMO" in t else ("AFTER-CLOSE" if "AMC" in t else t)
            eps = f" · EPS est: {e['eps_est']}" if e.get("eps_est") else ""
            earn_html += f"""
<div class='pm-earn-row'>
  <div class='pm-earn-ticker'>{e['ticker']}</div>
  <div class='pm-earn-name'>{e.get('company','')} {eps}</div>
  <span class='pm-earn-time {time_cls}'>{time_lbl}</span>
</div>"""

    if not earn_html:
        earn_html = "<div style='color:#3a3f6a;font-size:0.8rem;padding:4px 0'>No earnings data found — check tomorrow morning.</div>"

    gaps_html = ""
    if pm_gaps:
        gaps_html = "<div class='pm-section-label'>🚀 Pre-Market Gap Leaders Right Now</div><div style='display:flex;flex-wrap:wrap;gap:4px;margin-top:4px'>"
        for g in pm_gaps[:15]:
            pct = g.get("pm_gap_pct", 0)
            clr = "#69f0ae" if pct >= 50 else ("#c9924a" if pct >= 20 else "#9fa8da")
            gaps_html += f"""
<div class='pm-gap-row'>
  <span class='pm-gap-ticker'>{g['ticker']}</span>
  <span class='pm-gap-pct' style='color:{clr}'>+{pct:.1f}%</span>
</div>"""
        gaps_html += "</div>"
    elif is_pm:
        gaps_html = "<div style='color:#3a3f6a;font-size:0.8rem;padding:4px 0'>Fetching pre-market movers…</div>"

    phase = "🌅 PRE-MARKET" if is_pm else "🔔 OPENING BELL"
    dot_clr = "#7c83f5" if is_pm else "#4caf82"

    st.markdown(f"""
<div class='pm-panel'>
  <div class='pm-header'>
    <span class='pm-dot' style='background:{dot_clr}'></span>
    <span class='pm-title'>{phase} INTELLIGENCE</span>
    <span class='pm-ts'>Updated {now_str} · auto-refresh 60s</span>
  </div>
  {earn_html}
  {gaps_html}
</div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# NTCL WATCH — permanent monitor (module-level for @st.fragment)
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_data(ttl=180)
def _fetch_ntcl_data() -> dict:
    """Fetch live NTCL price, technicals, and latest news. Cached 3 min."""
    out = {"error": None}
    try:
        tk   = yf.Ticker("NTCL")
        info = tk.info or {}

        hist = tk.history(period="5d", interval="1d")
        hist5m = tk.history(period="1d", interval="5m")

        if hist.empty:
            out["error"] = "No data"
            return out

        cp   = float(hist["Close"].iloc[-1])
        prev = float(hist["Close"].iloc[-2]) if len(hist) >= 2 else cp
        chg  = (cp - prev) / prev * 100 if prev else 0.0
        vol  = int(hist["Volume"].iloc[-1]) if "Volume" in hist.columns else 0

        # 5-day range
        hi5  = float(hist["High"].max())
        lo5  = float(hist["Low"].min())

        # VWAP from 5-min today
        vwap = None
        if not hist5m.empty and "Volume" in hist5m.columns:
            h5 = hist5m.dropna()
            if not h5.empty:
                typical = (h5["High"] + h5["Low"] + h5["Close"]) / 3
                total_vol = h5["Volume"].sum()
                if total_vol > 0:
                    vwap = float((typical * h5["Volume"]).sum() / total_vol)

        # Support / Resistance (5-day pivot)
        pivot = float((hist["High"].iloc[-1] + hist["Low"].iloc[-1] + hist["Close"].iloc[-1]) / 3)
        r1    = 2 * pivot - float(hist["Low"].iloc[-1])
        s1    = 2 * pivot - float(hist["High"].iloc[-1])

        # News
        raw_news = tk.news or []
        news_items = [_parse_news_item(n) for n in raw_news[:6]]

        # Float & market cap
        float_shares = info.get("floatShares", 0) or 0
        mkt_cap      = info.get("marketCap", 0) or 0
        short_pct    = info.get("shortPercentOfFloat", None)

        out.update({
            "price":  cp,
            "change": chg,
            "volume": vol,
            "hi5": hi5, "lo5": lo5,
            "vwap": vwap,
            "pivot": pivot, "r1": r1, "s1": s1,
            "float_shares": float_shares,
            "mkt_cap": mkt_cap,
            "short_pct": short_pct,
            "news": news_items,
            "name": info.get("longName", "NTCL"),
        })
    except Exception as e:
        out["error"] = str(e)[:80]
    return out


@st.fragment(run_every=180)
def render_ntcl_watch():
    """Permanent NTCL position monitor — auto-refreshes every 3 minutes."""
    d = _fetch_ntcl_data()

    price     = d.get("price", 0) or 0
    change    = d.get("change", 0) or 0
    chg_col   = "#e05c5c" if change < 0 else "#4caf82"
    chg_arrow = "▼" if change < 0 else "▲"
    price_str = f"${price:.4f}" if price < 1 else f"${price:.2f}"
    now_str   = datetime.now().strftime("%H:%M:%S")

    st.markdown("""
<style>
.ntcl-panel {
    background: linear-gradient(135deg, #0d1f1a 0%, #0a1628 100%);
    border: 1.5px solid #2e7d52;
    border-radius: 12px;
    padding: 16px 20px 14px;
    margin-bottom: 18px;
    position: relative;
}
.ntcl-badge {
    display: inline-block;
    background: #2e7d52;
    color: #d4f5e3;
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    padding: 2px 8px;
    border-radius: 4px;
    margin-right: 8px;
}
.ntcl-ticker {
    font-size: 1.5rem;
    font-weight: 800;
    color: #4cdf8a;
    letter-spacing: 0.04em;
}
.ntcl-name {
    font-size: 0.78rem;
    color: #6e9e80;
    margin-top: 1px;
}
.ntcl-price {
    font-size: 2rem;
    font-weight: 900;
    letter-spacing: -0.02em;
}
.ntcl-meta-row {
    display: flex;
    gap: 18px;
    flex-wrap: wrap;
    margin-top: 10px;
    font-size: 0.78rem;
}
.ntcl-kv { color: #8aacb0; }
.ntcl-kv b { color: #c5e8d0; }
.ntcl-news-title {
    font-size: 0.82rem;
    color: #b0c8ba;
    line-height: 1.4;
    padding: 4px 0;
    border-bottom: 1px solid #1a2e24;
}
.ntcl-news-meta { font-size: 0.7rem; color: #4a6855; }
.ntcl-ts { position: absolute; top: 12px; right: 16px; font-size: 0.65rem; color: #2e5040; }
</style>
""", unsafe_allow_html=True)

    if d.get("error"):
        st.markdown(f"""
<div class='ntcl-panel'>
  <span class='ntcl-badge'>MY POSITION</span>
  <span class='ntcl-ticker'>NTCL</span>
  <div style='color:#e05c5c;margin-top:8px;font-size:0.85rem'>⚠️ Data unavailable: {d['error']}</div>
</div>""", unsafe_allow_html=True)
        return

    vwap_str  = f"${d['vwap']:.4f}" if d.get("vwap") and price < 1 else (f"${d['vwap']:.2f}" if d.get("vwap") else "—")
    float_str = f"{d['float_shares']/1e6:.1f}M" if d.get("float_shares") else "—"
    short_str = f"{d['short_pct']*100:.1f}%" if d.get("short_pct") else "—"
    mkt_str   = _fmt_large(d["mkt_cap"]) if d.get("mkt_cap") else "—"

    # Colour zones
    vwap  = d.get("vwap")
    vs_vwap_html = ""
    if vwap:
        diff_pct = (price - vwap) / vwap * 100
        diff_col = "#4caf82" if diff_pct >= 0 else "#e05c5c"
        vs_vwap_html = f"<span style='color:{diff_col};font-weight:700'>{diff_pct:+.1f}% vs VWAP</span>"

    news_html = ""
    for n in d.get("news", []):
        title = n.get("title", "")
        pub   = n.get("publisher", "")
        link  = n.get("link", "")
        if not title:
            continue
        lnk_html = f"<a href='{link}' target='_blank' style='color:#3a7d55;text-decoration:none'>[read]</a>" if link else ""
        news_html += f"""
<div class='ntcl-news-title'>{title} {lnk_html}
  <div class='ntcl-news-meta'>{pub}</div>
</div>"""

    def _pf(v):
        v = v or 0
        return f"${v:.4f}" if v < 1 else f"${v:.2f}"

    hi5_str   = _pf(d.get('hi5', 0))
    lo5_str   = _pf(d.get('lo5', 0))
    pivot_str = _pf(d.get('pivot', 0))
    r1_str    = _pf(d.get('r1', 0))
    s1_str    = _pf(d.get('s1', 0))

    st.markdown(f"""
<div class='ntcl-panel'>
  <div class='ntcl-ts'>Updated {now_str} · auto-refresh 3m</div>
  <div style='display:flex;align-items:flex-start;gap:24px;flex-wrap:wrap'>
    <div>
      <span class='ntcl-badge'>MY POSITION</span>
      <span class='ntcl-ticker'>NTCL</span>
      <div class='ntcl-name'>{d.get('name','')}</div>
    </div>
    <div>
      <div class='ntcl-price' style='color:{chg_col}'>{price_str}</div>
      <div style='color:{chg_col};font-size:0.9rem;font-weight:700'>
        {chg_arrow} {abs(change):.2f}% today
      </div>
      {vs_vwap_html}
    </div>
    <div class='ntcl-meta-row'>
      <div class='ntcl-kv'>5d High <b>{hi5_str}</b></div>
      <div class='ntcl-kv'>5d Low  <b>{lo5_str}</b></div>
      <div class='ntcl-kv'>VWAP <b>{vwap_str}</b></div>
      <div class='ntcl-kv'>Pivot <b>{pivot_str}</b></div>
      <div class='ntcl-kv'>R1 <b style='color:#e0a84a'>{r1_str}</b></div>
      <div class='ntcl-kv'>S1 <b style='color:#5a9be0'>{s1_str}</b></div>
      <div class='ntcl-kv'>Float <b>{float_str}</b></div>
      <div class='ntcl-kv'>Short % <b>{short_str}</b></div>
      <div class='ntcl-kv'>Mkt Cap <b>{mkt_str}</b></div>
    </div>
  </div>
  <div style='margin-top:14px'>
    <div style='font-size:0.72rem;color:#2e5040;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:6px'>
      Latest News
    </div>
    {news_html if news_html else "<div style='color:#2e5040;font-size:0.8rem'>No recent news found.</div>"}
  </div>
</div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# DYNAMIC PICKS — helper + fragment (must be module-level for @st.fragment)
# ═══════════════════════════════════════════════════════════════════════════════

def _build_card_html(r: dict, news: dict) -> None:
    """Render one day-trade pick card from a pre-evaluated row dict."""
    ticker    = r["Ticker"]
    price     = r["Price"]
    gap       = r["Gap %"]
    vr        = r["Vol Ratio"]
    score     = r["Score"]
    tags      = r.get("Tags", [])
    s_label   = r.get("Strength", "")
    s_color   = r.get("StrColor", "#8892c8")
    s_stars   = r.get("Stars", "")
    hist_warn = r.get("HistWarn", "")
    direction = r["Direction"]
    levels    = r["levels"]   # pre-computed by evaluate_stock_live
    candle_check = r["candle_check"]

    bear_case_scale = max(levels["t3_pct"], levels["stop_pct"], 0.01)

    # ── AI badge ──────────────────────────────────────────────────────────────
    conf_score    = r.get("conf_score")
    raw_score     = r.get("conf_raw", conf_score)
    conf_reason   = r.get("conf_reason", "")
    conf_time     = r.get("conf_time", "")
    conf_warnings = r.get("conf_warnings", [])
    conf_pens     = r.get("conf_penalties", {})
    conf_total_pen= conf_pens.get("total", 0)
    # New sentiment fields
    _ci_full    = load_confidence_scores().get(r.get("Ticker",""), {})
    sentiment   = _ci_full.get("sentiment", "")
    hold_time   = _ci_full.get("hold_time", "")
    catalysts   = _ci_full.get("catalysts", [])
    risks       = _ci_full.get("risks", [])

    if conf_score is None:
        conf_badge = "<span style='background:#1a1d30;color:#5a6080;border:1px solid #2a2f4a;border-radius:5px;padding:2px 8px;font-size:0.72rem;margin-left:6px'>🤖 Scoring...</span>"
    elif conf_score >= 70:
        conf_badge = f"<span style='background:#132010;color:#4caf82;border:1px solid #4caf8244;border-radius:5px;padding:2px 8px;font-size:0.72rem;font-weight:700;margin-left:6px'>🤖 AI {conf_score}/100 ▲ HIGH</span>"
    elif conf_score >= 45:
        conf_badge = f"<span style='background:#1f1a0a;color:#c9924a;border:1px solid #c9924a44;border-radius:5px;padding:2px 8px;font-size:0.72rem;font-weight:700;margin-left:6px'>🤖 AI {conf_score}/100 → MED</span>"
    else:
        conf_badge = f"<span style='background:#241818;color:#e05c5c;border:1px solid #e05c5c44;border-radius:5px;padding:2px 8px;font-size:0.72rem;font-weight:700;margin-left:6px'>🤖 AI {conf_score}/100 ▼ LOW</span>"

    if conf_score is not None:
        _ts = f"<span style='color:#3a3f5a;margin-left:6px'>· {conf_time}</span>" if conf_time else ""
        _pl = ""
        if conf_total_pen > 0:
            _pp = []
            if conf_pens.get("timing"):        _pp.append(f"⏰-{conf_pens['timing']}")
            if conf_pens.get("volume"):        _pp.append(f"📉-{conf_pens['volume']}")
            if conf_pens.get("gap"):           _pp.append(f"📊-{conf_pens['gap']}")
            if conf_pens.get("market"):        _pp.append(f"🌍-{conf_pens['market']}")
            if conf_pens.get("float"):         _pp.append(f"🔢-{conf_pens['float']}")
            if conf_pens.get("intraday_move"): _pp.append(f"📈-{conf_pens['intraday_move']}")
            if conf_pens.get("multiday_run"):  _pp.append(f"🏃-{conf_pens['multiday_run']}")
            _pl = (f"<div style='font-size:0.7rem;color:#c9924a;margin-top:2px'>"
                   f"⚠️ Raw {raw_score}−{conf_total_pen}=<b>{conf_score}</b> &nbsp;"
                   + " ".join(_pp) + "</div>")
        _wl = "".join(f"<div style='font-size:0.7rem;color:#7a82a8;margin-top:1px'>{w}</div>"
                      for w in conf_warnings)

        # Sentiment pill colours
        _sent_clr = {"BUY":"#4caf82","SELL":"#e05c5c","VOLATILE":"#c9924a","HOLD":"#6272a4"}.get(sentiment,"#5a6080")
        _hold_clr = {"INTRADAY":"#4caf82","1-3 DAYS":"#69f0ae","1 WEEK+":"#c9924a","AVOID":"#e05c5c"}.get(hold_time,"#5a6080")

        _sentiment_html = ""
        if sentiment or hold_time:
            _sent_pill = (f"<span style='background:{_sent_clr}22;color:{_sent_clr};border:1px solid {_sent_clr}55;"
                          f"border-radius:4px;padding:1px 7px;font-size:0.7rem;font-weight:700;margin-right:6px'>"
                          f"{sentiment}</span>") if sentiment else ""
            _hold_pill = (f"<span style='background:{_hold_clr}22;color:{_hold_clr};border:1px solid {_hold_clr}55;"
                          f"border-radius:4px;padding:1px 7px;font-size:0.7rem;font-weight:700;margin-right:6px'>"
                          f"⏱ {hold_time}</span>") if hold_time else ""
            _cat_html  = "".join(f"<span style='color:#4caf82;font-size:0.68rem;margin-right:6px'>✅ {c}</span>"
                                 for c in catalysts)
            _risk_html = "".join(f"<span style='color:#e05c5c;font-size:0.68rem;margin-right:6px'>⚠️ {r2}</span>"
                                 for r2 in risks)
            _sentiment_html = (f"<div style='margin-top:5px;display:flex;flex-wrap:wrap;gap:2px;align-items:center'>"
                               f"{_sent_pill}{_hold_pill}{_cat_html}{_risk_html}</div>")

        conf_reason_html = (
            f"<div style='background:#161929;border-radius:6px;padding:6px 10px;"
            f"margin-top:4px;border:1px solid #2a2f4a'>"
            f"<div style='font-size:0.72rem;color:#7a82a8'>🤖 <i>{conf_reason}</i>{_ts}</div>"
            f"{_sentiment_html}{_pl}{_wl}</div>"
        ) if (conf_reason or conf_warnings or sentiment) else ""
    else:
        conf_reason_html = ""

    # ── Price vs levels ────────────────────────────────────────────────────────
    t1p = round((levels['t1'] - price) / price * 100, 1) if price > 0 else 0
    t2p = round((levels['t2'] - price) / price * 100, 1) if price > 0 else 0
    t3p = round((levels['t3'] - price) / price * 100, 1) if price > 0 else 0
    stp = round(abs(levels['stop'] - levels['entry']) / levels['entry'] * 100, 1) if levels['entry'] > 0 else 0
    entry_status = "✅ above entry — signal active" if price >= levels['entry'] else f"⏳ waiting for ${levels['entry']}"

    # ── Candle banner ──────────────────────────────────────────────────────────
    cs = candle_check["status"]
    if cs == "confirmed":
        cb_bg="#132010"; cb_bdr="#4caf82"; cb_ico="✅"; cb_clr="#4caf82"
        cb_title="5-MIN CANDLE CONFIRMED — ENTRY SIGNAL ACTIVE"
        cb_msg=(f"Last candle at <b>{candle_check['candle_time']}</b> closed at "
                f"<b>${candle_check['last_close']}</b> — above entry ${levels['entry']}. "
                f"<b>You can enter the trade now.</b>")
    elif cs == "falling":
        _dp  = candle_check.get("drop_pct", 0)
        _fdt = candle_check.get("fall_detail", f"Price {_dp}% below today's peak.")
        cb_bg="#2a0a0a"; cb_bdr="#ff5252"; cb_ico="🚨"; cb_clr="#ff5252"
        cb_title="STOCK IS FALLING — DO NOT ENTER"
        cb_msg=(f"{_fdt} Current: <b>${candle_check.get('live_price','?')}</b>. "
                f"<b>Skip this trade.</b>")
    elif cs == "not_yet":
        cb_bg="#1f1a0a"; cb_bdr="#c9924a"; cb_ico="⏳"; cb_clr="#c9924a"
        cb_title="WAITING — 5-MIN CANDLE NOT YET CONFIRMED"
        cb_msg=(f"Last candle at <b>{candle_check.get('candle_time','?')}</b> closed "
                f"<b>${candle_check.get('last_close','?')}</b> — still below entry ${levels['entry']}.")
    elif cs == "no_data":
        cb_bg="#1a1d30"; cb_bdr="#3a3f5a"; cb_ico="📵"; cb_clr="#6272a4"
        cb_title="MARKET CLOSED / NO INTRADAY DATA"
        cb_msg="No 5-min data. Market may be closed."
    else:
        cb_bg="#1a1d30"; cb_bdr="#3a3f5a"; cb_ico="⚠️"; cb_clr="#7a82a8"
        cb_title="COULD NOT CHECK CANDLE"
        cb_msg="Could not fetch 5-min data."

    candle_html = (f"<div style='background:{cb_bg};border:1px solid {cb_bdr};"
                   f"border-radius:7px;padding:8px 12px;margin-bottom:10px'>"
                   f"<div style='font-size:0.72rem;font-weight:700;color:{cb_clr};"
                   f"text-transform:uppercase;letter-spacing:1px;margin-bottom:3px'>"
                   f"{cb_ico} {cb_title}</div>"
                   f"<div style='font-size:0.78rem;color:#a8aece'>{cb_msg}</div></div>")

    # ── Strategy ───────────────────────────────────────────────────────────────
    if abs(gap) >= 3 and vr >= 3:
        strategy    = "Gap & Go — enter on break of open, ride momentum"
        entry_guide = f"Wait for first 5-min candle to close above ${levels['entry']:.2f}, then enter"
        exit_guide  = f"Scale out 50% at T1 (${levels['t1']}), trail stop to entry, close rest at T2 (${levels['t2']})"
    elif vr >= 5:
        strategy    = "Volume Spike Play — enter early, tight stop below low"
        entry_guide = f"Enter near ${levels['entry']:.2f} within first 15 min — do not chase"
        exit_guide  = f"Take 60% profit at T1 (${levels['t1']}). Move stop to breakeven. Exit rest by 2pm ET"
    elif abs(r.get("Momentum 3D", 0)) >= 10:
        strategy    = "Momentum Continuation — ride 3-day trend"
        entry_guide = f"Enter on any dip to ${levels['entry']:.2f} — avoid buying into a spike"
        exit_guide  = f"Target T1 (${levels['t1']}) for quick profit, hold partial to T2 (${levels['t2']})"
    elif news.get("momentum", 0) >= 4:
        strategy    = "News Catalyst Play — enter on confirmation candle"
        entry_guide = f"Wait for first green candle after news, enter above ${levels['entry']:.2f}"
        exit_guide  = f"Exit 50% at T1 (${levels['t1']}). Hard stop at ${levels['stop']}"
    else:
        strategy    = "Range Breakout — wait for break above/below day range"
        entry_guide = f"Enter ONLY on confirmed break of ${levels['entry']:.2f} with volume"
        exit_guide  = f"First target ${levels['t1']}. Do not hold through lunch (12-2pm ET)"

    tag_html = "".join(f"<span class='dt-tag {tc}'>{tl}</span>" for tl, tc in tags)
    sig_html = ""
    for stype, sname in news.get("signals", [])[:4]:
        sc = "#4caf82" if stype == "momentum" else ("#6898c8" if stype == "reversal" else "#e05c5c")
        sig_html += f"<span style='color:{sc};font-size:0.72rem;margin-right:8px'>● {sname}</span>"
    art_html = ""
    for art in news.get("articles", [])[:2]:
        atitle = art.get("title","")[:80]; alink = art.get("link",""); apub = art.get("publisher","")
        lnk = f'<a href="{alink}" target="_blank" style="color:#7986cb">🔗</a>' if alink else ""
        art_html += f"<div class='news-item'><div class='news-title'>📰 {atitle}</div><div class='news-meta'>{apub} {lnk}</div></div>"

    hist_warn_html = (f"<div style='background:#1f1200;border:1px solid #c9924a55;border-radius:6px;"
                      f"padding:6px 10px;font-size:0.75rem;color:#c9924a;margin-bottom:8px'>"
                      f"📚 {hist_warn}</div>" if hist_warn else "")

    clr       = "#4caf82" if direction == "LONG" else "#e05c5c"
    arrow     = "▲ LONG" if direction == "LONG" else "▼ SHORT"
    gap_color = "#4caf82" if gap >= 0 else "#e05c5c"
    card_cls  = "dt-card-long" if direction == "LONG" else "dt-card-short"
    if price < 5:   cat_badge = "<span class='dt-tag tag-penny'>🪙 PENNY &lt;$5</span>"
    elif price < 50: cat_badge = "<span class='dt-tag tag-momo'>📦 SMALL $5–$50</span>"
    elif price < 200:cat_badge = "<span class='dt-tag tag-gap'>📈 MEDIUM $50–$200</span>"
    else:           cat_badge = "<span class='dt-tag tag-vol'>🏦 LARGE &gt;$200</span>"

    html(f"""
<div class="dt-card {card_cls}">
{hist_warn_html}{candle_html}
<div style='display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:8px'>
<div>
<span class="dt-ticker">{ticker}</span>{cat_badge}{conf_badge}
<span class="badge" style='background:{clr}22;color:{clr};border:1px solid {clr}55;margin-left:8px'>{arrow}</span>
<div style='margin-top:5px'>{tag_html}</div>{conf_reason_html}
</div>
<div style='text-align:right'>
<div class="dt-price" style='color:{clr}'>${price}</div>
<div><span class='gap-badge' style='background:{gap_color}22;color:{gap_color}'>Gap {gap:+.2f}%</span></div>
<div style='margin-top:5px'><span style='color:{s_color};font-weight:700;font-size:0.85rem'>{s_stars} {s_label}</span>
<span style='color:#5a6080;font-size:0.72rem;margin-left:6px'>Score {score} · Vol {vr:.1f}x</span></div>
</div></div>
<div class='level-row'>
<div class='level-box'><div class='level-lbl'>Entry</div><div class='level-val' style='color:#c5cae9'>${levels['entry']}</div></div>
<div class='level-box'><div class='level-lbl'>Target 1</div><div class='level-val' style='color:#00e676'>${levels['t1']}</div></div>
<div class='level-box'><div class='level-lbl'>Target 2</div><div class='level-val' style='color:#69f0ae'>${levels['t2']}</div></div>
<div class='level-box'><div class='level-lbl'>Target 3 🚀</div><div class='level-val' style='color:#b9f6ca'>${levels['t3']}</div></div>
<div class='level-box'><div class='level-lbl'>Stop Loss</div><div class='level-val' style='color:#ff5252'>${levels['stop']}</div></div>
<div class='level-box'><div class='level-lbl'>Risk/Reward</div><div class='level-val'><span class='rr-pill'>1:{levels['rr']}</span></div></div>
</div>
<div style='background:#161929;border:1px solid #2a2f4a;border-radius:9px;padding:11px 14px;margin:8px 0;font-size:0.82rem'>
<div style='font-size:0.68rem;color:#5a6080;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px'>📍 Current Price vs Levels</div>
<div style='display:flex;flex-direction:column;gap:5px'>
<div style='display:flex;justify-content:space-between'><span style='color:#b9f6ca'>T3 🚀</span><span style='color:#b9f6ca;font-weight:600'>${levels['t3']}</span><span style='color:#4caf82'>+{t3p}% from here</span></div>
<div style='display:flex;justify-content:space-between'><span style='color:#69f0ae'>T2</span><span style='color:#69f0ae;font-weight:600'>${levels['t2']}</span><span style='color:#4caf82'>+{t2p}% from here</span></div>
<div style='display:flex;justify-content:space-between'><span style='color:#00e676'>T1</span><span style='color:#00e676;font-weight:600'>${levels['t1']}</span><span style='color:#4caf82'>+{t1p}% from here</span></div>
<div style='display:flex;justify-content:space-between;border-top:1px solid #2a2f4a;padding-top:5px;margin-top:2px'>
<span style='color:#cdd2ee;font-weight:700'>Price Now 🔵</span><span style='color:#cdd2ee;font-weight:700'>${price}</span><span style='color:#7986cb;font-size:0.75rem'>{entry_status}</span></div>
<div style='display:flex;justify-content:space-between'><span style='color:#c5cae9'>Entry</span><span style='color:#c5cae9;font-weight:600'>${levels['entry']}</span><span style='color:#7986cb'>trigger level</span></div>
<div style='display:flex;justify-content:space-between'><span style='color:#ff5252'>Stop</span><span style='color:#ff5252;font-weight:600'>${levels['stop']}</span><span style='color:#e05c5c'>-{stp}% from entry</span></div>
</div></div>
<div class='move-panel'>
<div class='move-panel-title'>📐 Projected Move from Entry (${levels['entry']})</div>
<div class='move-row'><div class='move-lbl'>Expected Move</div>
<div class='move-bar-track'><div class='move-bar-fill' style='width:{min(levels["expected_move_pct"]/bear_case_scale*100,100):.1f}%;background:#7986cb'></div></div>
<div class='move-val' style='color:#7986cb'>{levels["expected_move_pct"]:.2f}%</div>
<div class='move-dollar' style='color:#555'>${levels["day_range_usd"]}</div></div>
<div class='move-row'><div class='move-lbl'>T1 (+{levels["t1_pct"]:.2f}%)</div>
<div class='move-bar-track'><div class='move-bar-fill' style='width:{min(levels["t1_pct"]/bear_case_scale*100,100):.1f}%;background:#00c853'></div></div>
<div class='move-val' style='color:#00e676'>+{levels["t1_pct"]:.2f}%</div>
<div class='move-dollar' style='color:#555'>${abs(levels["t1"]-levels["entry"]):.2f}</div></div>
<div class='move-row'><div class='move-lbl'>T2 (+{levels["t2_pct"]:.2f}%)</div>
<div class='move-bar-track'><div class='move-bar-fill' style='width:{min(levels["t2_pct"]/bear_case_scale*100,100):.1f}%;background:#00e676'></div></div>
<div class='move-val' style='color:#69f0ae'>+{levels["t2_pct"]:.2f}%</div>
<div class='move-dollar' style='color:#555'>${abs(levels["t2"]-levels["entry"]):.2f}</div></div>
<div class='move-row'><div class='move-lbl'>T3 🚀 (+{levels["t3_pct"]:.2f}%)</div>
<div class='move-bar-track'><div class='move-bar-fill' style='width:{min(levels["t3_pct"]/bear_case_scale*100,100):.1f}%;background:#b9f6ca'></div></div>
<div class='move-val' style='color:#b9f6ca'>+{levels["t3_pct"]:.2f}%</div>
<div class='move-dollar' style='color:#555'>${abs(levels["t3"]-levels["entry"]):.2f}</div></div>
<div class='move-row'><div class='move-lbl'>Stop Loss (-{levels["stop_pct"]:.2f}%)</div>
<div class='move-bar-track'><div class='move-bar-fill' style='width:{min(levels["stop_pct"]/bear_case_scale*100,100):.1f}%;background:#ff5252'></div></div>
<div class='move-val' style='color:#ff5252'>-{levels["stop_pct"]:.2f}%</div>
<div class='move-dollar' style='color:#555'>${abs(levels["stop"]-levels["entry"]):.2f}</div></div>
</div>
<div class='strategy-label'>Strategy</div>
<div style='font-size:0.82rem;color:#a8aece;margin-bottom:6px'>💡 {strategy}</div>
<div style='background:#1a1d30;border-radius:8px;padding:10px 12px;margin:6px 0 8px 0;border:1px solid #2a2f4a'>
<div style='font-size:0.68rem;color:#5a6080;text-transform:uppercase;letter-spacing:1px;margin-bottom:6px'>📍 Entry / Exit Guidance</div>
<div style='font-size:0.82rem;color:#4caf82;margin-bottom:4px'>🟢 <b>Entry:</b> {entry_guide}</div>
<div style='font-size:0.82rem;color:#c9924a;margin-bottom:4px'>🟡 <b>Exit:</b> {exit_guide}</div>
<div style='font-size:0.82rem;color:#e05c5c'>🔴 <b>Hard Stop:</b> ${levels['stop']} (-{levels['stop_pct']:.2f}%) — exit immediately, no hoping</div>
</div>
{f"<div style='margin-bottom:6px'>{sig_html}</div>" if sig_html else ""}
{art_html}
</div>""")


@st.fragment(run_every=10)
def sim_auto_sell_watcher():
    """Checks every 30s if the auto-sell trigger has been hit for the active trade.
    Runs only when a trade is IN_TRADE with an auto_trigger set."""
    s   = st.session_state.get("sim_state")
    log = st.session_state.get("sim_log", [])
    if not s or s.get("status") != "IN_TRADE":
        return
    trigger = s.get("auto_trigger", "MANUAL")
    if trigger == "MANUAL":
        return

    # Map trigger to target price
    target_map = {"T1": s["t1"], "T2": s["t2"], "T3": s["t3"]}
    target_price = target_map.get(trigger)
    if not target_price:
        return

    shares_held = s.get("shares_held", 0)
    if shares_held == 0:
        return

    # Check market hours — only watch 9:30 AM – 4:00 PM ET
    try:
        import zoneinfo
        _et = zoneinfo.ZoneInfo("America/New_York")
    except Exception:
        from datetime import timezone, timedelta
        _et = timezone(timedelta(hours=-4))
    _now_et = datetime.now(_et)
    _tot    = _now_et.hour * 60 + _now_et.minute
    _dow    = _now_et.strftime("%A")
    if _dow in ("Saturday","Sunday") or not (9*60+30 <= _tot < 16*60):
        return   # market closed — don't watch

    # Fetch live price — fast_info for near real-time; 5m for intraday high
    try:
        live = get_live_price(s["ticker"])
        if live <= 0:
            return
        # Still need 5m data for intraday high (fast_info doesn't have it)
        _wdf = yf.download(s["ticker"], period="1d", interval="5m",
                           auto_adjust=True, progress=False)
        if isinstance(_wdf.columns, pd.MultiIndex):
            _wdf.columns = _wdf.columns.get_level_values(0)
        _wdf    = _wdf[_wdf["Volume"] > 0].dropna()
        intra_h = float(_wdf["High"].max()) if not _wdf.empty else live
    except Exception:
        return

    dp = s.get("dp", 4)

    # Check if intraday HIGH touched the target (not just close)
    if intra_h >= target_price:
        sell_price = round(max(live, target_price), dp)
        cash       = round(shares_held * sell_price, 2)

        if trigger == "T1":
            # Sell 50%, move stop to entry
            half = max(shares_held // 2, 1)
            s["shares_held"]    -= half
            s["shares_sold_t1"]  = half
            s["cash_from_t1"]    = round(half * sell_price, 2)
            action_note = f"AUTO-SELL T1: sold {half} shares @ ${sell_price:.{dp}f} → +${s['cash_from_t1']:,.2f} (50% locked)"
            action_label = "AUTO SELL T1"
            if s["shares_held"] == 0:
                s["status"] = "CLOSED"
        else:
            # T2 or T3 — sell everything
            s["shares_held"] = 0
            s["status"]      = "CLOSED"
            if trigger == "T2":
                s["cash_from_t2"] += cash
            else:
                s["cash_from_t3"] += cash
            action_note  = f"AUTO-SELL {trigger}: sold {shares_held} shares @ ${sell_price:.{dp}f} → +${cash:,.2f} (full position)"
            action_label = f"AUTO SELL {trigger}"

        log.append({
            "action": action_label,
            "price":  sell_price,
            "shares": shares_held if trigger != "T1" else max(shares_held // 2, 1),
            "value":  cash,
            "note":   action_note
        })
        st.session_state["sim_state"] = s
        st.session_state["sim_log"]   = log
        save_sim_trade(s, log)

        # Fire buy-flash toast with sell confirmation
        total_cash = (s.get("cash_from_t1",0) + s.get("cash_from_t2",0) +
                      s.get("cash_from_t3",0))
        total_pnl  = round(total_cash - s["actual_invest"], 2)

        st.success(f"✅ AUTO-SOLD {trigger} triggered! {action_note}")
        st.balloons()

        # Notification
        components.html(f"""<script>
(function(){{
  var doc = window.parent.document;
  var old = doc.getElementById('sell-toast'); if(old) old.remove();
  var t = doc.createElement('div');
  t.id = 'sell-toast';
  t.style.cssText = 'position:fixed;top:0;left:50%;transform:translateX(-50%);z-index:999999;'+
    'background:linear-gradient(90deg,#0d2a18,#132010,#0d2a18);border:2px solid #4caf82;'+
    'border-top:none;border-radius:0 0 14px 14px;padding:12px 28px 14px;'+
    'display:flex;align-items:center;gap:12px;box-shadow:0 4px 32px rgba(76,175,130,0.5);'+
    'font-family:Inter,sans-serif;cursor:pointer;animation:toast-drop 0.35s cubic-bezier(.22,1,.36,1)';
  t.innerHTML =
    '<span style="font-size:1.4rem">💰</span>' +
    '<div>' +
    '<div style="font-size:0.72rem;color:#3fa854;text-transform:uppercase;letter-spacing:1.5px;font-weight:700">AUTO-SOLD — {trigger} REACHED</div>' +
    '<div style="font-size:1rem;font-weight:800;color:#cdd2ee">{s["ticker"]} · {action_label}</div>' +
    '<div style="font-size:0.75rem;color:#7a82a8">P&L so far: {"+$" if total_pnl>=0 else "-$"}{abs(total_pnl):,.2f} · Click to dismiss</div>' +
    '</div>' +
    '<span onclick="this.parentNode.remove()" style="color:#3a3f5a;font-size:1.1rem;cursor:pointer;margin-left:8px">✕</span>';
  t.onclick = function(){{ t.remove(); }};
  doc.body.appendChild(t);
  // Desktop notifications removed — toast inside Chrome tab is sufficient
}})();
</script>""", height=0)

        st.rerun()

    else:
        # Show live status quietly (no rerun needed)
        _pct_to_go = round((target_price - live) / live * 100, 2) if live > 0 else 0
        st.caption(
            f"🤖 Auto-watcher: {s['ticker']} @ ${live:.{dp}f} — "
            f"watching for {trigger} at ${target_price} "
            f"(+{_pct_to_go:.1f}% to go) · checks every 10s"
        )


@st.fragment(run_every=60)
def render_dynamic_picks():
    """Auto-reruns every 60 s. Reads scored_df from session state,
    re-evaluates every stock live, and renders three tiers."""
    if "dt_results" not in st.session_state:
        return

    scored_df   = st.session_state["dt_results"]
    news_cache  = st.session_state.get("dt_news_cache", {})
    conf_scores = load_confidence_scores()

    # Read filter widgets from session state (set by outer scope widgets)
    _dir_long   = st.session_state.get("dir_long",  True)
    _dir_short  = st.session_state.get("dir_short", False)
    _top_picks  = st.session_state.get("dt_n",      15)
    _min_str    = st.session_state.get("dt_min_str", "Any")
    _str_order  = {"SPECULATIVE": 0, "LOW": 1, "MODERATE": 2, "HIGH": 3, "VERY HIGH": 4}
    _min_str_val= {"Any":0,"LOW+":1,"MODERATE+":2,"HIGH+":3,"VERY HIGH only":4}.get(_min_str, 0)

    # Re-evaluate every stock live
    live_rows = []
    for _, row in scored_df.iterrows():
        d = row["Direction"]
        if d == "LONG"  and not _dir_long:  continue
        if d == "SHORT" and not _dir_short: continue
        if _str_order.get(row.get("Strength",""), 0) < _min_str_val: continue
        ev = evaluate_stock_live(row.to_dict(), conf_scores)
        live_rows.append(ev)

    # Sort: READY first, then WATCHING, SKIP last; within tier by live_sort_key desc
    live_rows.sort(key=lambda r: r["live_sort_key"], reverse=True)

    # Limit to top_picks
    live_rows = live_rows[:_top_picks]

    ready    = [r for r in live_rows if r["tier"] == "READY"]
    watching = [r for r in live_rows if r["tier"] == "WATCHING"]
    skipped  = [r for r in live_rows if r["tier"] == "SKIP"]

    now_str = datetime.now().strftime("%H:%M:%S")
    st.markdown(
        f"<div style='color:#3a3f5a;font-size:0.72rem;text-align:right;margin-bottom:10px'>"
        f"Live — evaluated at {now_str} · auto-refreshes every 60s</div>",
        unsafe_allow_html=True
    )

    # ── SECTION 1: READY TO TRADE ──────────────────────────────────────────────
    html(f"""
<div class="dt-section-ready">
<div class="dt-section-header" style="color:#4caf82">
  <span class="dt-ready-pulse"></span>
  READY TO TRADE NOW &nbsp;
  <span style="font-size:0.8rem;font-weight:400;color:#3fa854">
    {len(ready)} stock{'s' if len(ready)!=1 else ''} · candle confirmed
  </span>
</div>""")
    if not ready:
        html("<div style='color:#2a4a2a;font-size:0.88rem;padding:8px 0'>"
             "No stocks have a confirmed entry candle right now. "
             "Watching below...</div>")
    else:
        for r in ready:
            _build_card_html(r, news_cache.get(r["Ticker"], {}))
    html("</div>")

    # ── BUY FLASH ALERT — only fires for NEW confirmations, only when tab is visible ──
    if ready:
        _tickers_ready  = [r["Ticker"] for r in ready]
        _prices_ready   = [str(r["Price"]) for r in ready]
        _entries_ready  = [str(r["levels"]["entry"]) for r in ready]
        _t1s_ready      = [str(r["levels"]["t1"]) for r in ready]
        components.html(f"""
<script>
(function() {{
  var doc     = window.parent.document;
  var tickers = {_tickers_ready};
  var prices  = {_prices_ready};
  var entries = {_entries_ready};
  var t1s     = {_t1s_ready};
  var label   = tickers.length === 1
    ? tickers[0] + ' @ $' + prices[0]
    : tickers.length + ' stocks: ' + tickers.join(', ');

  // ── Market hours guard: 9:30 AM – 4:00 PM ET only ────────────────────────
  var now = new Date();
  var et  = new Date(now.toLocaleString('en-US', {{timeZone: 'America/New_York'}}));
  var dow = et.getDay(); // 0=Sun, 6=Sat
  var totalMin = et.getHours() * 60 + et.getMinutes();
  if (dow === 0 || dow === 6 || totalMin < 9*60+30 || totalMin >= 16*60) {{
    return;  // market closed — no buy popup
  }}

  // ── Dedup: only alert for tickers we haven't already toasted ─────────────
  window._alertedTickers = window._alertedTickers || {{}};
  var newTickers = tickers.filter(function(t) {{ return !window._alertedTickers[t]; }});
  if (newTickers.length === 0) return;   // already alerted for all of these
  newTickers.forEach(function(t) {{ window._alertedTickers[t] = true; }});

  // ── Remove stale toast ────────────────────────────────────────────────────
  var old = doc.getElementById('buy-flash-toast');
  if (old) old.remove();

  // ── Only flash & toast if the Streamlit tab is currently active ──────────
  var tabActive = (doc.visibilityState === 'visible');

  if (tabActive) {{
    // Full-screen green flash (250ms)
    var flash = doc.createElement('div');
    flash.style.cssText = 'position:fixed;top:0;left:0;width:100%;height:100%;' +
      'background:rgba(76,175,130,0.18);z-index:999998;pointer-events:none;transition:opacity 0.25s';
    doc.body.appendChild(flash);
    setTimeout(function(){{ flash.style.opacity='0'; }}, 250);
    setTimeout(function(){{ if(flash.parentNode) flash.remove(); }}, 520);
  }}

  // ── Toast banner (always create, drop-in only when tab visible) ───────────
  var toast = doc.createElement('div');
  toast.id  = 'buy-flash-toast';
  toast.style.cssText = [
    'position:fixed','top:0','left:50%',
    'transform:translateX(-50%)' + (tabActive ? '' : ' translateY(-110%)'),
    'z-index:999999',
    'background:linear-gradient(90deg,#0d2a18,#132010,#0d2a18)',
    'border:2px solid #4caf82','border-top:none',
    'border-radius:0 0 14px 14px',
    'padding:12px 28px 14px 28px',
    'display:flex','align-items:center','gap:14px',
    'box-shadow:0 4px 32px rgba(76,175,130,0.45)',
    'font-family:Inter,sans-serif','cursor:pointer',
    tabActive ? 'animation:toast-drop 0.35s cubic-bezier(.22,1,.36,1)' : 'opacity:0'
  ].join(';');

  var dot = doc.createElement('span');
  dot.style.cssText = 'width:13px;height:13px;border-radius:50%;background:#4caf82;flex-shrink:0;animation:dt-pulse 1s infinite';
  toast.appendChild(dot);

  var txt = doc.createElement('div');
  txt.innerHTML =
    '<div style="font-size:0.72rem;color:#3fa854;text-transform:uppercase;letter-spacing:1.5px;font-weight:700">🚀 BUY NOW — Entry Confirmed</div>' +
    '<div style="font-size:1.05rem;font-weight:800;color:#cdd2ee;margin-top:2px">' + label + '</div>' +
    '<div style="font-size:0.75rem;color:#7a82a8;margin-top:2px">5-min candle closed above entry · T1: $' + t1s[0] + ' · Click to dismiss</div>';
  toast.appendChild(txt);

  var closeBtn = doc.createElement('span');
  closeBtn.innerText = '✕';
  closeBtn.style.cssText = 'color:#3a3f5a;font-size:1.1rem;cursor:pointer;margin-left:8px;flex-shrink:0;line-height:1';
  closeBtn.onclick = function(e){{ e.stopPropagation(); toast.remove(); }};
  toast.appendChild(closeBtn);
  toast.onclick = function(){{ toast.remove(); }};
  doc.body.appendChild(toast);

  // When tab becomes visible, animate the toast in if it was hidden
  if (!tabActive) {{
    doc.addEventListener('visibilitychange', function _vis() {{
      if (doc.visibilityState === 'visible') {{
        var t = doc.getElementById('buy-flash-toast');
        if (t) {{
          t.style.opacity = '1';
          t.style.animation = 'toast-drop 0.35s cubic-bezier(.22,1,.36,1)';
          // Flash the screen too
          var fl = doc.createElement('div');
          fl.style.cssText = 'position:fixed;top:0;left:0;width:100%;height:100%;background:rgba(76,175,130,0.18);z-index:999998;pointer-events:none;transition:opacity 0.25s';
          doc.body.appendChild(fl);
          setTimeout(function(){{ fl.style.opacity='0'; }},250);
          setTimeout(function(){{ if(fl.parentNode) fl.remove(); }},520);
        }}
        doc.removeEventListener('visibilitychange', _vis);
      }}
    }});
  }}

  // Desktop notifications removed — toast inside Chrome tab is sufficient

  // ── Inject keyframes once ─────────────────────────────────────────────────
  if (!doc.getElementById('buy-flash-styles')) {{
    var st = doc.createElement('style');
    st.id  = 'buy-flash-styles';
    st.textContent =
      '@keyframes toast-drop{{from{{transform:translateX(-50%) translateY(-110%);opacity:0}}' +
      'to{{transform:translateX(-50%) translateY(0);opacity:1}}}}' +
      '@keyframes dt-pulse{{0%{{box-shadow:0 0 0 0 rgba(76,175,130,.8)}}' +
      '70%{{box-shadow:0 0 0 9px rgba(76,175,130,0)}}' +
      '100%{{box-shadow:0 0 0 0 rgba(76,175,130,0)}}}}';
    doc.head.appendChild(st);
  }}

  // ── On app open: reset the alerted set so fresh startup always alerts ─────
  // (stored in sessionStorage so it survives 60s fragment reruns but resets on new tab)
  var stored = sessionStorage.getItem('_alertedTickers');
  if (!stored) {{
    // First load of this browser session — clear the in-memory set so startup alerts fire
    window._alertedTickers = {{}};
  }}
  sessionStorage.setItem('_alertedTickers', JSON.stringify(window._alertedTickers));
}})();
</script>
""", height=0)

    # ── SECTION 2: WATCHING ────────────────────────────────────────────────────
    if watching:
        html(f"""
<div class="dt-section-watching">
<div class="dt-section-header" style="color:#c9924a">
  ⏳ WATCHING &nbsp;
  <span style="font-size:0.8rem;font-weight:400;color:#7a82a8">
    {len(watching)} stock{'s' if len(watching)!=1 else ''} · entry not yet confirmed
  </span>
</div>""")
        for r in watching:
            _build_card_html(r, news_cache.get(r["Ticker"], {}))
        html("</div>")

    # ── SECTION 3: SKIP (collapsed) ────────────────────────────────────────────
    if skipped:
        with st.expander(f"🚫 SKIP — {len(skipped)} disqualified "
                         f"(falling / low AI confidence)", expanded=False):
            for r in skipped:
                _cs = r.get("conf_score")
                html(f"""
<div class="skip-row">
  <span style='color:#e05c5c;font-weight:700;min-width:64px'>{r['Ticker']}</span>
  <span style='color:#5a6080;min-width:54px'>{r['Direction']}</span>
  <span style='color:#7a82a8;flex:1'>{r.get('skip_reason','disqualified')}</span>
  <span style='color:#3a3f5a;font-size:0.7rem'>
    AI: {_cs if _cs is not None else '—'} · Score: {r.get('Score',0)}
  </span>
</div>""")


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_overview, tab_predictions, tab_daytrade, tab_analyzer, tab_screener, tab_eod, tab_sim, tab_pump = st.tabs([
    "📊 Market Overview",
    "🔮 Top Mover Predictions",
    "⚡ Day Trade Picks",
    "🔬 Stock Analyzer",
    "🌐 Full Market Screener",
    "📋 EOD Review & Learning",
    "🎮 Trade Simulator",
    "🚨 Pump & Dump Radar"
])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — MARKET OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
with tab_overview:

    # Index bar
    with st.spinner("Loading market indices..."):
        indices = fetch_index_quotes()

    if indices:
        idx_cols = st.columns(len(indices))
        for col, (name, d) in zip(idx_cols, indices.items()):
            sign  = "+" if d["chg_pct"] >= 0 else ""
            color = "#4caf82" if d["chg_pct"] >= 0 else "#e05c5c"
            arrow = "▲" if d["chg_pct"] >= 0 else "▼"
            col.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{name}</div>
                <div class="metric-value">{d['price']:,.2f}</div>
                <div style='color:{color};font-size:0.9rem;font-weight:600'>{arrow} {sign}{d['chg_pct']:.2f}%</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Fetch stock data
    with st.spinner(f"Fetching {len(tickers)} stocks..."):
        df = fetch_quotes(tickers)

    if df.empty:
        st.error("No data returned. Check ticker symbols or try again.")
        st.stop()

    df = df.sort_values(sort_by, ascending=sort_asc).head(top_n).reset_index(drop=True)

    # KPI row
    st.markdown('<div class="section-header">Market Snapshot</div>', unsafe_allow_html=True)
    gainers = int((df["Change %"] > 0).sum())
    losers  = int((df["Change %"] < 0).sum())
    avg_chg = float(df["Change %"].mean())
    best    = df.loc[df["Change %"].idxmax()]
    worst   = df.loc[df["Change %"].idxmin()]

    for col, label, val, color in zip(
        st.columns(6),
        ["Stocks Shown",  "Gainers",   "Losers",
         "Avg Change %",  f"Best: {best['Ticker']}", f"Worst: {worst['Ticker']}"],
        [str(len(df)),    str(gainers), str(losers),
         f"{avg_chg:+.2f}%", f"{float(best['Change %']):+.2f}%", f"{float(worst['Change %']):+.2f}%"],
        ["#cdd2ee", "#4caf82", "#e05c5c",
         "#4caf82" if avg_chg >= 0 else "#e05c5c", "#4caf82", "#e05c5c"]
    ):
        col.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value" style='color:{color}'>{val}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Table + Heatmap
    col_table, col_heat = st.columns([1.1, 0.9])

    with col_table:
        st.markdown('<div class="section-header">Stock Quotes</div>', unsafe_allow_html=True)

        display_df = df.copy()
        display_df["Volume"]   = display_df["Volume"].apply(fmt_volume)
        display_df["Change %"] = display_df["Change %"].apply(lambda x: f"{x:+.2f}%")
        display_df["Change"]   = display_df["Change"].apply(lambda x: f"{x:+.2f}")

        def _style_signed(v):
            if not isinstance(v, str):
                return ""
            if v.startswith("+") and v not in ("+0.00", "+0.00%"):
                return "color:#00e676;font-weight:600"
            if v.startswith("-"):
                return "color:#ff5252;font-weight:600"
            return ""

        styled = (
            display_df[["Ticker", "Price", "Change", "Change %", "High", "Low", "Volume"]]
            .style
            .map(_style_signed, subset=["Change", "Change %"])
            .set_properties(**{
                "background-color": "#1e2235",
                "color": "#cdd2ee",
                "border": "1px solid #2d3154",
            })
            .set_table_styles([
                {"selector": "th", "props": [
                    ("background-color", "#1e2235"), ("color", "#8892c8"),
                    ("font-size", "0.78rem"), ("text-transform", "uppercase"),
                    ("letter-spacing", "0.5px"),
                ]},
                {"selector": "tr:hover td", "props": [("background-color", "#1e2235")]},
            ])
        )
        sel_overview = st.dataframe(
            styled, use_container_width=True, height=480,
            on_select="rerun", selection_mode="single-row", key="sel_overview"
        )
        sel_rows_ov = sel_overview.selection.get("rows", []) if sel_overview else []
        if sel_rows_ov:
            sel_ticker_ov = display_df["Ticker"].iloc[sel_rows_ov[0]]
            with st.expander(f"📊 {sel_ticker_ov} — Quick Detail", expanded=True):
                render_stock_detail_panel(sel_ticker_ov)

    with col_heat:
        st.markdown('<div class="section-header">Performance Heatmap</div>', unsafe_allow_html=True)

        heat_df  = df.sort_values("Change %", ascending=False).head(30)
        chg_vals = heat_df["Change %"].tolist()
        abs_max  = max(abs(min(chg_vals)), abs(max(chg_vals)), 0.01)

        fig_heat = go.Figure(go.Treemap(
            labels=heat_df["Ticker"].tolist(),
            parents=[""] * len(heat_df),
            values=[abs(v) + 0.5 for v in chg_vals],
            customdata=list(zip(heat_df["Price"], heat_df["Change %"])),
            hovertemplate="<b>%{label}</b><br>Price: $%{customdata[0]:.2f}<br>Change: %{customdata[1]:+.2f}%<extra></extra>",
            texttemplate="<b>%{label}</b><br>%{customdata[1]:+.2f}%",
            textfont=dict(size=13, color="white"),
            marker=dict(
                colors=chg_vals,
                colorscale=[
                    [0.0,  "#b71c1c"], [0.3, "#e53935"],
                    [0.45, "#ef9a9a"], [0.5, "#263238"],
                    [0.55, "#a5d6a7"], [0.7, "#43a047"],
                    [1.0,  "#1b5e20"],
                ],
                cmin=-abs_max, cmax=abs_max, showscale=True,
                colorbar=dict(
                    title=dict(text="Change %", font=dict(color="#8892c8")),
                    tickfont=dict(color="#8892c8"),
                    bgcolor="#1e2235", bordercolor="#2a2f4a", thickness=12,
                ),
            ),
        ))
        fig_heat.update_layout(
            paper_bgcolor="#16192a", plot_bgcolor="#16192a",
            margin=dict(t=10, l=0, r=0, b=0), height=480,
        )
        st.plotly_chart(fig_heat, use_container_width=True)

    # Top Movers bar
    st.markdown('<div class="section-header">Top Movers (% Change)</div>', unsafe_allow_html=True)
    movers = df.sort_values("Change %", ascending=False)
    bar_df = pd.concat([movers.head(5), movers.tail(5).sort_values("Change %")])
    fig_bar = go.Figure(go.Bar(
        x=bar_df["Ticker"],
        y=bar_df["Change %"],
        marker_color=["#4caf82" if v >= 0 else "#e05c5c" for v in bar_df["Change %"]],
        text=[f"{v:+.2f}%" for v in bar_df["Change %"]],
        textposition="outside",
        textfont=dict(color="#cdd2ee", size=12),
        hovertemplate="<b>%{x}</b><br>Change: %{y:+.2f}%<extra></extra>",
    ))
    fig_bar.update_layout(
        paper_bgcolor="#16192a", plot_bgcolor="#1e2235",
        font=dict(color="#cdd2ee"),
        xaxis=dict(tickfont=dict(size=12, color="#8892c8"), gridcolor="#2a2f4a"),
        yaxis=dict(tickfont=dict(size=11, color="#8892c8"), gridcolor="#2a2f4a",
                   zeroline=True, zerolinecolor="#3a3f5a"),
        margin=dict(t=20, l=20, r=20, b=20), height=300, showlegend=False,
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    # Intraday
    if detail_ticker:
        st.markdown(f'<div class="section-header">Intraday Chart — {detail_ticker}</div>',
                    unsafe_allow_html=True)
        with st.spinner(f"Loading intraday data for {detail_ticker}..."):
            intra = fetch_intraday(detail_ticker)

        time_col = "Datetime" if "Datetime" in intra.columns else "index" if "index" in intra.columns else None
        if not intra.empty and "Close" in intra.columns and time_col:
            open_price = float(intra["Open"].iloc[0])
            fig_intra = go.Figure()
            fig_intra.add_trace(go.Candlestick(
                x=intra[time_col],
                open=intra["Open"], high=intra["High"],
                low=intra["Low"],   close=intra["Close"],
                increasing_line_color="#4caf82",
                decreasing_line_color="#e05c5c",
                name=detail_ticker,
            ))
            fig_intra.add_hline(y=open_price, line_dash="dash", line_color="#6272a4",
                                annotation_text="Open", annotation_font_color="#6272a4")
            fig_intra.update_layout(
                paper_bgcolor="#16192a", plot_bgcolor="#1e2235",
                font=dict(color="#cdd2ee"),
                xaxis=dict(gridcolor="#2a2f4a", rangeslider_visible=False),
                yaxis=dict(gridcolor="#2a2f4a"),
                margin=dict(t=20, l=20, r=20, b=20), height=380,
            )
            st.plotly_chart(fig_intra, use_container_width=True)
        else:
            st.info(f"No intraday data for **{detail_ticker}** — market may be closed or ticker invalid.")

    rc1, rc2, rc3 = st.columns([1, 1, 4])
    with rc1:
        if st.button("🔄 Refresh", key="refresh_overview"):
            st.cache_data.clear(); st.rerun()
    st.markdown("""
    <hr style='border-color:#2d3154;margin-top:30px'>
    <div style='text-align:center;color:#555;font-size:0.75rem'>
        Data sourced from Yahoo Finance · Prices delayed ~15 min · Not financial advice
    </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — AI PREDICTIONS
# ═══════════════════════════════════════════════════════════════════════════════
with tab_predictions:

    st.markdown("""
    <h2 style='color:#c5cae9;font-size:1.4rem;margin-bottom:4px'>🔮 Today's Predicted Top Movers</h2>
    <p style='color:#6e7aaa;font-size:0.85rem'>
        Algorithmic sentiment analysis of the latest news headlines per stock.
        Signals are scored across <b>earnings, upgrades/downgrades, FDA events, deals, and market sentiment</b>.
    </p>
    <div style='background:#1a1d2e;border:1px solid #ff9800;border-radius:8px;padding:10px 16px;
                margin-bottom:18px;font-size:0.8rem;color:#ffb300'>
        ⚠️ <b>Disclaimer:</b> These are algorithmic predictions based on news sentiment — not financial advice.
        Always do your own research before investing.
    </div>
    """, unsafe_allow_html=True)

    pred_list  = st.selectbox("Analyze watchlist", list(WATCHLISTS.keys()), key="pred_list")
    max_stocks = st.slider("Number of stocks to analyze", 10, 30, 20, key="pred_n")

    analyze_tickers = WATCHLISTS[pred_list][:max_stocks]

    run_btn = st.button("🚀 Run Prediction Analysis")

    if run_btn or "pred_results" in st.session_state:

        if run_btn:
            st.cache_data.clear()
            results = []
            prog = st.progress(0, text="Fetching news & scoring stocks...")
            for i, t in enumerate(analyze_tickers):
                results.append(fetch_news_and_score(t))
                prog.progress((i + 1) / len(analyze_tickers),
                              text=f"Analyzing {t} ({i+1}/{len(analyze_tickers)})...")
            prog.empty()
            st.session_state["pred_results"] = results
            st.session_state["pred_time"]    = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        else:
            results = st.session_state["pred_results"]

        pred_time = st.session_state.get("pred_time", "—")
        st.markdown(
            f"<p style='color:#555;font-size:0.78rem'>Analysis run at: {pred_time} — "
            f"{len(results)} stocks scored · cache valid 30 min</p>",
            unsafe_allow_html=True
        )

        # Filter and rank
        scored = [r for r in results if r["article_count"] > 0]
        scored.sort(key=lambda x: x["net_score"], reverse=True)

        top_up   = [r for r in scored if r["net_score"] > 0][:5]
        top_down = [r for r in scored if r["net_score"] < 0]
        top_down.sort(key=lambda x: x["net_score"])
        top_down = top_down[:5]
        no_signal= [r for r in results if r["article_count"] == 0]

        # Summary bar
        s1, s2, s3, s4 = st.columns(4)
        for col, lbl, val, clr in [
            (s1, "Stocks Analyzed",   str(len(results)),    "#cdd2ee"),
            (s2, "Bullish Signals",   str(len(top_up)),     "#4caf82"),
            (s3, "Bearish Signals",   str(len(top_down)),   "#e05c5c"),
            (s4, "No Signal",         str(len(no_signal)),  "#6a7490"),
        ]:
            col.markdown(
                f"<div class='metric-card'>"
                f"<div class='metric-label'>{lbl}</div>"
                f"<div class='metric-value' style='color:{clr}'>{val}</div>"
                f"</div>",
                unsafe_allow_html=True
            )

        st.markdown("<br>", unsafe_allow_html=True)

        def render_prediction_cards(stock_results: list, direction: str):
            for res in stock_results:
                ticker      = res["ticker"]
                net         = res["net_score"]
                bull        = res["bull_score"]
                bear        = res["bear_score"]
                art_count   = res["article_count"]
                matched     = res["matched"]
                conf_lbl, conf_color = confidence_info(art_count, net)
                card_cls    = "pred-card-up" if direction == "UP" else "pred-card-down"
                score_color = "#4caf82" if direction == "UP" else "#e05c5c"
                arrow       = "▲" if direction == "UP" else "▼"
                pct_fill    = min(abs(net) / 20 * 100, 100)

                price_str = ""
                if not df.empty and ticker in df["Ticker"].values:
                    row = df[df["Ticker"] == ticker].iloc[0]
                    chg_color = "#4caf82" if row["Change %"] >= 0 else "#e05c5c"
                    price_str = (f"<span class='pred-price'>${row['Price']:.2f} "
                                 f"<span style='color:{chg_color}'>{row['Change %']:+.2f}%</span></span>")

                html(f"""
<div class="pred-card {card_cls}">
<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:6px'>
<div>
<span class='pred-ticker'>{ticker}</span>
<span class='badge' style='background:{score_color}22;color:{score_color};border:1px solid {score_color}55'>{arrow} Predicted {direction}</span>
</div>
<div style='text-align:right'>
{price_str}
<div style='font-size:0.75rem;margin-top:2px'>
<span style='color:{conf_color};font-weight:700'>{conf_lbl} CONFIDENCE</span>
&nbsp;·&nbsp;
<span style='color:#6e7aaa'>{art_count} articles</span>
</div>
</div>
</div>
<div style='display:flex;gap:16px;font-size:0.78rem;margin-bottom:6px'>
<span class='signal-bull'>▲ Bullish score: {bull}</span>
<span class='signal-bear'>▼ Bearish score: {bear}</span>
<span style='color:#9fa8da'>Net: {net:+d}</span>
</div>
<div class='score-bar-wrap'>
<div class='score-bar-fill' style='width:{pct_fill}%;background:{score_color};'></div>
</div>
</div>""")

                if matched:
                    for art in matched:
                        title     = art.get("title", "No title")
                        link      = art.get("link", "")
                        publisher = art.get("publisher", "")
                        b_sigs    = art.get("bull_signals", [])
                        r_sigs    = art.get("bear_signals", [])
                        link_html = (f'<a href="{link}" target="_blank" style="color:#7986cb;font-size:0.78rem">🔗 Read Article</a>'
                                     if link else "")
                        bull_tags = " ".join([f'<span class="signal-bull">↑ {s}</span>' for s in b_sigs[:3]])
                        bear_tags = " ".join([f'<span class="signal-bear">↓ {s}</span>' for s in r_sigs[:3]])
                        html(f"""
<div class="news-item">
<div class="news-title">📰 {title}</div>
<div class="news-meta">{publisher}&nbsp;&nbsp;{bull_tags} {bear_tags}&nbsp;&nbsp;{link_html}</div>
</div>""")
                elif res.get("articles"):
                    for art in res["articles"][:2]:
                        title     = art.get("title", "")
                        link      = art.get("link", "")
                        publisher = art.get("publisher", "")
                        link_html = (f'<a href="{link}" target="_blank" style="color:#7986cb;font-size:0.78rem">🔗 Read</a>'
                                     if link else "")
                        html(f"""
<div class="news-item">
<div class="news-title">📰 {title}</div>
<div class="news-meta">{publisher}&nbsp;{link_html}</div>
</div>""")

                st.markdown("<br>", unsafe_allow_html=True)

        # Two-column layout
        col_up, col_dn = st.columns(2)

        with col_up:
            st.markdown(
                "<div class='section-header' style='border-color:#00e676;color:#00e676'>"
                "🟢 Predicted TOP GAINERS</div>",
                unsafe_allow_html=True
            )
            if top_up:
                render_prediction_cards(top_up, "UP")
            else:
                st.info("No strong bullish signals found in current watchlist.")

        with col_dn:
            st.markdown(
                "<div class='section-header' style='border-color:#ff5252;color:#ff5252'>"
                "🔴 Predicted TOP LOSERS</div>",
                unsafe_allow_html=True
            )
            if top_down:
                render_prediction_cards(top_down, "DOWN")
            else:
                st.info("No strong bearish signals found in current watchlist.")

        # Full ranked table
        if scored:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="section-header">Full Sentiment Ranking</div>',
                        unsafe_allow_html=True)
            rank_rows = []
            for r in scored:
                conf, _ = confidence_info(r["article_count"], r["net_score"])
                direction = "▲ UP" if r["net_score"] > 0 else ("▼ DOWN" if r["net_score"] < 0 else "— Neutral")
                rank_rows.append({
                    "Ticker":      r["ticker"],
                    "Net Score":   r["net_score"],
                    "Bullish":     r["bull_score"],
                    "Bearish":     r["bear_score"],
                    "Articles":    r["article_count"],
                    "Confidence":  conf,
                    "Prediction":  direction,
                })
            rank_df = pd.DataFrame(rank_rows).sort_values("Net Score", ascending=False).reset_index(drop=True)

            def _style_prediction(v):
                if "UP"   in str(v): return "color:#00e676;font-weight:700"
                if "DOWN" in str(v): return "color:#ff5252;font-weight:700"
                return "color:#aaaaaa"

            def _style_net(v):
                if isinstance(v, (int, float)):
                    return "color:#00e676;font-weight:600" if v > 0 else ("color:#ff5252;font-weight:600" if v < 0 else "")
                return ""

            styled_rank = (
                rank_df.style
                .map(_style_prediction, subset=["Prediction"])
                .map(_style_net, subset=["Net Score"])
                .set_properties(**{"background-color": "#1e2235", "color": "#cdd2ee",
                                   "border": "1px solid #2d3154"})
                .set_table_styles([
                    {"selector": "th", "props": [
                        ("background-color", "#1e2235"), ("color", "#8892c8"),
                        ("font-size", "0.78rem"), ("text-transform", "uppercase"),
                    ]},
                ])
            )
            sel_rank = st.dataframe(
                styled_rank, use_container_width=True, height=420,
                on_select="rerun", selection_mode="single-row", key="sel_rank"
            )
            sel_rows_rk = sel_rank.selection.get("rows", []) if sel_rank else []
            if sel_rows_rk:
                sel_ticker_rk = rank_df["Ticker"].iloc[sel_rows_rk[0]]
                with st.expander(f"📊 {sel_ticker_rk} — Quick Detail", expanded=True):
                    render_stock_detail_panel(sel_ticker_rk)

    else:
        st.markdown("""
        <div style='text-align:center;padding:60px 20px;color:#6e7aaa'>
            <div style='font-size:3rem'>🔮</div>
            <div style='font-size:1.1rem;margin-top:12px'>Click <b>Run Prediction Analysis</b> to fetch
            live news and score each stock for today's likely movers.</div>
            <div style='font-size:0.82rem;margin-top:8px;color:#555'>
                Analysis fetches up to 10 recent news articles per stock and scores
                bullish/bearish signals. Results cached for 30 minutes.
            </div>
        </div>
        """, unsafe_allow_html=True)

    rp1, rp2, rp3 = st.columns([1, 1, 4])
    with rp1:
        if st.button("🔄 Refresh", key="refresh_predictions"):
            st.cache_data.clear(); st.rerun()
    st.markdown("""
<hr style='border-color:#2d3154;margin-top:30px'>
<div style='text-align:center;color:#555;font-size:0.75rem'>
News sourced from Yahoo Finance · Sentiment scoring is algorithmic, not human analysis · Not financial advice
</div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — DAY TRADE PICKS
# ═══════════════════════════════════════════════════════════════════════════════
with tab_daytrade:

    # ── Pre-Market Intelligence (auto-refresh, shows before & at open) ────────
    render_premarket_intelligence()

    html("""
<h2 style='color:#c5cae9;font-size:1.4rem;margin-bottom:4px'>⚡ Day Trade Picks — Opening Bell Scanner</h2>
<p style='color:#6e7aaa;font-size:0.85rem'>
Scans <b>high-beta large caps + penny stocks</b> for pre-market gap, volume spikes,
momentum, and news catalysts. Gives entry / target / stop levels for each pick.
</p>
<div style='background:#1f1200;border:1px solid #ff6d00;border-radius:8px;padding:10px 16px;margin-bottom:16px;font-size:0.8rem;color:#ff9800'>
⚠️ <b>Risk Warning:</b> Day trading is high risk. Penny stocks can move 50–200% in minutes —
both ways. Never risk more than 1–2% of your account on a single trade. This is <b>not</b> financial advice.
</div>""")

    # ── Filter Panel ──────────────────────────────────────────────────────────
    html("""
<div style='background:#1e2235;border:1px solid #2a2f4a;border-radius:12px;padding:16px 18px;margin-bottom:14px'>
<div style='font-size:0.72rem;color:#5a6080;text-transform:uppercase;letter-spacing:1px;margin-bottom:12px'>🎛️ Filter & Scan Settings</div>""")

    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        st.markdown("<div style='font-size:0.78rem;color:#8892c8;font-weight:600;margin-bottom:6px'>Stock Category</div>", unsafe_allow_html=True)
        cat_penny  = st.checkbox("🪙 Penny  (< $5)",       value=True, key="cat_penny")
        cat_small  = st.checkbox("📦 Small  ($5 – $50)",   value=True, key="cat_small")
        cat_mid    = st.checkbox("📈 Medium ($50 – $200)", value=True, key="cat_mid")
        cat_large  = st.checkbox("🏦 Large  (> $200)",     value=True, key="cat_large")
    with fc2:
        st.markdown("<div style='font-size:0.78rem;color:#8892c8;font-weight:600;margin-bottom:6px'>Direction</div>", unsafe_allow_html=True)
        dir_long   = st.checkbox("▲ LONG setups",  value=True,  key="dir_long")
        dir_short  = st.checkbox("▼ SHORT setups (needs margin account)", value=False, key="dir_short")
        st.caption("💡 No margin account? Keep SHORT unchecked.")
        st.markdown("<div style='font-size:0.78rem;color:#8892c8;font-weight:600;margin-top:8px;margin-bottom:6px'>Min Strength</div>", unsafe_allow_html=True)
        min_strength = st.selectbox("", ["Any","LOW+","MODERATE+","HIGH+","VERY HIGH only"],
                                    key="dt_min_str", label_visibility="collapsed")
    with fc3:
        st.markdown("<div style='font-size:0.78rem;color:#8892c8;font-weight:600;margin-bottom:6px'>Volume & Count</div>", unsafe_allow_html=True)
        dt_min_vol_ratio = st.slider("Min Volume Spike", 0.3, 8.0, 0.5, 0.1, key="dt_vol",
                                     format="%.1fx")
        top_picks = st.slider("Show top N picks", 5, 30, 15, key="dt_n")

    html("</div>")

    st.caption("💡 **Penny** = high risk / high reward. **Small** = sweet spot for day trading. "
               "**Medium/Large** = more stable, smaller % moves. "
               "During market hours set Vol Spike to 1.5x+.")

    dt_run = st.button("⚡ Scan for Day Trade Picks", key="dt_run")

    if dt_run or "dt_results" in st.session_state:

        if dt_run:
            # Clear previous
            for k in ["dt_results", "dt_news"]:
                st.session_state.pop(k, None)

            # ── Fully dynamic universe — no static lists ──────────────────────
            prog2 = st.progress(0, text="Building dynamic universe from live sources…")
            universe = fetch_dynamic_universe()
            prog2.progress(0.15, text=f"Found {len(universe)} live candidates — scanning…")

            if not universe:
                st.error("Could not fetch live universe. Check your connection and try again.")
                st.stop()

            st.info(f"🔍 Scanning **{len(universe)} stocks** sourced live from Yahoo Screener, "
                    f"NASDAQ, Finviz & day-gainers. No static list used.")

            prog2 = st.progress(0, text=f"Scanning {len(universe)} stocks...")
            candidates = fetch_daytrade_candidates(universe)
            prog2.progress(0.4, text="Fetching news catalysts...")

            if candidates.empty:
                st.error("Could not fetch market data. Try again.")
                st.session_state.pop("dt_results", None)
                st.stop()

            # Filter by volume ratio
            candidates = candidates[candidates["Vol Ratio"] >= dt_min_vol_ratio]

            if candidates.empty:
                st.warning(f"No stocks had a volume spike ≥ {dt_min_vol_ratio}x. Try lowering the slider.")
                st.session_state.pop("dt_results", None)
                st.stop()

            # Load history lessons to penalise repeat failures
            lessons = load_history_lessons()

            # Score every candidate
            news_cache  = {}
            scored_rows = []
            for i, (_, row) in enumerate(candidates.iterrows()):
                prog2.progress(0.4 + 0.55 * (i / max(len(candidates), 1)),
                               text=f"Analyzing {row['Ticker']}...")
                news = fetch_daytrade_news(row["Ticker"])
                news_cache[row["Ticker"]] = news
                score, direction, tags = score_daytrade(row.to_dict(), news)
                # Apply history penalty
                adj_score, hist_warn = apply_history_penalty(score, row["Ticker"], direction, lessons)
                s_label, s_color, s_stars = strength_label(adj_score)
                scored_rows.append({**row.to_dict(),
                                     "Score":      adj_score,
                                     "Raw Score":  score,
                                     "Direction":  direction,
                                     "Tags":       tags,
                                     "Strength":   s_label,
                                     "StrColor":   s_color,
                                     "Stars":      s_stars,
                                     "HistWarn":   hist_warn or ""})

            prog2.progress(1.0, text="Done!")
            prog2.empty()

            if not scored_rows:
                st.warning("No candidates found after volume filter. Try lowering the **Min Volume Spike** slider.")
                st.session_state.pop("dt_results", None)
                st.stop()

            scored_df = (pd.DataFrame(scored_rows)
                         .sort_values("Score", ascending=False)
                         .reset_index(drop=True))

            st.session_state["dt_results"]    = scored_df
            st.session_state["dt_news_cache"] = news_cache
            st.session_state["dt_time"]       = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            # ── Trigger AI confidence scoring in background ───────────────────
            _agent_on = st.session_state.get("agent_enabled", True)
            if AGENT_AVAILABLE and _agent_on:
                _dt_tickers = scored_df["Ticker"].tolist()
                _existing   = load_confidence_scores()
                _need_score = [t for t in _dt_tickers
                               if t not in _existing
                               or _existing[t].get("score") is None
                               or str(_existing[t].get("reason","")).startswith("error:")]
                score_tickers_background(_dt_tickers)   # worker skips fresh scores
                if _need_score:
                    st.info(f"🤖 AI scoring {len(_need_score)} stocks in background. "
                            f"Scores appear on cards in ~15s — hit **🔄 Refresh** to update.")
                else:
                    st.success(f"🤖 All {len(_dt_tickers)} stocks already have AI scores.")
            elif not _agent_on:
                st.caption("🤖 AI Agent is OFF — enable it in the sidebar for confidence scores.")
        else:
            scored_df  = st.session_state["dt_results"]
            news_cache = st.session_state.get("dt_news_cache", {})

            # ── Re-score missing tickers on every page load ───────────────────
            _agent_on = st.session_state.get("agent_enabled", True)
            if AGENT_AVAILABLE and _agent_on:
                _existing   = load_confidence_scores()
                _all_tickers = scored_df["Ticker"].tolist()
                _missing = [t for t in _all_tickers
                            if t not in _existing
                            or _existing[t].get("score") is None
                            or str(_existing[t].get("reason","")).startswith("error:")]
                if _missing:
                    _rs_col1, _rs_col2 = st.columns([3, 1])
                    with _rs_col1:
                        st.warning(f"🤖 AI score missing for: **{', '.join(_missing)}**")
                    with _rs_col2:
                        if st.button("🔄 Score Now", key="dt_rescore"):
                            score_tickers_background(_missing)
                            st.info(f"Scoring {len(_missing)} tickers in background — refresh in ~15s")

        dt_time = st.session_state.get("dt_time", "—")

        # ── Trading Time Quality Banner ────────────────────────────────────────
        try:
            import zoneinfo
            _et = zoneinfo.ZoneInfo("America/New_York")
        except Exception:
            from datetime import timezone, timedelta
            _et = timezone(timedelta(hours=-4))

        _now_et  = datetime.now(_et)
        _h, _m   = _now_et.hour, _now_et.minute
        _tot_min = _h * 60 + _m
        _dow     = _now_et.strftime("%A")
        _is_wknd = _dow in ("Saturday", "Sunday")

        # Historical hit rate by time window (learned from today's analysis)
        if _is_wknd:
            _tbg  = "#1a1d30"; _tbdr = "#2a2f4a"; _tclr = "#5a6080"
            _tico = "📵"; _tgrade = "MARKET CLOSED"
            _tmsg = "Markets are closed on weekends. Picks shown are for preparation only — entries not available."
            _tqlt = 0
        elif _tot_min < 9*60+30:
            _tbg  = "#1a1d30"; _tbdr = "#3a4270"; _tclr = "#6272a4"
            _tico = "🌅"; _tgrade = "PRE-MARKET"
            _tmsg = "Market not yet open. Use this time to study picks, draw levels on TradingView, and prepare your plan."
            _tqlt = 30
        elif _tot_min <= 9*60+45:
            _tbg  = "#1f1200"; _tbdr = "#ff6d00"; _tclr = "#ff9800"
            _tico = "🔥"; _tgrade = "OPENING BELL — HIGH RISK"
            _tmsg = ("First 15 min (9:30–9:45) = maximum volatility and fakeouts. "
                     "Wait for the opening candle to settle. Do NOT enter in the first 5 minutes.")
            _tqlt = 35
        elif _tot_min <= 10*60+30:
            _tbg  = "#0a2010"; _tbdr = "#4caf82"; _tclr = "#4caf82"
            _tico = "🟢"; _tgrade = "PRIME TIME — BEST WINDOW"
            _tmsg = ("9:45–10:30 is historically the best entry window. "
                     "Gaps confirm, volume is real, momentum is fresh. "
                     "Today's learning: T1 was hit in this window for GPUS, HUBC, BTQ, WLDS.")
            _tqlt = 90
        elif _tot_min <= 11*60+30:
            _tbg  = "#0a2010"; _tbdr = "#69f0ae"; _tclr = "#69f0ae"
            _tico = "🟢"; _tgrade = "GOOD WINDOW"
            _tmsg = ("10:30–11:30 is still a solid entry window. "
                     "Momentum stocks from the open continue to move. "
                     "Check volume is still above 3x before entering.")
            _tqlt = 75
        elif _tot_min <= 13*60:
            _tbg  = "#1a1400"; _tbdr = "#c9924a"; _tclr = "#c9924a"
            _tico = "🟡"; _tgrade = "CAUTION — LUNCH HOUR"
            _tmsg = ("11:30–1:00 PM is the lunch lull. Volume drops, spreads widen, moves often reverse. "
                     "Today's learning: Stocks entered after 11:30 did not reach T1. "
                     "Reduce position size by 50% or skip.")
            _tqlt = 40
        elif _tot_min <= 14*60:
            _tbg  = "#1a1400"; _tbdr = "#c9924a"; _tclr = "#c9924a"
            _tico = "🟡"; _tgrade = "MODERATE — POST-LUNCH"
            _tmsg = ("1:00–2:00 PM can see a second wave on strong movers. "
                     "Only enter if volume is still 5x+ and price held above morning support. "
                     "Set tighter stops — less time to recover.")
            _tqlt = 50
        elif _tot_min <= 15*60:
            _tbg  = "#241818"; _tbdr = "#e05c5c"; _tclr = "#e05c5c"
            _tico = "🔴"; _tgrade = "RISKY — AFTERNOON FADE"
            _tmsg = ("2:00–3:00 PM: Today's learning — RGNT was entered at 3:05 PM and lost money. "
                     "Intraday momentum stocks rarely reach T1 with less than 2 hours left. "
                     "Avoid new entries unless stock is fresh catalyst with huge volume.")
            _tqlt = 20
        elif _tot_min <= 15*60+30:
            _tbg  = "#2a0a0a"; _tbdr = "#ff5252"; _tclr = "#ff5252"
            _tico = "🚨"; _tgrade = "DANGER — POWER HOUR ONLY"
            _tmsg = ("3:00–3:30 PM: Only trade stocks in strong uptrend with heavy volume. "
                     "T1 targets must be within 5% of current price — anything further is unreachable. "
                     "Today's lesson: do not enter penny stocks this late.")
            _tqlt = 15
        else:
            _tbg  = "#2a0a0a"; _tbdr = "#ff5252"; _tclr = "#ff5252"
            _tico = "🚨"; _tgrade = "DO NOT ENTER — MARKET CLOSING"
            _tmsg = ("Last 30 min before close (3:30–4:00 PM): "
                     "No new entries. If holding, decide now whether to exit or hold overnight. "
                     "Penny stocks held overnight often gap down significantly.")
            _tqlt = 5

        # Quality bar fill
        _bar_clr = "#4caf82" if _tqlt >= 70 else ("#c9924a" if _tqlt >= 40 else "#e05c5c")
        _scan_time_str = _now_et.strftime("%I:%M %p ET")

        html(f"""
<div style='background:{_tbg};border:2px solid {_tbdr};border-radius:12px;
            padding:16px 20px;margin-bottom:16px'>
  <div style='display:flex;justify-content:space-between;align-items:flex-start;
              flex-wrap:wrap;gap:10px;margin-bottom:10px'>
    <div>
      <div style='font-size:1rem;font-weight:800;color:{_tclr}'>
        {_tico} {_tgrade}</div>
      <div style='font-size:0.78rem;color:#a8aece;margin-top:4px;max-width:600px'>
        {_tmsg}</div>
    </div>
    <div style='text-align:center;background:#16192a;border-radius:10px;
                padding:8px 16px;min-width:110px'>
      <div style='font-size:0.65rem;color:#5a6080;text-transform:uppercase;
                  letter-spacing:1px'>Trade Quality</div>
      <div style='font-size:1.8rem;font-weight:900;color:{_bar_clr}'>{_tqlt}%</div>
      <div style='font-size:0.68rem;color:#5a6080'>{_scan_time_str}</div>
    </div>
  </div>
  <div style='background:#16192a;border-radius:6px;height:10px;overflow:hidden'>
    <div style='height:100%;width:{_tqlt}%;border-radius:6px;
      background:linear-gradient(90deg,#e05c5c 0%,#c9924a 40%,#4caf82 70%,#69f0ae 100%);
      transition:width 0.5s'></div>
  </div>
  <div style='display:flex;justify-content:space-between;font-size:0.65rem;
              color:#3a3f5a;margin-top:3px'>
    <span>Avoid</span><span>Caution</span><span>Good</span><span>Prime</span>
  </div>
</div>""")

        # ── Apply user filters ─────────────────────────────────────────────────
        filt = scored_df.copy()

        # Price category filter
        price_masks = []
        if cat_penny: price_masks.append(filt["Price"] < 5)
        if cat_small: price_masks.append((filt["Price"] >= 5)   & (filt["Price"] < 50))
        if cat_mid:   price_masks.append((filt["Price"] >= 50)  & (filt["Price"] < 200))
        if cat_large: price_masks.append(filt["Price"] >= 200)
        if price_masks:
            combined = price_masks[0]
            for m in price_masks[1:]: combined = combined | m
            filt = filt[combined]

        # Direction filter
        dir_allowed = []
        if dir_long:  dir_allowed.append("LONG")
        if dir_short: dir_allowed.append("SHORT")
        if dir_allowed:
            filt = filt[filt["Direction"].isin(dir_allowed)]

        # Strength filter
        strength_order = {"SPECULATIVE": 0, "LOW": 1, "MODERATE": 2, "HIGH": 3, "VERY HIGH": 4}
        if min_strength == "LOW+":
            filt = filt[filt["Strength"].map(lambda s: strength_order.get(s,0) >= 1)]
        elif min_strength == "MODERATE+":
            filt = filt[filt["Strength"].map(lambda s: strength_order.get(s,0) >= 2)]
        elif min_strength == "HIGH+":
            filt = filt[filt["Strength"].map(lambda s: strength_order.get(s,0) >= 3)]
        elif min_strength == "VERY HIGH only":
            filt = filt[filt["Strength"] == "VERY HIGH"]

        if filt.empty:
            st.warning("No stocks match your current filters. Try widening the category or strength selection.")
            st.stop()

        # Category labels for display
        cat_labels = []
        if cat_penny: cat_labels.append("🪙 Penny")
        if cat_small: cat_labels.append("📦 Small")
        if cat_mid:   cat_labels.append("📈 Medium")
        if cat_large: cat_labels.append("🏦 Large")

        st.markdown(
            f"<p style='color:#5a6080;font-size:0.78rem'>Scan: {dt_time} · "
            f"<b style='color:#a8aece'>{len(filt)}</b> stocks after filters "
            f"({' · '.join(cat_labels)}) · showing top {top_picks}</p>",
            unsafe_allow_html=True
        )

        top_df = filt.head(top_picks)

        # ── Auto-save predictions ──────────────────────────────────────────────
        picks_to_save = []
        for _, r in top_df.iterrows():
            lvl = calc_trade_levels(r.to_dict(), r["Direction"])
            picks_to_save.append({
                "ticker":    r["Ticker"],
                "direction": r["Direction"],
                "price":     r["Price"],
                "entry":     lvl["entry"],
                "t1":        lvl["t1"],
                "t2":        lvl["t2"],
                "t3":        lvl["t3"],
                "stop":      lvl["stop"],
                "score":     int(r["Score"]),
                "strength":  r.get("Strength",""),
                "stars":     r.get("Stars",""),
                "gap_pct":   r["Gap %"],
                "vol_ratio": r["Vol Ratio"],
                "tags":      [t[0] for t in r.get("Tags",[])],
                "hist_warn": r.get("HistWarn",""),
                "eod_result":   None,
                "eod_price":    None,
                "miss_reason":  None,
            })
        saved_path = save_predictions(picks_to_save)
        st.success(f"✅ {len(picks_to_save)} picks saved → `{os.path.basename(saved_path)}`  ·  Run **EOD Review** at market close to score them.")

        # ── Launch confidence agent in background ──────────────────────────────
        _agent_on = st.session_state.get("agent_enabled", True)
        if AGENT_AVAILABLE and _agent_on:
            _tickers_to_score = [p["ticker"] for p in picks_to_save]
            # Always rescore tickers not yet in today's file OR with error/null scores
            _existing_scores  = load_confidence_scores()
            _need_score = [t for t in _tickers_to_score
                           if t not in _existing_scores
                           or _existing_scores[t].get("score") is None
                           or str(_existing_scores[t].get("reason","")).startswith("error:")]
            _already_scored = len(_tickers_to_score) - len(_need_score)
            score_tickers_background(_tickers_to_score)   # worker skips fresh scores itself
            if _need_score:
                st.info(f"🤖 AI scoring {len(_need_score)} stocks in background "
                        f"({_already_scored} already scored). "
                        f"Hit **🔄 Refresh** in ~15s to see scores on cards.")
            else:
                st.success(f"🤖 All {len(_tickers_to_score)} stocks already have AI scores — "
                           f"showing on cards now.")
        elif not _agent_on:
            st.caption("🤖 AI Agent is OFF — toggle it on in the sidebar to get confidence scores.")
        else:
            st.caption("ℹ️ Set ANTHROPIC_API_KEY to enable AI confidence scores.")

        # History lesson banner
        lessons = load_history_lessons()
        if lessons:
            recent = lessons[-3:]
            warn_html = " &nbsp;|&nbsp; ".join(
                [f"<b>{l['ticker']}</b> {l['direction']} failed {l['date']}: {l['reason'] or 'no detail'}"
                 for l in recent])
            st.markdown(
                f"<div style='background:#1f1200;border:1px solid #c9924a;border-radius:8px;"
                f"padding:9px 14px;font-size:0.78rem;color:#c9924a;margin-bottom:10px'>"
                f"📚 <b>Learning from history:</b> &nbsp;{warn_html}</div>",
                unsafe_allow_html=True)

        # ── Summary KPIs ──────────────────────────────────────────────────────
        longs  = (top_df["Direction"] == "LONG").sum()
        shorts = (top_df["Direction"] == "SHORT").sum()
        n_penny = int((top_df["Price"] < 5).sum())
        n_small = int(((top_df["Price"] >= 5) & (top_df["Price"] < 50)).sum())
        n_mid   = int(((top_df["Price"] >= 50) & (top_df["Price"] < 200)).sum())
        n_large = int((top_df["Price"] >= 200).sum())
        avg_vr  = top_df["Vol Ratio"].mean()

        for col, lbl, val, clr in zip(
            st.columns(6),
            ["Total Picks", "▲ Long", "▼ Short", "🪙 Penny", "📦 Small", "📈 Med/Large"],
            [str(len(top_df)), str(longs), str(shorts),
             str(n_penny), str(n_small), str(n_mid + n_large)],
            ["#cdd2ee","#4caf82","#e05c5c","#c9924a","#6abf99","#8892c8"]
        ):
            col.markdown(
                f"<div class='metric-card'>"
                f"<div class='metric-label'>{lbl}</div>"
                f"<div class='metric-value' style='color:{clr}'>{val}</div>"
                f"</div>",
                unsafe_allow_html=True
            )

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Gap Chart ─────────────────────────────────────────────────────────
        st.markdown('<div class="section-header">Pre-Market Gap vs Volume Spike</div>',
                    unsafe_allow_html=True)

        fig_scatter = go.Figure()
        for _, r in top_df.iterrows():
            clr = "#4caf82" if r["Direction"] == "LONG" else "#e05c5c"
            sz  = min(max(r["Score"] * 6, 10), 55)
            fig_scatter.add_trace(go.Scatter(
                x=[r["Vol Ratio"]], y=[r["Gap %"]],
                mode="markers+text",
                marker=dict(size=sz, color=clr, opacity=0.8,
                            line=dict(color="#fff", width=1)),
                text=[r["Ticker"]],
                textposition="top center",
                textfont=dict(color="#cdd2ee", size=11),
                hovertemplate=(
                    f"<b>{r['Ticker']}</b><br>"
                    f"Gap: {r['Gap %']:+.2f}%<br>"
                    f"Vol Spike: {r['Vol Ratio']:.1f}x<br>"
                    f"Score: {r['Score']}<br>"
                    f"Direction: {r['Direction']}<extra></extra>"
                ),
                showlegend=False,
            ))
        fig_scatter.add_hline(y=0, line_color="#3a3f5a", line_dash="dash")
        fig_scatter.update_layout(
            paper_bgcolor="#16192a", plot_bgcolor="#1e2235",
            font=dict(color="#cdd2ee"),
            xaxis=dict(title="Volume Spike (x avg)", gridcolor="#2a2f4a",
                       tickfont=dict(color="#8892c8")),
            yaxis=dict(title="Gap %", gridcolor="#2a2f4a",
                       tickfont=dict(color="#8892c8"), zeroline=False),
            margin=dict(t=20, l=20, r=20, b=40), height=340,
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

        # ── Dynamic Live Picks (auto-refreshes every 60s) ─────────────────────
        st.markdown('<div class="section-header">Live Day Trade Setups</div>',
                    unsafe_allow_html=True)
        render_dynamic_picks()



        # ── Full Ranked Table ─────────────────────────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-header">Full Ranked Scan Results</div>',
                    unsafe_allow_html=True)

        # Pre-compute move columns from scored_df (which still has High/Low/Price)
        exp_move  = scored_df.apply(lambda r: round((r["High"]-r["Low"])/r["Price"]*100, 2)  if r["Price"] else 0, axis=1)
        bull_case = scored_df.apply(lambda r: round((r["High"]-r["Low"])*1.6/r["Price"]*100, 2) if r["Price"] else 0, axis=1)

        tbl = scored_df[["Ticker","Price","Gap %","Change %","Vol Ratio",
                          "Day Range %","Momentum 3D","Score","Direction","Is Penny"]].copy()
        tbl.insert(2, "Exp Move %",  exp_move.values)
        tbl.insert(3, "Bull Case %", bull_case.values)
        tbl["Is Penny"] = tbl["Is Penny"].map({True: "✓", False: ""})

        def _style_dir(v):
            if "LONG"  in str(v): return "color:#00e676;font-weight:700"
            if "SHORT" in str(v): return "color:#ff5252;font-weight:700"
            return ""
        def _style_gap(v):
            if isinstance(v, float): return "color:#00e676" if v > 0 else ("color:#ff5252" if v < 0 else "")
            return ""

        tbl_styled = (
            tbl.style
            .map(_style_dir,  subset=["Direction"])
            .map(_style_gap,  subset=["Gap %", "Change %", "Momentum 3D"])
            .set_properties(**{"background-color":"#1e2235","color":"#cdd2ee","border":"1px solid #2d3154"})
            .set_table_styles([{"selector":"th","props":[
                ("background-color","#1e2235"),("color","#8892c8"),
                ("font-size","0.78rem"),("text-transform","uppercase")
            ]}])
        )
        sel_tbl = st.dataframe(
            tbl_styled, use_container_width=True, height=400,
            on_select="rerun", selection_mode="single-row", key="sel_dt_tbl"
        )
        sel_rows_dt = sel_tbl.selection.get("rows", []) if sel_tbl else []
        if sel_rows_dt:
            sel_ticker_dt = tbl["Ticker"].iloc[sel_rows_dt[0]]
            with st.expander(f"📊 {sel_ticker_dt} — Quick Detail", expanded=True):
                render_stock_detail_panel(sel_ticker_dt)

    else:
        html("""
<div style='text-align:center;padding:60px 20px;color:#6e7aaa'>
<div style='font-size:3rem'>⚡</div>
<div style='font-size:1.1rem;margin-top:12px'>Click <b>Scan for Day Trade Picks</b> to find today's best setups.</div>
<div style='font-size:0.82rem;margin-top:8px;color:#555'>
Scans large-cap movers + penny stocks for gap, volume spike, momentum, and news catalysts.
Generates entry / target / stop levels for each pick.
</div>
</div>""")

    rd1, rd2, rd3 = st.columns([1, 1, 4])
    with rd1:
        if st.button("🔄 Refresh", key="refresh_daytrade"):
            st.cache_data.clear(); st.rerun()
    html("""
<hr style='border-color:#2d3154;margin-top:30px'>
<div style='text-align:center;color:#555;font-size:0.75rem'>
Entry/target/stop levels are algorithmic estimates based on ATR — always confirm with your own analysis.
Day trading involves substantial risk of loss. Not financial advice.
</div>""")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — STOCK ANALYZER
# ═══════════════════════════════════════════════════════════════════════════════
with tab_analyzer:

    render_ntcl_watch()

    html("""
<h2 style='color:#c5cae9;font-size:1.4rem;margin-bottom:4px'>🔬 Stock Deep Analyzer</h2>
<p style='color:#6e7aaa;font-size:0.85rem'>
Enter any US stock ticker to get a full short-term (technical) and long-term (fundamental) outlook,
price targets, analyst consensus, and key reasons for the view.
</p>""")

    az_col1, az_col2 = st.columns([2, 1])
    with az_col1:
        az_ticker = st.text_input("Enter Stock Ticker", placeholder="e.g. AAPL, NVDA, TSLA, BNGO",
                                  key="az_ticker").upper().strip()
    with az_col2:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        az_run = st.button("🔬 Analyze Stock", key="az_run")

    if az_run and az_ticker:
        st.session_state.pop("az_result", None)

    if (az_run and az_ticker) or ("az_result" in st.session_state and
                                   st.session_state.get("az_ticker_last") == az_ticker):
        if "az_result" not in st.session_state or st.session_state.get("az_ticker_last") != az_ticker:
            with st.spinner(f"Fetching full data for {az_ticker}..."):
                res = fetch_full_analysis(az_ticker)
            st.session_state["az_result"]      = res
            st.session_state["az_ticker_last"] = az_ticker
        else:
            res = st.session_state["az_result"]

        if res.get("error"):
            st.error(f"Could not analyze **{az_ticker}**: {res['error']}")
        else:
            cp  = res["curr_price"]
            dp  = 4 if cp < 5 else 2

            # ── Company header
            mkt = _fmt_large(res["mkt_cap"])
            html(f"""
<div style='margin-bottom:16px'>
<div style='font-size:1.6rem;font-weight:800;color:#e8eaf6'>{res['name']}
<span style='font-size:1rem;color:#6e7aaa;font-weight:400'> ({az_ticker})</span></div>
<div style='font-size:0.82rem;color:#7986cb;margin-top:2px'>
{res['sector']} · {res['industry']} · Market Cap: {mkt}
</div>
</div>""")

            # ── Price snapshot row
            hi_pct_color = "#e05c5c" if res["pct_from_hi"] < -20 else "#c9924a"
            lo_pct_color = "#4caf82"
            for col, lbl, val, clr in zip(
                st.columns(6),
                ["Current Price","52W High","52W Low","From High","From Low","Beta"],
                [f"${cp:.{dp}f}", f"${res['hi52']:.{dp}f}", f"${res['lo52']:.{dp}f}",
                 f"{res['pct_from_hi']:+.1f}%", f"{res['pct_from_lo']:+.1f}%",
                 f"{res['beta']:.2f}" if res['beta'] else "N/A"],
                ["#cdd2ee","#cdd2ee","#cdd2ee", hi_pct_color, lo_pct_color,
                 "#c9924a" if res['beta'] and res['beta']>1.5 else "#8892c8"]
            ):
                col.markdown(
                    f"<div class='metric-card'>"
                    f"<div class='metric-label'>{lbl}</div>"
                    f"<div class='metric-value' style='color:{clr}'>{val}</div>"
                    f"</div>", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # ── Performance timeline
            st.markdown('<div class="section-header">Performance Timeline</div>', unsafe_allow_html=True)
            perf_items = [
                ("1 Week",  res["perf_1w"]),
                ("1 Month", res["perf_1m"]),
                ("3 Month", res["perf_3m"]),
                ("1 Year",  res["perf_1y"]),
                ("5 Year",  res["perf_5y"]),
            ]
            max_abs_perf = max((abs(v) for _, v in perf_items if v is not None), default=1)
            p_cols = st.columns(len(perf_items))
            for pcol, (lbl, val) in zip(p_cols, perf_items):
                if val is None:
                    pcol.markdown(f"<div class='metric-card'><div class='metric-label'>{lbl}</div><div class='metric-value' style='color:#555'>N/A</div></div>", unsafe_allow_html=True)
                    continue
                clr  = "#4caf82" if val >= 0 else "#e05c5c"
                fill = min(abs(val) / max_abs_perf * 100, 100)
                pcol.markdown(
                    f"<div class='metric-card'>"
                    f"<div class='metric-label'>{lbl}</div>"
                    f"<div class='metric-value' style='color:{clr}'>{val:+.2f}%</div>"
                    f"<div class='horizon-bar-track'>"
                    f"<div class='horizon-bar-fill' style='width:{fill:.1f}%;background:{clr}'></div>"
                    f"</div></div>",
                    unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # ── Price chart (1 year)
            st.markdown('<div class="section-header">1-Year Price Chart</div>', unsafe_allow_html=True)
            hist = res["hist_1y"].copy()
            hist.reset_index(inplace=True)
            date_col = "Date" if "Date" in hist.columns else hist.columns[0]
            fig_hist = go.Figure()
            fig_hist.add_trace(go.Scatter(
                x=hist[date_col], y=hist["Close"],
                fill="tozeroy",
                fillcolor="rgba(92,107,192,0.12)",
                line=dict(color="#5c6bc0", width=2),
                name="Close",
            ))
            # MA overlays
            for ma_val, ma_label, ma_clr in [
                (res["ma50"],  "MA50",  "#c9924a"),
                (res["ma200"], "MA200", "#e05c5c"),
            ]:
                if ma_val:
                    fig_hist.add_hline(y=ma_val, line_dash="dot", line_color=ma_clr,
                                       annotation_text=ma_label,
                                       annotation_font_color=ma_clr,
                                       annotation_position="right")
            if res["analyst_target"]:
                fig_hist.add_hline(y=res["analyst_target"], line_dash="dash",
                                   line_color="#4caf82",
                                   annotation_text=f"Analyst Target ${res['analyst_target']:.2f}",
                                   annotation_font_color="#4caf82",
                                   annotation_position="right")
            fig_hist.update_layout(
                paper_bgcolor="#16192a", plot_bgcolor="#1e2235",
                font=dict(color="#cdd2ee"),
                xaxis=dict(gridcolor="#2a2f4a", tickfont=dict(color="#8892c8")),
                yaxis=dict(gridcolor="#2a2f4a", tickfont=dict(color="#8892c8")),
                margin=dict(t=20, l=20, r=80, b=20), height=320,
                showlegend=False,
            )
            st.plotly_chart(fig_hist, use_container_width=True)

            # ── Two verdict columns
            st.markdown('<div class="section-header">Outlook Summary</div>', unsafe_allow_html=True)
            v_col_st, v_col_lt = st.columns(2)

            with v_col_st:
                sc = res["st_score"]
                sc_fill = min(abs(sc) / 12 * 100, 100)
                sc_color = res["st_color"]
                html(f"""
<div class='verdict-box verdict-{res["st_cls"]}'>
<div class='verdict-label'>⚡ Short-Term Outlook (Days–Weeks)</div>
<div class='verdict-text' style='color:{sc_color}'>{res["st_verdict"]}</div>
<div class='verdict-sub'>Technical Score: {sc:+d} / 12</div>
<div class='horizon-bar-track' style='margin-top:8px'>
<div class='horizon-bar-fill' style='width:{sc_fill:.1f}%;background:{sc_color}'></div>
</div>
</div>""")
                st.markdown('<div style="font-size:0.78rem;color:#8b92b8;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px">Key Reasons</div>', unsafe_allow_html=True)
                for rtype, rtxt in res["st_reasons"]:
                    icon = "🟢" if rtype == "bull" else ("🔴" if rtype == "bear" else "⚪")
                    clr  = "#4caf82" if rtype == "bull" else ("#e05c5c" if rtype == "bear" else "#8892c8")
                    html(f"""
<div class='reason-item'>
<span class='reason-icon'>{icon}</span>
<span style='color:{clr}'>{rtxt}</span>
</div>""")

            with v_col_lt:
                lc = res["lt_score"]
                lc_fill = min(abs(lc) / 16 * 100, 100)
                lc_color = res["lt_color"]
                html(f"""
<div class='verdict-box verdict-{res["lt_cls"]}'>
<div class='verdict-label'>📈 Long-Term Outlook (Months–Years)</div>
<div class='verdict-text' style='color:{lc_color}'>{res["lt_verdict"]}</div>
<div class='verdict-sub'>Fundamental Score: {lc:+d} / 16</div>
<div class='horizon-bar-track' style='margin-top:8px'>
<div class='horizon-bar-fill' style='width:{lc_fill:.1f}%;background:{lc_color}'></div>
</div>
</div>""")
                st.markdown('<div style="font-size:0.78rem;color:#8b92b8;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px">Key Reasons</div>', unsafe_allow_html=True)
                for rtype, rtxt in res["lt_reasons"]:
                    icon = "🟢" if rtype == "bull" else ("🔴" if rtype == "bear" else "⚪")
                    clr  = "#4caf82" if rtype == "bull" else ("#e05c5c" if rtype == "bear" else "#8892c8")
                    html(f"""
<div class='reason-item'>
<span class='reason-icon'>{icon}</span>
<span style='color:{clr}'>{rtxt}</span>
</div>""")

            st.markdown("<br>", unsafe_allow_html=True)

            # ── Price Targets panel
            st.markdown('<div class="section-header">Price Targets</div>', unsafe_allow_html=True)
            pt_c1, pt_c2 = st.columns(2)

            with pt_c1:
                html(f"""
<div class='anal-section anal-section-bull'>
<div class='anal-title'>📊 Analyst Consensus</div>
<div style='display:flex;gap:20px;flex-wrap:wrap'>
<div class='fund-item'>
<div class='fund-key'>Recommendation</div>
<div class='fund-val' style='color:#00e676;text-transform:uppercase'>{str(res["analyst_rec"]).replace("-"," ")}</div>
</div>
<div class='fund-item'>
<div class='fund-key'>Avg Target</div>
<div class='fund-val'>{f"${res['analyst_target']:.2f}" if res['analyst_target'] else "N/A"}</div>
<div class='fund-note'>{f"{res['analyst_upside']:+.1f}% from current" if res['analyst_upside'] is not None else ""}</div>
</div>
<div class='fund-item'>
<div class='fund-key'>Low Target</div>
<div class='fund-val' style='color:#ff5252'>{f"${res['analyst_low']:.2f}" if res['analyst_low'] else "N/A"}</div>
</div>
<div class='fund-item'>
<div class='fund-key'>High Target</div>
<div class='fund-val' style='color:#00e676'>{f"${res['analyst_high']:.2f}" if res['analyst_high'] else "N/A"}</div>
</div>
<div class='fund-item'>
<div class='fund-key'># Analysts</div>
<div class='fund-val'>{res["num_analysts"] or "N/A"}</div>
</div>
</div>
</div>""")

            with pt_c2:
                def proj_target(mult): return f"${cp * mult:.{dp}f}"
                bear_t = proj_target(0.85)
                base_t = proj_target(1.10)
                bull_t = proj_target(1.25)
                moon_t = proj_target(1.50)
                html(f"""
<div class='anal-section anal-section-neutral'>
<div class='anal-title'>🎯 Scenario Price Targets</div>
<div class='fund-grid'>
<div class='fund-item'>
<div class='fund-key'>🔴 Bear Case (-15%)</div>
<div class='fund-val' style='color:#ff5252'>{bear_t}</div>
</div>
<div class='fund-item'>
<div class='fund-key'>🟡 Base Case (+10%)</div>
<div class='fund-val' style='color:#ffb300'>{base_t}</div>
</div>
<div class='fund-item'>
<div class='fund-key'>🟢 Bull Case (+25%)</div>
<div class='fund-val' style='color:#00e676'>{bull_t}</div>
</div>
<div class='fund-item'>
<div class='fund-key'>🚀 Moonshot (+50%)</div>
<div class='fund-val' style='color:#b9f6ca'>{moon_t}</div>
</div>
</div>
</div>""")

            st.markdown("<br>", unsafe_allow_html=True)

            # ── Fundamentals + Technicals side by side
            fund_col, tech_col = st.columns(2)

            with fund_col:
                html("""
<div class='anal-section anal-section-neutral'>
<div class='anal-title'>💰 Fundamental Metrics</div>""")
                def fund_row(key, val, note=""):
                    clr = "#cdd2ee"
                    html(f"""
<div class='ta-row'>
<span class='ta-key'>{key}</span>
<div style='text-align:right'>
<span class='ta-val' style='color:{clr}'>{val}</span>
{f"<div style='font-size:0.68rem;color:#6e7aaa'>{note}</div>" if note else ""}
</div>
</div>""")
                fund_row("P/E (TTM)",           _fmt_val(res["pe"],  1, suffix="x"), "< 15 cheap, > 50 expensive")
                fund_row("P/E (Forward)",        _fmt_val(res["fwd_pe"], 1, suffix="x"))
                fund_row("EPS (TTM)",            _fmt_val(res["eps_ttm"], 2, prefix="$"))
                fund_row("EPS (Forward)",        _fmt_val(res["eps_fwd"], 2, prefix="$"))
                fund_row("Revenue Growth",       _fmt_pct(res["rev_gr"],  100))
                fund_row("Earnings Growth",      _fmt_pct(res["earn_gr"], 100))
                fund_row("Profit Margin",        _fmt_pct(res["profit_margin"], 100))
                fund_row("ROE",                  _fmt_pct(res["roe"], 100))
                fund_row("Debt/Equity",          _fmt_val(res["debt_eq"], 1, suffix="%") if res["debt_eq"] else "N/A")
                fund_row("Current Ratio",        _fmt_val(res["curr_ratio"], 2))
                fund_row("Price/Book",           _fmt_val(res["pb"], 1, suffix="x"))
                fund_row("Price/Sales",          _fmt_val(res["ps"], 1, suffix="x"))
                fund_row("EV/EBITDA",            _fmt_val(res["ev_ebit"], 1, suffix="x"))
                fund_row("Dividend Yield",       _fmt_pct(res["div_yield"], 100) if res["div_yield"] else "None")
                html("</div>")

            with tech_col:
                html("""
<div class='anal-section anal-section-neutral'>
<div class='anal-title'>📐 Technical Indicators</div>""")
                def tech_row(key, val, clr="#cdd2ee"):
                    html(f"""
<div class='ta-row'>
<span class='ta-key'>{key}</span>
<span class='ta-val' style='color:{clr}'>{val}</span>
</div>""")
                ma20_c  = "#4caf82" if res["ma20"]  and cp > res["ma20"]  else "#e05c5c"
                ma50_c  = "#4caf82" if res["ma50"]  and cp > res["ma50"]  else "#e05c5c"
                ma200_c = "#4caf82" if res["ma200"] and cp > res["ma200"] else "#e05c5c"
                rsi_c   = "#4caf82" if res["rsi"] < 40 else ("#e05c5c" if res["rsi"] > 65 else "#c9924a")
                macd_c  = "#4caf82" if res["macd_cross"] == "BULLISH" else "#e05c5c"
                vol_c   = "#4caf82" if res["vol_trend"] == "RISING" else ("#e05c5c" if res["vol_trend"] == "FALLING" else "#c9924a")
                tech_row("Price vs MA20",  f"${res['ma20']:.{dp}f} ({'↑ Above' if cp > (res['ma20'] or 0) else '↓ Below'})", ma20_c)
                tech_row("Price vs MA50",  f"${res['ma50']:.{dp}f} ({'↑ Above' if cp > (res['ma50'] or 0) else '↓ Below'})" if res['ma50'] else "N/A", ma50_c)
                tech_row("Price vs MA200", f"${res['ma200']:.{dp}f} ({'↑ Above' if cp > (res['ma200'] or 0) else '↓ Below'})" if res['ma200'] else "N/A", ma200_c)
                tech_row("RSI (14)",       f"{res['rsi']:.1f}", rsi_c)
                tech_row("MACD Signal",    res["macd_cross"], macd_c)
                tech_row("Bollinger Band", res["bb_pos"],
                         "#4caf82" if "OVERSOLD" in res["bb_pos"] else ("#e05c5c" if "OVERBOUGHT" in res["bb_pos"] else "#c9924a"))
                tech_row("Volume Trend",   res["vol_trend"], vol_c)
                tech_row("52W High",       f"${res['hi52']:.{dp}f} ({res['pct_from_hi']:+.1f}%)",
                         "#c9924a" if res["pct_from_hi"] > -5 else "#8892c8")
                tech_row("52W Low",        f"${res['lo52']:.{dp}f} ({res['pct_from_lo']:+.1f}%)", "#8892c8")
                html("</div>")

            st.markdown("<br>", unsafe_allow_html=True)

            # ── Latest News
            if res["news"]:
                st.markdown('<div class="section-header">Latest News</div>', unsafe_allow_html=True)
                for art in res["news"][:6]:
                    title = art.get("title","")
                    link  = art.get("link","")
                    pub   = art.get("publisher","")
                    lnk_h = f'<a href="{link}" target="_blank" style="color:#7986cb;font-size:0.78rem">🔗 Read</a>' if link else ""
                    html(f"""
<div class='news-item'>
<div class='news-title'>📰 {title}</div>
<div class='news-meta'>{pub}&nbsp;&nbsp;{lnk_h}</div>
</div>""")

            # ── Business summary (collapsed)
            if res["summary"]:
                with st.expander("📄 About the Company"):
                    st.markdown(f"<p style='color:#9fa8da;font-size:0.85rem;line-height:1.6'>{res['summary']}</p>",
                                unsafe_allow_html=True)

    else:
        html("""
<div style='text-align:center;padding:60px 20px;color:#6e7aaa'>
<div style='font-size:3rem'>🔬</div>
<div style='font-size:1.1rem;margin-top:12px'>Enter a ticker symbol above and click <b>Analyze Stock</b>.</div>
<div style='font-size:0.82rem;margin-top:8px;color:#555'>
Works with any US-listed stock — large caps, mid caps, small caps, and penny stocks.
</div>
</div>""")

    ra1, ra2, ra3 = st.columns([1, 1, 4])
    with ra1:
        if st.button("🔄 Refresh", key="refresh_analyzer"):
            st.cache_data.clear(); st.rerun()
    html("""
<hr style='border-color:#2d3154;margin-top:30px'>
<div style='text-align:center;color:#555;font-size:0.75rem'>
Fundamental data from Yahoo Finance · Technical indicators calculated from price history · Not financial advice
</div>""")




# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5 — FULL MARKET SCREENER
# ═══════════════════════════════════════════════════════════════════════════════
with tab_screener:

    html("""
<h2 style='color:#a8aece;font-size:1.4rem;margin-bottom:4px'>🌐 Full Market Screener</h2>
<p style='color:#5a6080;font-size:0.85rem'>
Scans the entire NASDAQ-listed universe (~7,000 stocks) including micro-caps, small-caps,
penny stocks, and NCM-listed names like RTB. Filter by price, volume, market cap, and sector.
</p>""")

    # ── Filter controls
    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        price_range = st.slider("Price Range ($)", 0.01, 500.0, (0.01, 50.0), 0.01, key="sc_price",
                                format="$%.2f")
    with fc2:
        min_vol_sc  = st.number_input("Min Daily Volume", min_value=0, value=10_000,
                                      step=5_000, key="sc_vol")
    with fc3:
        max_cap     = st.number_input("Max Market Cap ($M)", min_value=1, value=500,
                                      step=50, key="sc_cap")

    fc4, fc5 = st.columns([2, 1])
    with fc4:
        ALL_SECTORS = [
            "Technology","Healthcare","Finance","Consumer Discretionary",
            "Consumer Staples","Industrials","Energy","Utilities",
            "Real Estate","Materials","Telecommunications","Unknown"
        ]
        sel_sectors = st.multiselect("Filter by Sector (leave empty = all)",
                                     ALL_SECTORS, default=[], key="sc_sec")
    with fc5:
        search_q = st.text_input("Search Symbol / Name", placeholder="e.g. RTB", key="sc_q")

    sc_sort   = st.selectbox("Sort By", ["Change %", "Volume", "Price", "Cap ($M)", "Symbol"],
                              key="sc_sort")
    sc_asc    = st.checkbox("Ascending", value=False, key="sc_asc")
    sc_top    = st.slider("Show top N results", 25, 500, 100, 25, key="sc_top")

    sc_run = st.button("🔍 Screen Full Market", key="sc_run")

    if sc_run or "sc_results" in st.session_state:
        if sc_run:
            st.session_state.pop("sc_results", None)
            with st.spinner("Fetching full NASDAQ universe (~7,000 stocks)..."):
                result_df, err = fetch_full_market(
                    min_price    = float(price_range[0]),
                    max_price    = float(price_range[1]),
                    min_vol      = int(min_vol_sc),
                    max_mktcap_m = float(max_cap),
                    sectors      = sel_sectors,
                    search       = search_q,
                )
            if err:
                st.error(f"API error: {err}")
                st.stop()
            st.session_state["sc_results"] = result_df
            st.session_state["sc_time"]    = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        else:
            result_df = st.session_state["sc_results"]

        sc_time = st.session_state.get("sc_time", "—")

        if result_df.empty:
            st.warning("No stocks matched your filters. Try widening the price range, "
                       "lowering the volume minimum, or increasing the market cap limit.")
        else:
            # Sort
            sort_col = sc_sort if sc_sort in result_df.columns else "Change %"
            result_df = result_df.sort_values(sort_col, ascending=sc_asc).head(sc_top).reset_index(drop=True)

            # ── Summary KPIs
            gainers  = int((result_df["Change %"] > 0).sum())
            losers   = int((result_df["Change %"] < 0).sum())
            avg_chg  = float(result_df["Change %"].mean())
            best     = result_df.loc[result_df["Change %"].idxmax()]
            worst    = result_df.loc[result_df["Change %"].idxmin()]

            st.markdown(
                f"<p style='color:#5a6080;font-size:0.78rem'>Screened at {sc_time} · "
                f"<b style='color:#a8aece'>{len(result_df)}</b> stocks matched</p>",
                unsafe_allow_html=True
            )

            for col, lbl, val, clr in zip(
                st.columns(6),
                ["Matched", "Gainers", "Losers", "Avg Change %",
                 f"Best: {best['Symbol']}", f"Worst: {worst['Symbol']}"],
                [str(len(result_df)), str(gainers), str(losers),
                 f"{avg_chg:+.2f}%",
                 f"{float(best['Change %']):+.2f}%",
                 f"{float(worst['Change %']):+.2f}%"],
                ["#cdd2ee","#4caf82","#e05c5c",
                 "#4caf82" if avg_chg >= 0 else "#e05c5c","#4caf82","#e05c5c"]
            ):
                col.markdown(
                    f"<div class='metric-card'>"
                    f"<div class='metric-label'>{lbl}</div>"
                    f"<div class='metric-value' style='color:{clr}'>{val}</div>"
                    f"</div>", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # ── Top Movers bar
            st.markdown('<div class="section-header">Top Movers</div>', unsafe_allow_html=True)
            bar_src = result_df.sort_values("Change %", ascending=False)
            bar_src = pd.concat([bar_src.head(8), bar_src.tail(8).sort_values("Change %")])
            fig_sc_bar = go.Figure(go.Bar(
                x=bar_src["Symbol"],
                y=bar_src["Change %"],
                marker_color=["#4caf82" if v >= 0 else "#e05c5c" for v in bar_src["Change %"]],
                text=[f"{v:+.2f}%" for v in bar_src["Change %"]],
                textposition="outside",
                textfont=dict(color="#cdd2ee", size=11),
                hovertemplate="<b>%{x}</b><br>%{y:+.2f}%<extra></extra>",
            ))
            fig_sc_bar.update_layout(
                paper_bgcolor="#16192a", plot_bgcolor="#1e2235",
                font=dict(color="#cdd2ee"),
                xaxis=dict(tickfont=dict(size=11, color="#8892c8"), gridcolor="#2a2f4a"),
                yaxis=dict(tickfont=dict(size=10, color="#8892c8"), gridcolor="#2a2f4a",
                           zeroline=True, zerolinecolor="#3a3f5a"),
                margin=dict(t=24, l=10, r=10, b=10), height=280, showlegend=False,
            )
            st.plotly_chart(fig_sc_bar, use_container_width=True)

            # ── Sector breakdown pie
            if len(result_df["Sector"].unique()) > 1:
                st.markdown('<div class="section-header">Sector Breakdown</div>', unsafe_allow_html=True)
                sec_counts = result_df["Sector"].value_counts().reset_index()
                sec_counts.columns = ["Sector", "Count"]
                fig_pie = go.Figure(go.Pie(
                    labels=sec_counts["Sector"],
                    values=sec_counts["Count"],
                    hole=0.45,
                    textinfo="label+percent",
                    textfont=dict(size=11, color="#cdd2ee"),
                    marker=dict(colors=[
                        "#4caf82","#6272a4","#c9924a","#3fa8a0","#c08090",
                        "#8892c8","#6abf99","#e05c5c","#88c9a8","#7a82a8",
                        "#a8aece","#5a6080"
                    ]),
                ))
                fig_pie.update_layout(
                    paper_bgcolor="#16192a",
                    font=dict(color="#cdd2ee"),
                    legend=dict(font=dict(color="#8892c8"), bgcolor="#1e2235"),
                    margin=dict(t=10, l=0, r=0, b=0), height=300,
                )
                st.plotly_chart(fig_pie, use_container_width=True)

            # ── Full Results Table
            st.markdown('<div class="section-header">Full Results</div>', unsafe_allow_html=True)

            display_sc = result_df.copy()
            display_sc["Volume"]   = display_sc["Volume"].apply(fmt_volume)
            display_sc["Cap ($M)"] = display_sc["Cap ($M)"].apply(
                lambda x: f"${x/1000:.2f}B" if x >= 1000 else f"${x:.1f}M")
            display_sc["Change %"] = display_sc["Change %"].apply(lambda x: f"{x:+.2f}%")
            display_sc["Change"]   = display_sc["Change"].apply(lambda x: f"{x:+.4f}" if abs(x) < 0.01 else f"{x:+.2f}")

            def _sc_pct_style(v):
                if not isinstance(v, str): return ""
                if v.startswith("+") and v != "+0.00%": return "color:#4caf82;font-weight:600"
                if v.startswith("-"):                   return "color:#e05c5c;font-weight:600"
                return ""

            styled_sc = (
                display_sc[["Symbol","Name","Price","Change","Change %","Volume","Cap ($M)","Sector","Industry"]]
                .style
                .map(_sc_pct_style, subset=["Change %", "Change"])
                .set_properties(**{
                    "background-color": "#1e2235",
                    "color": "#cdd2ee",
                    "border": "1px solid #2a2f4a",
                    "font-size": "0.83rem",
                })
                .set_table_styles([
                    {"selector": "th", "props": [
                        ("background-color", "#1a1d30"), ("color", "#8892c8"),
                        ("font-size", "0.72rem"), ("text-transform", "uppercase"),
                        ("letter-spacing", "0.5px"),
                    ]},
                    {"selector": "tr:hover td", "props": [("background-color", "#222640")]},
                ])
            )
            sel_sc = st.dataframe(
                styled_sc, use_container_width=True, height=600,
                on_select="rerun", selection_mode="single-row", key="sel_sc"
            )
            sel_rows_sc = sel_sc.selection.get("rows", []) if sel_sc else []
            if sel_rows_sc:
                sel_ticker_sc = display_sc["Symbol"].iloc[sel_rows_sc[0]]
                with st.expander(f"📊 {sel_ticker_sc} — Quick Detail", expanded=True):
                    render_stock_detail_panel(sel_ticker_sc)

            # ── Quick Analyze button area
            st.markdown("<br>", unsafe_allow_html=True)
            st.info("💡 To deep-analyze any stock from this list, copy its **Symbol** and paste it "
                    "into the **🔬 Stock Analyzer** tab.")

    else:
        html("""
<div style='text-align:center;padding:60px 20px;color:#5a6080'>
<div style='font-size:3rem'>🌐</div>
<div style='font-size:1.1rem;margin-top:12px;color:#8892c8'>
Click <b>Screen Full Market</b> to scan all ~7,000 NASDAQ-listed stocks.</div>
<div style='font-size:0.82rem;margin-top:10px'>
Includes micro-caps, small-caps, penny stocks, and NCM-listed names (like RTB)
that don't appear in the standard Dow / Nasdaq 100 / S&P 500 lists.
</div>
</div>""")

    rs1, rs2, rs3 = st.columns([1, 1, 4])
    with rs1:
        if st.button("🔄 Refresh", key="refresh_screener"):
            st.cache_data.clear(); st.rerun()
    html("""
<hr style='border-color:#2a2f4a;margin-top:30px'>
<div style='text-align:center;color:#4a5070;font-size:0.75rem'>
Data from NASDAQ Screener API · Refreshed every 15 minutes · Not financial advice
</div>""")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 6 — EOD REVIEW & LEARNING
# ═══════════════════════════════════════════════════════════════════════════════
with tab_eod:

    html("""
<h2 style='color:#a8aece;font-size:1.4rem;margin-bottom:4px'>📋 EOD Review — Score My Predictions</h2>
<p style='color:#5a6080;font-size:0.85rem'>
Run this at market close (4pm ET). It fetches actual closing prices, scores each prediction
as HIT or MISS, stores reasons, and feeds lessons into tomorrow's Day Trade Picks.
</p>""")

    days_available = list_prediction_days()
    if not days_available:
        html("""
<div style='text-align:center;padding:50px 20px;color:#5a6080'>
<div style='font-size:3rem'>📋</div>
<div style='font-size:1.1rem;margin-top:12px;color:#8892c8'>No saved predictions yet.</div>
<div style='font-size:0.82rem;margin-top:8px'>
Run the <b>⚡ Day Trade Picks</b> scanner first — picks are auto-saved each time you scan.
</div>
</div>""")
    else:
        eod_day = st.selectbox("Select prediction date to review", days_available, key="eod_day")
        eod_run = st.button("📊 Run EOD Scoring", key="eod_run")

        picks = load_predictions(eod_day)
        if not picks:
            st.warning(f"No picks found for {eod_day}.")
        else:
            if eod_run:
                with st.spinner("Fetching actual closing prices..."):
                    tickers_eod = [p["ticker"] for p in picks]
                    try:
                        eod_data = yf.download(tickers_eod, period="5d", interval="1d",
                                               auto_adjust=True, progress=False)
                        is_multi = isinstance(eod_data.columns, pd.MultiIndex)
                    except Exception:
                        eod_data = pd.DataFrame()
                        is_multi = False

                    for p in picks:
                        if p.get("eod_result") == "HIT":
                            continue   # already scored
                        try:
                            tk        = p["ticker"]
                            entry     = p["entry"]
                            t1, stop  = p["t1"], p["stop"]
                            direction = p["direction"]

                            # ── Fetch intraday to check if T1 was hit at any point ──
                            try:
                                intra = yf.download(tk, period="1d", interval="5m",
                                                    auto_adjust=True, progress=False)
                                if isinstance(intra.columns, pd.MultiIndex):
                                    intra.columns = intra.columns.get_level_values(0)
                                intra = intra.dropna()
                                intra_high  = float(intra["High"].max())  if not intra.empty else 0
                                intra_low   = float(intra["Low"].min())   if not intra.empty else 9e9
                                intra_close = float(intra["Close"].iloc[-1]) if not intra.empty else 0
                            except Exception:
                                intra_high  = 0
                                intra_low   = 9e9
                                intra_close = 0

                            # Use intraday close as eod_price
                            if is_multi:
                                tk_df = eod_data.xs(tk, level=1, axis=1).dropna()
                            else:
                                tk_df = eod_data.dropna()
                            eod_price = intra_close if intra_close else float(tk_df["Close"].iloc[-1])
                            p["eod_price"] = round(eod_price, 4 if eod_price < 5 else 2)

                            if direction == "LONG":
                                # HIT if intraday high touched T1
                                if intra_high >= t1:
                                    profit_pct = round((t1 - entry) / entry * 100, 2)
                                    p["eod_result"]  = "HIT"
                                    p["miss_reason"] = f"T1 reached intraday at ${t1} (+{profit_pct:.2f}%)"
                                elif intra_low <= stop:
                                    drop = round((stop - entry) / entry * 100, 2)
                                    p["eod_result"]  = "MISS"
                                    p["miss_reason"] = f"Stop hit intraday at ${stop} ({drop:+.2f}% from entry)"
                                else:
                                    move = round((eod_price - entry) / entry * 100, 2)
                                    if move >= 0:
                                        p["eod_result"]  = "PARTIAL"
                                        p["miss_reason"] = f"T1 not reached. Closed ${eod_price} ({move:+.2f}%). Consider tighter T1."
                                    else:
                                        p["eod_result"]  = "MISS"
                                        p["miss_reason"] = f"Closed below entry at ${eod_price} ({move:+.2f}%)"
                            else:
                                if intra_low <= t1:
                                    profit_pct = round((entry - t1) / entry * 100, 2)
                                    p["eod_result"]  = "HIT"
                                    p["miss_reason"] = f"T1 reached intraday at ${t1} (+{profit_pct:.2f}%)"
                                elif intra_high >= stop:
                                    rise = round((stop - entry) / entry * 100, 2)
                                    p["eod_result"]  = "MISS"
                                    p["miss_reason"] = f"Stop hit intraday at ${stop} ({rise:+.2f}% from entry)"
                                else:
                                    move = round((entry - eod_price) / entry * 100, 2)
                                    if move >= 0:
                                        p["eod_result"]  = "PARTIAL"
                                        p["miss_reason"] = f"T1 not reached. Closed ${eod_price} ({move:+.2f}%)"
                                    else:
                                        p["eod_result"]  = "MISS"
                                        p["miss_reason"] = f"Moved against trade. Closed ${eod_price} ({move:+.2f}%)"
                        except Exception as e:
                            p["eod_result"]  = "ERROR"
                            p["miss_reason"] = str(e)

                save_predictions(picks)
                st.success("EOD scoring complete — results saved.")

            # ── Display results
            hits     = [p for p in picks if p.get("eod_result") == "HIT"]
            misses   = [p for p in picks if p.get("eod_result") == "MISS"]
            partials = [p for p in picks if p.get("eod_result") == "PARTIAL"]
            pending  = [p for p in picks if not p.get("eod_result")]

            total = len(picks)
            acc   = round(len(hits) / total * 100) if total else 0

            # KPIs
            for col, lbl, val, clr in zip(
                st.columns(5),
                ["Total Picks","✅ Hits","❌ Misses","🟡 Partial","Accuracy"],
                [str(total), str(len(hits)), str(len(misses)), str(len(partials)), f"{acc}%"],
                ["#cdd2ee","#4caf82","#e05c5c","#c9924a",
                 "#4caf82" if acc >= 60 else ("#c9924a" if acc >= 40 else "#e05c5c")]
            ):
                col.markdown(
                    f"<div class='metric-card'>"
                    f"<div class='metric-label'>{lbl}</div>"
                    f"<div class='metric-value' style='color:{clr}'>{val}</div>"
                    f"</div>", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # Accuracy gauge
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=acc,
                number={"suffix": "%", "font": {"color": "#cdd2ee", "size": 32}},
                gauge={
                    "axis":  {"range": [0, 100], "tickcolor": "#5a6080"},
                    "bar":   {"color": "#4caf82" if acc >= 60 else ("#c9924a" if acc >= 40 else "#e05c5c")},
                    "bgcolor": "#1e2235",
                    "steps": [
                        {"range": [0,  40], "color": "#2a1a1a"},
                        {"range": [40, 60], "color": "#1f1a0f"},
                        {"range": [60,100], "color": "#132010"},
                    ],
                    "threshold": {"line": {"color": "#cdd2ee", "width": 2}, "value": 60},
                },
                title={"text": "Prediction Accuracy", "font": {"color": "#8892c8"}},
            ))
            fig_gauge.update_layout(
                paper_bgcolor="#16192a", font=dict(color="#cdd2ee"),
                margin=dict(t=30, l=30, r=30, b=10), height=220,
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

            # ── Result cards
            def eod_card(p, result_type):
                ticker   = p["ticker"]
                entry    = p.get("entry", p.get("price", 0))
                eod_px   = p.get("eod_price")
                reason   = p.get("miss_reason", "")
                t1       = p.get("t1")
                stop     = p.get("stop")
                strength = p.get("strength","")
                stars    = p.get("stars","")
                s_clr    = "#4caf82" if result_type == "HIT" else ("#e05c5c" if result_type == "MISS" else "#c9924a")
                icon     = "✅" if result_type == "HIT" else ("❌" if result_type == "MISS" else "🟡")
                pnl_pct  = round((eod_px - entry) / entry * 100, 2) if eod_px and entry else None
                pnl_clr  = "#4caf82" if (pnl_pct or 0) >= 0 else "#e05c5c"
                why_html = (f"<div style='background:#1f1200;border-radius:6px;padding:7px 10px;"
                            f"font-size:0.8rem;color:#c9924a;margin-top:7px'>📌 Why: {reason}</div>"
                            if reason else "")
                pnl_html = (f"<span style='color:{pnl_clr};font-weight:600'>{pnl_pct:+.2f}%</span>"
                            if pnl_pct is not None else "")
                html(f"""
<div class='dt-card {"dt-card-long" if result_type == "HIT" else ("dt-card-short" if result_type == "MISS" else "")}'>
<div style='display:flex;justify-content:space-between;align-items:center'>
<div>
<span class='dt-ticker'>{ticker}</span>
<span class='badge' style='background:{s_clr}22;color:{s_clr};border:1px solid {s_clr}55;margin-left:8px'>{icon} {result_type}</span>
<span style='color:#7a82a8;font-size:0.78rem;margin-left:8px'>{p.get("direction","")} · {stars} {strength}</span>
</div>
<div style='text-align:right;font-size:0.82rem'>
<span style='color:#7a82a8'>Entry ${entry}</span>
{f" → <span style='color:#a8aece'>EOD ${eod_px}</span> {pnl_html}" if eod_px else ""}
</div>
</div>
<div style='font-size:0.75rem;color:#5a6080;margin-top:5px'>T1: ${t1} · Stop: ${stop} · Score: {p.get("score","")}</div>
{why_html}
</div>""")

            r_c1, r_c2 = st.columns(2)
            with r_c1:
                st.markdown('<div class="section-header" style="border-color:#4caf82;color:#4caf82">✅ Hits</div>',
                            unsafe_allow_html=True)
                if hits:
                    for p in hits: eod_card(p, "HIT")
                else:
                    st.info("No hits yet — run EOD scoring first.")

                st.markdown('<div class="section-header" style="border-color:#c9924a;color:#c9924a;margin-top:16px">🟡 Partial</div>',
                            unsafe_allow_html=True)
                for p in partials: eod_card(p, "PARTIAL")

            with r_c2:
                st.markdown('<div class="section-header" style="border-color:#e05c5c;color:#e05c5c">❌ Misses — Learning Points</div>',
                            unsafe_allow_html=True)
                if misses:
                    for p in misses:
                        eod_card(p, "MISS")
                else:
                    st.info("No misses — great day! (or run scoring first)")

            # ── All-time accuracy
            all_days = list_prediction_days()
            if len(all_days) > 1:
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown('<div class="section-header">📈 Running Accuracy Trend</div>',
                            unsafe_allow_html=True)
                acc_rows = []
                for d in reversed(all_days):
                    day_picks = load_predictions(d)
                    scored = [p for p in day_picks if p.get("eod_result") in ("HIT","MISS","PARTIAL")]
                    if not scored: continue
                    day_hits = sum(1 for p in scored if p["eod_result"] == "HIT")
                    acc_rows.append({"Date": d, "Accuracy %": round(day_hits/len(scored)*100),
                                     "Picks": len(scored), "Hits": day_hits})
                if acc_rows:
                    acc_hist = pd.DataFrame(acc_rows)
                    fig_acc = go.Figure(go.Bar(
                        x=acc_hist["Date"], y=acc_hist["Accuracy %"],
                        marker_color=["#4caf82" if v>=60 else ("#c9924a" if v>=40 else "#e05c5c")
                                      for v in acc_hist["Accuracy %"]],
                        text=[f"{v}%" for v in acc_hist["Accuracy %"]],
                        textposition="outside", textfont=dict(color="#cdd2ee"),
                    ))
                    fig_acc.update_layout(
                        paper_bgcolor="#16192a", plot_bgcolor="#1e2235",
                        font=dict(color="#cdd2ee"),
                        xaxis=dict(tickfont=dict(color="#8892c8"), gridcolor="#2a2f4a"),
                        yaxis=dict(tickfont=dict(color="#8892c8"), gridcolor="#2a2f4a",
                                   range=[0,110]),
                        margin=dict(t=20,l=20,r=20,b=20), height=240, showlegend=False,
                    )
                    st.plotly_chart(fig_acc, use_container_width=True)

            # ── Pending (not yet scored)
            if pending:
                st.markdown(f"<p style='color:#5a6080;font-size:0.78rem'>"
                            f"{len(pending)} picks not yet scored — click <b>Run EOD Scoring</b>.</p>",
                            unsafe_allow_html=True)

    re1, re2, re3 = st.columns([1, 1, 4])
    with re1:
        if st.button("🔄 Refresh", key="refresh_eod"):
            st.cache_data.clear(); st.rerun()
    html("""
<hr style='border-color:#2a2f4a;margin-top:30px'>
<div style='text-align:center;color:#4a5070;font-size:0.75rem'>
EOD scoring uses Yahoo Finance closing prices · Lessons are automatically applied to next day's picks
</div>""")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 7 — TRADE SIMULATOR
# ═══════════════════════════════════════════════════════════════════════════════
with tab_sim:

    html("""
<h2 style='color:#c5cae9;font-size:1.4rem;margin-bottom:4px'>🎮 Trade Simulator</h2>
<p style='color:#6e7aaa;font-size:0.85rem'>
Enter a stock and investment amount. The simulator fetches live price and trade levels,
tells you exactly when to buy, when to sell each portion, and tracks your P&L in real time.
</p>
<div style='background:#1f1200;border:1px solid #ff6d00;border-radius:8px;padding:10px 16px;margin-bottom:16px;font-size:0.8rem;color:#ff9800'>
⚠️ <b>Simulation only</b> — no real money is used. Practice reading trade levels before going live.
</div>""")

    # ── Today's P&L Widget ────────────────────────────────────────────────────
    _today_str = date.today().isoformat()
    _today_trades = [t for t in list_sim_trades()
                     if (t.get("saved_at","") or "").startswith(_today_str)]

    _today_invested = 0.0
    _today_returned = 0.0
    _today_wins     = 0
    _today_losses   = 0
    _today_open     = 0

    for _tt in _today_trades:
        _ts, _ = load_sim_trade(_tt["trade_id"])
        if not _ts:
            continue
        _inv = _ts.get("actual_invest", 0) or 0
        _ret = (_ts.get("cash_from_t1", 0) + _ts.get("cash_from_t2", 0) +
                _ts.get("cash_from_t3", 0) + _ts.get("cash_from_stop", 0))
        if _ts.get("status") == "IN_TRADE":
            _today_open += 1
            # Count unrealised value using entry as proxy
            _ret += _ts.get("shares_held", 0) * _ts.get("entry", 0)
        _today_invested += _inv
        _today_returned += _ret
        if _ts.get("status") != "IN_TRADE":
            if _ret >= _inv:
                _today_wins += 1
            else:
                _today_losses += 1

    _today_pnl  = round(_today_returned - _today_invested, 2)
    _today_pct  = round(_today_pnl / _today_invested * 100, 2) if _today_invested else 0
    _pnl_clr    = "#4caf82" if _today_pnl >= 0 else "#e05c5c"
    _pnl_arrow  = "▲" if _today_pnl >= 0 else "▼"
    _pnl_sign   = "+" if _today_pnl >= 0 else ""
    _total_trades = len(_today_trades)

    if _total_trades > 0:
        _tw1, _tw2, _tw3, _tw4, _tw5 = st.columns(5)
        for _col, _lbl, _val, _clr in [
            (_tw1, "Today's P&L",    f"{_pnl_sign}${abs(_today_pnl):,.2f}", _pnl_clr),
            (_tw2, "Return %",       f"{_pnl_sign}{_today_pct:.1f}%",        _pnl_clr),
            (_tw3, "Total Invested", f"${_today_invested:,.2f}",              "#cdd2ee"),
            (_tw4, "Wins / Losses",  f"✅ {_today_wins}  ❌ {_today_losses}", "#cdd2ee"),
            (_tw5, "Open Trades",    f"{_today_open}",                        "#c9924a" if _today_open else "#5a6080"),
        ]:
            _col.markdown(f"""
<div style='background:{"#0d1f14" if _clr=="#4caf82" else ("#1f0d0d" if _clr=="#e05c5c" else "#1e2235")};
     border:1px solid {"#4caf8244" if _clr=="#4caf82" else ("#e05c5c44" if _clr=="#e05c5c" else "#2a2f4a")};
     border-radius:10px;padding:12px 16px;text-align:center'>
  <div style='font-size:0.7rem;color:#5a6080;text-transform:uppercase;
              letter-spacing:0.08em;margin-bottom:4px'>{_lbl}</div>
  <div style='font-size:1.3rem;font-weight:800;color:{_clr}'>{_val}</div>
</div>""", unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
    else:
        st.markdown("""
<div style='background:#1e2235;border:1px solid #2a2f4a;border-radius:10px;
            padding:12px 18px;margin-bottom:14px;text-align:center;
            font-size:0.85rem;color:#5a6080'>
  📅 No trades today yet — your P&L will appear here once you start trading.
</div>""", unsafe_allow_html=True)

    # ── Portfolio Chart ────────────────────────────────────────────────────────
    st.markdown("### 📊 Portfolio Overview")
    _all_sim_top = list_sim_trades()

    if _all_sim_top:
        _chart_rows = []
        _total_inv  = 0
        _total_cur  = 0

        for _t in _all_sim_top:
            _s2, _ = load_sim_trade(_t["trade_id"])
            if not _s2:
                continue
            if _s2.get("status") == "IN_TRADE":
                try:
                    _cd = yf.download(_s2["ticker"], period="1d", interval="5m",
                                      auto_adjust=True, progress=False)
                    if isinstance(_cd.columns, pd.MultiIndex):
                        _cd.columns = _cd.columns.get_level_values(0)
                    _cd = _cd.dropna()
                    _cp = float(_cd["Close"].iloc[-1]) if not _cd.empty else _s2["entry"]
                except Exception:
                    _cp = _s2["entry"]
                _cash_sec = (_s2.get("cash_from_t1", 0) + _s2.get("cash_from_t2", 0) +
                             _s2.get("cash_from_t3", 0))
                _tnow = round(_cp * _s2.get("shares_held", 0) + _cash_sec, 2)
            else:
                _tnow = round(_s2.get("cash_from_t1", 0) + _s2.get("cash_from_t2", 0) +
                              _s2.get("cash_from_t3", 0) + _s2.get("cash_from_stop", 0), 2)

            _inv   = _s2.get("actual_invest", 0)
            _pnl   = round(_tnow - _inv, 2)
            _ppct  = round(_pnl / _inv * 100, 2) if _inv else 0
            _chart_rows.append({"Ticker": _s2["ticker"], "Invested": _inv,
                                 "Current": _tnow, "P&L": _pnl, "P&L %": _ppct})
            _total_inv += _inv
            _total_cur += _tnow

        if _chart_rows:
            _cdf       = pd.DataFrame(_chart_rows)
            _tpnl      = round(_total_cur - _total_inv, 2)
            _tpct      = round(_tpnl / _total_inv * 100, 2) if _total_inv else 0
            _ov_clr    = "#4caf82" if _tpnl >= 0 else "#e05c5c"

            _pc1, _pc2, _pc3, _pc4 = st.columns(4)
            for _col, _lbl, _val, _clr in [
                (_pc1, "Total Invested", f"${_total_inv:,.2f}",  "#cdd2ee"),
                (_pc2, "Current Value",  f"${_total_cur:,.2f}",  "#cdd2ee"),
                (_pc3, "Total P&L",      f"{'+$' if _tpnl>=0 else '-$'}{abs(_tpnl):,.2f}", _ov_clr),
                (_pc4, "Return",         f"{_tpct:+.2f}%",       _ov_clr),
            ]:
                _col.markdown(f"""
<div class='metric-card'>
  <div class='metric-label'>{_lbl}</div>
  <div class='metric-value' style='color:{_clr}'>{_val}</div>
</div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # ── Load actual trade state for each ticker (entry price + shares) ─
            _trade_state = {}
            for _t in list_sim_trades():
                _ts, _ = load_sim_trade(_t["trade_id"])
                if _ts:
                    _trade_state[_ts["ticker"]] = _ts

            # ── Fetch intraday data for all tickers once ───────────────────────
            _intraday_cache = {}
            for _, _row in _cdf.iterrows():
                try:
                    _td = yf.download(_row["Ticker"], period="1d", interval="5m",
                                      auto_adjust=True, progress=False)
                    if isinstance(_td.columns, pd.MultiIndex):
                        _td.columns = _td.columns.get_level_values(0)
                    _td = _td.dropna().reset_index()
                    if not _td.empty and "Close" in _td.columns:
                        _intraday_cache[_row["Ticker"]] = _td
                except Exception:
                    pass

            def _get_shares(ticker, invested):
                """Use real entry price from saved trade, fallback to invested/open."""
                _ts = _trade_state.get(ticker)
                if _ts and _ts.get("entry") and _ts["entry"] > 0:
                    return _ts.get("shares", invested / _ts["entry"])
                _td = _intraday_cache.get(ticker)
                if _td is not None and not _td.empty:
                    _op = float(_td["Close"].iloc[0])
                    return invested / _op if _op > 0 else 0
                return 0

            def _portfolio_value_series(ticker, shares):
                """Return (times, values) — value = shares_held * price at each bar."""
                _ts  = _trade_state.get(ticker, {})
                _sh  = _ts.get("shares_held", shares)   # remaining shares after sells
                _ca  = (_ts.get("cash_from_t1", 0) + _ts.get("cash_from_t2", 0) +
                        _ts.get("cash_from_t3", 0) + _ts.get("cash_from_stop", 0))
                _td  = _intraday_cache.get(ticker)
                if _td is None or _td.empty:
                    return [], []
                _tcol = "Datetime" if "Datetime" in _td.columns else _td.columns[0]
                _xs   = _td[_tcol].tolist()
                # value at each bar = locked cash + remaining shares * current price
                _ys   = [round(_ca + float(p) * _sh, 2) for p in _td["Close"].tolist()]
                return _xs, _ys

            _palette = ["#e8622a","#4caf82","#6272a4","#c9924a","#69f0ae",
                        "#b9f6ca","#ff5252","#3fa8a0","#8892c8","#c08090"]

            # ── Stock selector ─────────────────────────────────────────────────
            _ticker_options = ["📊 All Stocks"] + [r["Ticker"] for _, r in _cdf.iterrows()]
            _sel_ticker = st.selectbox(
                "Click a stock to see its individual chart:",
                _ticker_options,
                key="portfolio_stock_select",
            )

            # ── Build portfolio chart ──────────────────────────────────────────
            _fig_port = go.Figure()

            # Total portfolio value line = sum of all per-stock value series
            _all_times = None
            _total_ys  = None
            for _, _row in _cdf.iterrows():
                _sh   = _get_shares(_row["Ticker"], _row["Invested"])
                _xs, _ys = _portfolio_value_series(_row["Ticker"], _sh)
                if not _xs:
                    continue
                if _all_times is None:
                    _all_times = _xs
                    _total_ys  = _ys[:]
                else:
                    _min_len   = min(len(_total_ys), len(_ys))
                    _total_ys  = [round(_total_ys[i] + _ys[i], 2) for i in range(_min_len)]
                    _all_times = _all_times[:_min_len]

            # Add total line (bold white)
            if _all_times and _total_ys:
                _fig_port.add_trace(go.Scatter(
                    x=_all_times, y=_total_ys,
                    mode="lines",
                    name="📊 Total Portfolio",
                    line=dict(color="#ffffff", width=3, shape="spline", smoothing=0.4),
                    hovertemplate="<b>Total</b>  %{x|%H:%M}<br>$%{y:,.2f}<extra></extra>",
                    visible=True if _sel_ticker == "📊 All Stocks" else "legendonly",
                ))
                _fig_port.add_trace(go.Scatter(
                    x=[_all_times[-1]], y=[_total_ys[-1]],
                    mode="markers+text",
                    marker=dict(size=10, color="#ffffff", line=dict(color="#16192a", width=2)),
                    text=[f"  Total  ${_total_ys[-1]:,.2f}"],
                    textposition="middle right",
                    textfont=dict(color="#ffffff", size=11),
                    showlegend=False, hoverinfo="skip",
                    visible=True if _sel_ticker == "📊 All Stocks" else False,
                ))

            # Total invested dotted line
            _fig_port.add_hline(
                y=_total_inv,
                line=dict(color="rgba(255,255,255,0.25)", width=1.5, dash="dot"),
                annotation_text=f"Invested ${_total_inv:,.2f}",
                annotation_font_color="rgba(255,255,255,0.4)",
                annotation_font_size=10,
                annotation_position="right",
            )

            # Individual stock lines
            for _idx, (_, _row) in enumerate(_cdf.iterrows()):
                _sh      = _get_shares(_row["Ticker"], _row["Invested"])
                _xs, _ys = _portfolio_value_series(_row["Ticker"], _sh)
                if not _xs:
                    continue
                _last_val = _ys[-1]
                _lc = _palette[_idx % len(_palette)]
                _vis = True if (_sel_ticker == "📊 All Stocks" or _sel_ticker == _row["Ticker"]) else "legendonly"

                _fig_port.add_trace(go.Scatter(
                    x=_xs, y=_ys, mode="lines",
                    name=_row["Ticker"],
                    line=dict(color=_lc, width=2.5, shape="spline", smoothing=0.4),
                    hovertemplate=f"<b>{_row['Ticker']}</b>  %{{x|%H:%M}}<br>Value: $%{{y:,.2f}}<extra></extra>",
                    visible=_vis,
                ))
                _fig_port.add_trace(go.Scatter(
                    x=[_xs[-1]], y=[_last_val],
                    mode="markers+text",
                    marker=dict(size=8, color=_lc, line=dict(color="#ffffff", width=2)),
                    text=[f"  {_row['Ticker']}  ${_last_val:,.2f}"],
                    textposition="middle right",
                    textfont=dict(color=_lc, size=10),
                    showlegend=False, hoverinfo="skip",
                    visible=_vis,
                ))

                # Buy/sell markers for selected stock
                if _sel_ticker == _row["Ticker"]:
                    _ts3 = _trade_state.get(_row["Ticker"])
                    _, _l3 = load_sim_trade(_ts3.get("trade_id","") if _ts3 else "")
                    if _l3:
                        for _ev in _l3:
                            _ec = "#4caf82" if "BUY" in _ev["action"] else "#e05c5c"
                            _es = "triangle-up" if "BUY" in _ev["action"] else "triangle-down"
                            _ev_val = round(_ev["price"] * _sh, 2)
                            _fig_port.add_trace(go.Scatter(
                                x=[_xs[-1]], y=[_ev_val],
                                mode="markers+text",
                                marker=dict(symbol=_es, size=14, color=_ec,
                                            line=dict(color="#fff", width=1.5)),
                                text=[f"  {_ev['action']}"],
                                textposition="top center",
                                textfont=dict(color=_ec, size=9),
                                hovertemplate=f"<b>{_ev['action']}</b><br>${_ev['price']}<extra></extra>",
                                showlegend=False,
                            ))

            _fig_port.update_layout(
                paper_bgcolor="#16192a",
                plot_bgcolor="#1e2235",
                font=dict(color="#cdd2ee", family="Inter, sans-serif"),
                xaxis=dict(
                    tickfont=dict(color="#8892c8", size=11),
                    gridcolor="#2a2f4a",
                    tickformat="%H:%M",
                    showline=False,
                    rangeslider=dict(visible=False),
                    showspikes=True,
                    spikecolor="#6272a4",
                    spikethickness=1,
                    spikedash="dot",
                    spikemode="across",
                ),
                yaxis=dict(
                    tickfont=dict(color="#8892c8", size=11),
                    gridcolor="#2a2f4a",
                    tickprefix="$",
                    side="right",
                    showspikes=True,
                    spikecolor="#6272a4",
                    spikethickness=1,
                    spikedash="dot",
                    spikemode="across",
                ),
                legend=dict(
                    font=dict(color="#8892c8", size=11),
                    bgcolor="#1e2235",
                    bordercolor="#2a2f4a",
                    orientation="h",
                    y=-0.2,
                ),
                hovermode="x unified",
                hoverlabel=dict(
                    bgcolor="#1e2235",
                    bordercolor="#2a2f4a",
                    font=dict(color="#cdd2ee", size=12),
                ),
                margin=dict(t=40, l=10, r=120, b=50),
                height=380,
                title=dict(
                    text=(f"📈 {_sel_ticker} — Value Over Today"
                          if _sel_ticker != "📊 All Stocks"
                          else "📈 Portfolio Value Over Today — Each Stock + Total"),
                    font=dict(color="#a8aece", size=13),
                ),
            )
            # Only show chart if we have actual intraday data; otherwise show summary table
            _has_chart_data = any(
                len(_portfolio_value_series(r["Ticker"], _get_shares(r["Ticker"], r["Invested"]))[0]) > 0
                for _, r in _cdf.iterrows()
            )
            if _has_chart_data:
                st.plotly_chart(_fig_port, use_container_width=True,
                                config={"displayModeBar": False})
            else:
                st.info("📅 Intraday chart only available during the trading day. Showing trade summary below.")
                _sum_rows = []
                for _, _r in _cdf.iterrows():
                    _clr = "🟢" if _r["P&L"] >= 0 else "🔴"
                    _sum_rows.append({
                        "Ticker":    _r["Ticker"],
                        "Invested":  f"${_r['Invested']:,.2f}",
                        "Final Value": f"${_r['Current']:,.2f}",
                        "P&L":       f"{'+$' if _r['P&L']>=0 else '-$'}{abs(_r['P&L']):,.2f}",
                        "Return":    f"{_r['P&L %']:+.2f}%",
                        "Result":    _clr,
                    })
                st.dataframe(pd.DataFrame(_sum_rows), use_container_width=True, hide_index=True)


    else:
        st.info("No trades yet — buy a stock below and the portfolio chart will appear here.")

    st.markdown("---")

    # ── Active Trade Monitor ───────────────────────────────────────────────────
    st.markdown("### 🔔 Active Trade Monitor")
    active_trades = [t for t in list_sim_trades() if t["status"] == "IN_TRADE"]

    if not active_trades:
        st.info("No active trades. Buy a stock below and it will be monitored here.")
    else:
        mon_refresh = st.button("🔄 Check All Prices Now", key="mon_refresh")

        for t in active_trades:
            _s, _l = load_sim_trade(t["trade_id"])
            if not _s:
                continue

            dp_m = _s.get("dp", 4)

            # Fetch live price — fast_info for near real-time
            try:
                mon_price = get_live_price(_s["ticker"]) or None
            except Exception:
                mon_price = None

            if mon_price is None:
                st.warning(f"Could not fetch live price for **{_s['ticker']}**.")
                continue

            entry = _s["entry"]
            t1    = _s["t1"]
            t2    = _s["t2"]
            t3    = _s["t3"]
            stop  = _s["stop"]
            shares_held = _s["shares_held"]
            pnl_now = round((mon_price - entry) * shares_held, 2)
            pnl_pct = round((mon_price - entry) / entry * 100, 2) if entry else 0
            pnl_clr = "#4caf82" if pnl_now >= 0 else "#e05c5c"

            # Determine alert level
            if mon_price <= stop:
                alert_level = "STOP"
                alert_color = "#ff5252"
                alert_bg    = "#2a0a0a"
                alert_bdr   = "#ff5252"
                alert_icon  = "🚨"
                alert_title = f"STOP LOSS HIT — EXIT NOW!"
                alert_msg   = (f"Price <b>${mon_price:.{dp_m}f}</b> has hit your stop at "
                               f"<b>${stop}</b>. Sell all <b>{shares_held} shares</b> immediately "
                               f"to limit your loss.")
                alert_action = f"Go below → click 🔴 Hit Stop Loss"
            elif mon_price >= t3 and _s.get("shares_sold_t3", 0) == 0:
                alert_level = "T3"
                alert_color = "#b9f6ca"
                alert_bg    = "#0a2010"
                alert_bdr   = "#b9f6ca"
                alert_icon  = "🚀"
                alert_title = f"T3 MOONSHOT REACHED — ${t3}"
                alert_msg   = (f"Price <b>${mon_price:.{dp_m}f}</b> has reached your moonshot target "
                               f"<b>T3 = ${t3}</b>. Consider selling all <b>{shares_held} remaining shares</b> "
                               f"for maximum profit.")
                alert_action = "Go below → click Sell all at T3 🚀"
            elif mon_price >= t2 and _s.get("shares_sold_t2", 0) == 0:
                alert_level = "T2"
                alert_color = "#69f0ae"
                alert_bg    = "#0a2010"
                alert_bdr   = "#69f0ae"
                alert_icon  = "✅"
                alert_title = f"T2 REACHED — ${t2}"
                alert_msg   = (f"Price <b>${mon_price:.{dp_m}f}</b> has reached <b>T2 = ${t2}</b>. "
                               f"Sell your remaining <b>{shares_held} shares</b> to close the full trade "
                               f"with profit.")
                alert_action = "Go below → click Sell rest at T2"
            elif mon_price >= t1 and _s.get("shares_sold_t1", 0) == 0:
                alert_level = "T1"
                alert_color = "#00e676"
                alert_bg    = "#0a2010"
                alert_bdr   = "#00e676"
                alert_icon  = "🟡"
                alert_title = f"T1 REACHED — ${t1}"
                alert_msg   = (f"Price <b>${mon_price:.{dp_m}f}</b> has reached <b>T1 = ${t1}</b>. "
                               f"Sell <b>50% ({shares_held // 2} shares)</b> now and move your stop "
                               f"up to entry <b>${entry}</b>.")
                alert_action = "Go below → click Sell 50% at T1"
            else:
                # No level hit — show progress bar toward next target
                next_target = t1 if mon_price < t1 else (t2 if mon_price < t2 else t3)
                next_label  = "T1" if mon_price < t1 else ("T2" if mon_price < t2 else "T3")
                pct_to_next = round((next_target - entry) / entry * 100, 2) if entry else 0
                pct_done    = round((mon_price - entry) / (next_target - entry) * 100, 1) if (next_target - entry) != 0 else 0
                pct_done    = max(0, min(pct_done, 100))
                alert_level = "HOLDING"
                alert_color = "#c9924a"
                alert_bg    = "#1a1a0a"
                alert_bdr   = "#c9924a44"
                alert_icon  = "⏳"
                alert_title = f"HOLDING — watching for {next_label} at ${next_target}"
                alert_msg   = (f"Price <b>${mon_price:.{dp_m}f}</b> · "
                               f"<b>{pct_done:.0f}%</b> of the way to {next_label} (${next_target}) · "
                               f"Stop at ${stop} · Current P&L: "
                               f"<b style='color:{pnl_clr}'>{'+$' if pnl_now>=0 else '-$'}{abs(pnl_now):,.2f}</b>")
                alert_action = f"Progress bar: {pct_done:.0f}% to {next_label}"

            html(f"""
<div style='background:{alert_bg};border:2px solid {alert_bdr};border-radius:12px;
            padding:14px 18px;margin-bottom:8px'>
<div style='display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:8px'>
  <div>
    <span style='font-size:1.3rem;font-weight:800;color:{alert_color}'>{alert_icon} {_s["ticker"]}</span>
    <span style='font-size:0.75rem;color:#5a6080;margin-left:8px'>{shares_held} shares held · entry ${entry}</span>
    <div style='font-size:0.85rem;font-weight:700;color:{alert_color};margin-top:4px'>{alert_title}</div>
    <div style='font-size:0.8rem;color:#a8aece;margin-top:3px'>{alert_msg}</div>
  </div>
  <div style='text-align:right'>
    <div style='font-size:1.4rem;font-weight:700;color:{pnl_clr}'>{"+$" if pnl_now>=0 else "-$"}{abs(pnl_now):,.2f}</div>
    <div style='font-size:0.8rem;color:{pnl_clr}'>{pnl_pct:+.2f}%</div>
    <div style='font-size:0.75rem;color:#5a6080'>live: ${mon_price:.{dp_m}f}</div>
  </div>
</div>

<!-- ── Intuitive Level Progress Bar ── -->
<div style='margin-top:14px'>
  <div style='font-size:0.65rem;color:#5a6080;text-transform:uppercase;letter-spacing:1px;margin-bottom:6px'>
    Price Journey — Stop → Entry → T1 → T2 → T3
  </div>
  <!-- Zone labels -->
  <div style='display:flex;font-size:0.62rem;color:#5a6080;margin-bottom:4px'>
    <div style='flex:1;text-align:left'>🔴 DANGER</div>
    <div style='flex:1;text-align:center'>🟡 ENTRY</div>
    <div style='flex:1;text-align:center'>🟢 PROFIT</div>
    <div style='flex:1;text-align:right'>🚀 MAX</div>
  </div>
  <!-- Track -->
  <div style='position:relative;height:22px;background:#161929;border-radius:11px;overflow:hidden;border:1px solid #2a2f4a'>
    <!-- Gradient fill up to current price -->
    <div style='position:absolute;left:0;top:0;height:100%;border-radius:11px;
      width:{min(max((mon_price - stop) / max(t3 - stop, 0.0001) * 100, 0), 100):.1f}%;
      background:linear-gradient(90deg,
        #e05c5c 0%,
        #c9924a {min(max((entry - stop) / max(t3 - stop, 0.0001) * 100, 5), 30):.1f}%,
        #4caf82 {min(max((t1 - stop) / max(t3 - stop, 0.0001) * 100, 35), 65):.1f}%,
        #69f0ae {min(max((t2 - stop) / max(t3 - stop, 0.0001) * 100, 60), 85):.1f}%,
        #b9f6ca 100%)'></div>
    <!-- STOP marker -->
    <div style='position:absolute;left:1%;top:0;height:100%;width:2px;background:#ff525288'></div>
    <!-- Entry marker -->
    <div style='position:absolute;left:{min(max((entry - stop) / max(t3 - stop, 0.0001) * 100, 1), 99):.1f}%;
      top:0;height:100%;width:2px;background:#ffffffaa'
      title='Entry ${entry}'></div>
    <!-- T1 marker -->
    <div style='position:absolute;left:{min(max((t1 - stop) / max(t3 - stop, 0.0001) * 100, 1), 99):.1f}%;
      top:0;height:100%;width:2px;background:#00e67688'></div>
    <!-- T2 marker -->
    <div style='position:absolute;left:{min(max((t2 - stop) / max(t3 - stop, 0.0001) * 100, 1), 99):.1f}%;
      top:0;height:100%;width:2px;background:#69f0ae88'></div>
    <!-- Current price dot -->
    <div style='position:absolute;
      left:calc({min(max((mon_price - stop) / max(t3 - stop, 0.0001) * 100, 2), 97):.1f}% - 9px);
      top:3px;width:16px;height:16px;border-radius:50%;
      background:#ffffff;border:2px solid {alert_color};
      box-shadow:0 0 8px {alert_color}'></div>
  </div>
  <!-- Price labels under bar -->
  <div style='display:flex;justify-content:space-between;font-size:0.65rem;margin-top:4px;color:#5a6080'>
    <span style='color:#ff5252'>STOP<br>${stop}</span>
    <span>Entry<br>${entry}</span>
    <span style='color:#00e676'>T1<br>${t1}</span>
    <span style='color:#69f0ae'>T2<br>${t2}</span>
    <span style='color:#b9f6ca'>T3<br>${t3}</span>
  </div>
</div>
</div>""")

            # Toast-style alert for critical levels
            if alert_level == "STOP":
                st.error(f"🚨 **{_s['ticker']} STOP HIT at ${mon_price:.{dp_m}f}** — Exit all {shares_held} shares NOW!")
            elif alert_level in ("T1", "T2", "T3"):
                st.success(f"🎯 **{_s['ticker']} {alert_level} REACHED at ${mon_price:.{dp_m}f}** — Take action below!")

            # ── P&L Summary for this trade ─────────────────────────────────────
            cash_locked  = (_s.get("cash_from_t1", 0) + _s.get("cash_from_t2", 0) +
                            _s.get("cash_from_t3", 0) + _s.get("cash_from_stop", 0))
            current_val  = round(mon_price * shares_held, 2)
            total_now    = round(cash_locked + current_val, 2)
            total_pnl_m  = round(total_now - _s["actual_invest"], 2)
            total_pct_m  = round(total_pnl_m / _s["actual_invest"] * 100, 2) if _s["actual_invest"] else 0
            tpnl_clr     = "#4caf82" if total_pnl_m >= 0 else "#e05c5c"

            html(f"""
<div style='background:#1e2235;border-radius:10px;padding:13px 16px;margin-bottom:8px;
            border:1px solid #2a2f4a'>
<div style='font-size:0.68rem;color:#5a6080;text-transform:uppercase;
            letter-spacing:1px;margin-bottom:10px'>💼 {_s["ticker"]} — Investment & Earnings</div>
<div style='display:flex;gap:0;flex-wrap:wrap;'>
  <div style='flex:1;min-width:120px;padding:8px 14px;border-right:1px solid #2a2f4a'>
    <div style='font-size:0.68rem;color:#5a6080;margin-bottom:3px'>INVESTED</div>
    <div style='font-size:1.1rem;font-weight:700;color:#cdd2ee'>${_s["actual_invest"]:,.2f}</div>
    <div style='font-size:0.72rem;color:#5a6080'>{_s["shares"]} shares @ ${entry}</div>
  </div>
  <div style='flex:1;min-width:120px;padding:8px 14px;border-right:1px solid #2a2f4a'>
    <div style='font-size:0.68rem;color:#5a6080;margin-bottom:3px'>HOLDING NOW</div>
    <div style='font-size:1.1rem;font-weight:700;color:#cdd2ee'>${current_val:,.2f}</div>
    <div style='font-size:0.72rem;color:#5a6080'>{shares_held} shares @ ${mon_price:.{dp_m}f}</div>
  </div>
  <div style='flex:1;min-width:120px;padding:8px 14px;border-right:1px solid #2a2f4a'>
    <div style='font-size:0.68rem;color:#5a6080;margin-bottom:3px'>LOCKED IN (SOLD)</div>
    <div style='font-size:1.1rem;font-weight:700;color:#4caf82'>${cash_locked:,.2f}</div>
    <div style='font-size:0.72rem;color:#5a6080'>cash already secured</div>
  </div>
  <div style='flex:1;min-width:120px;padding:8px 14px'>
    <div style='font-size:0.68rem;color:#5a6080;margin-bottom:3px'>TOTAL P&L</div>
    <div style='font-size:1.3rem;font-weight:800;color:{tpnl_clr}'>
      {"+$" if total_pnl_m>=0 else "-$"}{abs(total_pnl_m):,.2f}
    </div>
    <div style='font-size:0.78rem;color:{tpnl_clr}'>{total_pct_m:+.2f}% return</div>
  </div>
</div>
</div>""")

            # ── Highlighted sell buttons ───────────────────────────────────────
            # Inject CSS to pulse/highlight the relevant button
            t1_hit   = mon_price >= t1 and _s.get("shares_sold_t1", 0) == 0 and shares_held > 0
            t2_hit   = mon_price >= t2 and _s.get("shares_sold_t2", 0) == 0 and shares_held > 0
            t3_hit   = mon_price >= t3 and _s.get("shares_sold_t3", 0) == 0 and shares_held > 0
            stop_hit_now = mon_price <= stop and shares_held > 0

            tid = trade_id_m = _s["trade_id"]
            st.markdown(f"""
<style>
div[data-testid="stButton"] button[kind="secondary"] {{transition: all 0.2s;}}
#btn_t1_{tid} button  {{ {"background:#0a2010!important;color:#00e676!important;border:2px solid #00e676!important;font-weight:800!important;animation:pulse-green 1s infinite;" if t1_hit and not t2_hit and not t3_hit else ""} }}
#btn_t2_{tid} button  {{ {"background:#0a2010!important;color:#69f0ae!important;border:2px solid #69f0ae!important;font-weight:800!important;animation:pulse-green 1s infinite;" if t2_hit else ""} }}
#btn_t3_{tid} button  {{ {"background:#0a2010!important;color:#b9f6ca!important;border:2px solid #b9f6ca!important;font-weight:800!important;animation:pulse-green 1s infinite;" if t3_hit else ""} }}
#btn_stop_{tid} button {{ {"background:#2a0a0a!important;color:#ff5252!important;border:2px solid #ff5252!important;font-weight:800!important;animation:pulse-red 0.6s infinite;" if stop_hit_now else ""} }}
@keyframes pulse-green {{0%{{box-shadow:0 0 0 0 #00e67655}}70%{{box-shadow:0 0 0 8px #00e67600}}100%{{box-shadow:0 0 0 0 #00e67600}}}}
@keyframes pulse-red   {{0%{{box-shadow:0 0 0 0 #ff525255}}70%{{box-shadow:0 0 0 8px #ff525200}}100%{{box-shadow:0 0 0 0 #ff525200}}}}
</style>""", unsafe_allow_html=True)

            half_m = max(shares_held // 2, 1)
            mb1, mb2, mb3, mb4 = st.columns(4)

            with mb1:
                t1_done = _s.get("shares_sold_t1", 0) > 0
                label_t1 = ("✅ T1 Sold" if t1_done
                            else ("🎯 SELL 50% — T1 HIT!" if t1_hit and not t2_hit and not t3_hit
                            else f"Sell 50% at T1\n{half_m} sh @ ${t1}"))
                st.markdown(f'<div id="btn_t1_{tid}">', unsafe_allow_html=True)
                if st.button(label_t1, key=f"mon_t1_{tid}",
                             disabled=(shares_held == 0 or t1_done)):
                    if mon_price < t1:
                        st.warning(f"⚠️ Price ${mon_price:.{dp_m}f} hasn't reached T1 ${t1} yet. Wait for the target.")
                    else:
                        sp = max(mon_price, t1)
                        cash = round(half_m * sp, 2)
                        _s["shares_held"]   -= half_m
                        _s["shares_sold_t1"] = half_m
                        _s["cash_from_t1"]   = cash
                        _l.append({"action": "SELL T1", "price": sp, "shares": half_m,
                                   "value": cash,
                                   "note": f"Sold {half_m} shares @ ${sp:.{dp_m}f} → +${cash:,.2f}"})
                        save_sim_trade(_s, _l)
                        st.rerun()
                st.markdown('</div>', unsafe_allow_html=True)

            with mb2:
                t2_done = _s.get("shares_sold_t2", 0) > 0
                label_t2 = ("✅ T2 Sold" if t2_done
                            else ("🎯 SELL REST — T2 HIT!" if t2_hit
                            else f"Sell rest at T2\n{shares_held} sh @ ${t2}"))
                st.markdown(f'<div id="btn_t2_{tid}">', unsafe_allow_html=True)
                if st.button(label_t2, key=f"mon_t2_{tid}",
                             disabled=(shares_held == 0 or t2_done)):
                    if mon_price < t2:
                        st.warning(f"⚠️ Price ${mon_price:.{dp_m}f} hasn't reached T2 ${t2} yet. Wait for the target.")
                    else:
                        sp = max(mon_price, t2)
                        cash = round(shares_held * sp, 2)
                        _s["shares_sold_t2"] = shares_held
                        _s["cash_from_t2"]  += cash
                        _s["shares_held"]    = 0
                        _s["status"]         = "CLOSED"
                        _l.append({"action": "SELL T2", "price": sp, "shares": shares_held,
                                   "value": cash,
                                   "note": f"Sold {shares_held} shares @ ${sp:.{dp_m}f} → +${cash:,.2f}"})
                        save_sim_trade(_s, _l)
                        st.rerun()
                st.markdown('</div>', unsafe_allow_html=True)

            with mb3:
                t3_done = _s.get("shares_sold_t3", 0) > 0
                label_t3 = ("✅ T3 Sold" if t3_done
                            else ("🚀 SELL ALL — T3 HIT!" if t3_hit
                            else f"Sell all T3 🚀\n{shares_held} sh @ ${t3}"))
                st.markdown(f'<div id="btn_t3_{tid}">', unsafe_allow_html=True)
                if st.button(label_t3, key=f"mon_t3_{tid}",
                             disabled=(shares_held == 0 or t3_done)):
                    if mon_price < t3:
                        st.warning(f"⚠️ Price ${mon_price:.{dp_m}f} hasn't reached T3 ${t3} yet. Wait for the target.")
                    else:
                        sp = max(mon_price, t3)
                        cash = round(shares_held * sp, 2)
                        _s["shares_sold_t3"] = shares_held
                        _s["cash_from_t3"]  += cash
                        _s["shares_held"]    = 0
                        _s["status"]         = "CLOSED"
                        _l.append({"action": "SELL T3 🚀", "price": sp, "shares": shares_held,
                                   "value": cash,
                                   "note": f"Sold {shares_held} shares @ ${sp:.{dp_m}f} → +${cash:,.2f}"})
                        save_sim_trade(_s, _l)
                        st.rerun()
                st.markdown('</div>', unsafe_allow_html=True)

            with mb4:
                label_stop = ("🚨 EXIT NOW — STOP HIT!" if stop_hit_now
                              else f"🔴 Stop Loss\n{shares_held} sh @ ${stop}")
                st.markdown(f'<div id="btn_stop_{tid}">', unsafe_allow_html=True)
                if st.button(label_stop, key=f"mon_stop_{tid}",
                             disabled=(shares_held == 0)):
                    sp = min(mon_price, stop)
                    cash = round(shares_held * sp, 2)
                    _s["cash_from_stop"] = cash
                    _s["stop_hit"]       = True
                    _s["shares_held"]    = 0
                    _s["status"]         = "CLOSED"
                    _l.append({"action": "STOP LOSS", "price": sp, "shares": shares_held,
                               "value": cash,
                               "note": f"Stop hit — sold @ ${sp:.{dp_m}f} → ${cash:,.2f}"})
                    save_sim_trade(_s, _l)
                    st.rerun()
                st.markdown('</div>', unsafe_allow_html=True)

            # ── Custom sell inline ─────────────────────────────────────────────
            with st.expander(f"💸 Custom Sell — {_s['ticker']}"):
                cc1, cc2, cc3 = st.columns([1.2, 1.2, 1.6])
                with cc1:
                    cshares = st.number_input("Shares", min_value=1,
                                              max_value=max(shares_held, 1),
                                              value=max(shares_held, 1), step=1,
                                              key=f"mon_csh_{trade_id_m}",
                                              disabled=(shares_held == 0))
                with cc2:
                    cprice = st.number_input("Price ($)", min_value=0.0001,
                                             value=float(round(mon_price, dp_m)),
                                             step=float(10 ** -dp_m),
                                             format=f"%.{dp_m}f",
                                             key=f"mon_cpr_{trade_id_m}",
                                             disabled=(shares_held == 0))
                with cc3:
                    st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
                    do_csell = st.button("Sell at Custom Price",
                                        key=f"mon_csell_{trade_id_m}",
                                        disabled=(shares_held == 0))

                if shares_held > 0:
                    c_cash   = round(cshares * cprice, 2)
                    c_cost   = round(cshares * entry, 2)
                    c_pnl    = round(c_cash - c_cost, 2)
                    c_pct    = round(c_pnl / c_cost * 100, 2) if c_cost else 0
                    c_clr    = "#4caf82" if c_pnl >= 0 else "#e05c5c"
                    html(f"""
<div style='background:{"#132010" if c_pnl>=0 else "#241818"};border-radius:8px;
            padding:10px 14px;margin-top:6px;display:flex;gap:20px;flex-wrap:wrap;font-size:0.83rem'>
  <div><span style='color:#5a6080'>You receive</span>
       <div style='color:#cdd2ee;font-weight:700'>${c_cash:,.2f}</div></div>
  <div><span style='color:#5a6080'>Cost of shares</span>
       <div style='color:#cdd2ee;font-weight:700'>-${c_cost:,.2f}</div></div>
  <div><span style='color:#5a6080'>Gain / Loss</span>
       <div style='color:{c_clr};font-weight:800;font-size:1rem'>
         {"+$" if c_pnl>=0 else "-$"}{abs(c_pnl):,.2f} ({c_pct:+.2f}%)</div></div>
  <div><span style='color:#5a6080'>Remaining shares</span>
       <div style='color:#cdd2ee;font-weight:700'>{shares_held - cshares}</div></div>
</div>""")

                if do_csell and shares_held > 0:
                    c_cash_f = round(cshares * cprice, 2)
                    _s["shares_held"]   -= cshares
                    _s["cash_from_t2"] += c_cash_f
                    if _s["shares_held"] == 0:
                        _s["status"] = "CLOSED"
                    _l.append({"action": "CUSTOM SELL", "price": cprice,
                               "shares": cshares, "value": c_cash_f,
                               "note": (f"Sold {cshares} shares @ ${cprice:.{dp_m}f} → "
                                        f"+${c_cash_f:,.2f} · {_s['shares_held']} remaining")})
                    save_sim_trade(_s, _l)
                    st.rerun()

            st.markdown("---")

    st.markdown("---")

    # ── Auto-appear: READY stocks from Day Trade scan ─────────────────────────
    if "dt_results" in st.session_state:
        _sim_scored   = st.session_state["dt_results"]
        _sim_conf     = load_confidence_scores()
        _sim_ready    = []
        for _, _sr in _sim_scored.iterrows():
            _ev = evaluate_stock_live(_sr.to_dict(), _sim_conf)
            if _ev["tier"] == "READY":
                _sim_ready.append(_ev)

        if _sim_ready:
            html(f"""
<div style='background:#0a1a10;border:2px solid #4caf82;border-radius:12px;
            padding:14px 18px;margin-bottom:14px'>
  <div style='display:flex;align-items:center;gap:10px;margin-bottom:10px'>
    <span style='width:11px;height:11px;border-radius:50%;background:#4caf82;
                 flex-shrink:0;animation:dt-pulse 1.5s infinite;display:inline-block'></span>
    <span style='font-size:0.95rem;font-weight:800;color:#4caf82'>
      {len(_sim_ready)} Stock{'s' if len(_sim_ready)!=1 else ''} READY TO BUY — click to load into simulator
    </span>
  </div>
  <div style='font-size:0.78rem;color:#5a7a5a;margin-bottom:12px'>
    These stocks have a confirmed 5-min entry candle right now.
    Click any button to instantly load it with your investment amount.
  </div>
</div>""")
            _rb_cols = st.columns(min(len(_sim_ready), 4))
            for _ri, _rr in enumerate(_sim_ready):
                _rlvl  = _rr["levels"]
                _rconf = _rr.get("conf_score")
                _rclr  = "#4caf82" if (_rconf or 0) >= 70 else ("#c9924a" if (_rconf or 0) >= 45 else "#e05c5c")
                with _rb_cols[_ri % len(_rb_cols)]:
                    html(f"""
<div style='background:#1e2235;border:1px solid #4caf8244;border-radius:10px;
            padding:10px 12px;margin-bottom:8px;text-align:center'>
  <div style='font-size:1.2rem;font-weight:800;color:#cdd2ee'>{_rr['Ticker']}</div>
  <div style='font-size:0.8rem;color:#4caf82;font-weight:600'>${_rr['Price']}</div>
  <div style='font-size:0.7rem;color:#5a6080;margin:3px 0'>
    Entry ${_rlvl['entry']} · T1 ${_rlvl['t1']}
  </div>
  <div style='font-size:0.7rem;color:{_rclr}'>
    🤖 AI: {_rconf if _rconf is not None else '—'}/100
  </div>
</div>""")
                    if st.button(f"📥 Load {_rr['Ticker']}", key=f"sim_autoload_{_rr['Ticker']}",
                                 use_container_width=True):
                        st.session_state["_pending_sim_ticker"] = _rr["Ticker"]
                        st.session_state.pop("sim_state", None)
                        st.session_state.pop("sim_log",   None)
                        st.rerun()
        else:
            st.info("No READY stocks from the Day Trade scan right now. "
                    "Run ⚡ Scan first, then READY stocks will appear here automatically.")
    else:
        st.info("Run ⚡ Day Trade Scan first — READY stocks will appear here for one-click loading.")

    # ── Input panel ────────────────────────────────────────────────────────────
    # If a READY button was clicked, pre-fill the ticker before the widget renders
    _pending = st.session_state.pop("_pending_sim_ticker", None)
    if _pending:
        st.session_state["sim_ticker"] = _pending

    sim_c1, sim_c2, sim_c3 = st.columns([2, 1.5, 1])
    with sim_c1:
        sim_ticker = st.text_input("Stock Ticker", placeholder="e.g. GPUS, HUBC, AAPL",
                                   key="sim_ticker").upper().strip()
    with sim_c2:
        sim_invest = st.number_input("Investment Amount ($)", min_value=10.0, max_value=100000.0,
                                     value=500.0, step=50.0, key="sim_invest")
    with sim_c3:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        sim_load = st.button("📡 Load Stock", key="sim_load")

    if sim_load and sim_ticker:
        st.session_state.pop("sim_state", None)
        st.session_state.pop("sim_log",   None)

    # ── Auto-restore IN_TRADE state from disk on fresh page load ──────────────
    # Auto-restore only if not just cleared (guard: confirm_clear not set)
    if ("sim_state" not in st.session_state and not sim_ticker
            and not st.session_state.get("sim_confirm_clear")
            and not st.session_state.get("_sim_just_cleared")):
        _in_trades = [t for t in list_sim_trades() if t["status"] == "IN_TRADE"]
        if _in_trades:
            _restore_s, _restore_l = load_sim_trade(_in_trades[0]["trade_id"])
            if _restore_s:
                st.session_state["sim_state"]           = _restore_s
                st.session_state["sim_log"]             = _restore_l or []
                st.session_state["_pending_sim_ticker"] = _restore_s["ticker"]
                st.rerun()
    # Clear the just-cleared guard after one run
    st.session_state.pop("_sim_just_cleared", None)

    # ── Fetch & initialise ─────────────────────────────────────────────────────
    # Also trigger load if sim_ticker was set programmatically via auto-load button
    _auto_triggered = sim_ticker and "sim_state" not in st.session_state
    if sim_ticker and (sim_load or "sim_state" in st.session_state or _auto_triggered):
        # Load or initialise sim state
        if "sim_state" not in st.session_state or sim_load:
            with st.spinner(f"Fetching live data for {sim_ticker}..."):
                try:
                    _df = yf.download(sim_ticker, period="5d", interval="1d",
                                      auto_adjust=True, progress=False)
                    if isinstance(_df.columns, pd.MultiIndex):
                        _df.columns = _df.columns.get_level_values(0)
                    _df = _df.dropna()

                    if len(_df) < 2:
                        st.error(f"Could not fetch data for **{sim_ticker}**. Check the ticker.")
                        st.stop()

                    sim_price    = float(_df["Close"].iloc[-1])
                    sim_prev     = float(_df["Close"].iloc[-2])
                    sim_high     = float(_df["High"].iloc[-1])
                    sim_low      = float(_df["Low"].iloc[-1])
                    sim_open     = float(_df["Open"].iloc[-1])
                    dp           = 4 if sim_price < 5 else 2

                    # Fetch near-real-time price via fast_info (matches Robinhood)
                    live_now = get_live_price(sim_ticker)
                    if live_now <= 0:
                        live_now = sim_price

                    # Calculate levels: entry based on live price, ATR from daily range
                    day_atr  = sim_high - sim_low
                    # If candle already confirmed (loaded from READY panel), use live
                    # price as entry — no buffer needed, signal is already active.
                    # Otherwise add 0.2% buffer so entry is a slight breakout above now.
                    _candle_check = check_5min_candle_confirmation(sim_ticker, live_now)
                    _already_confirmed = _candle_check.get("status") == "confirmed"
                    entry    = round(live_now, dp) if _already_confirmed else round(live_now * 1.002, dp)
                    t1       = round(entry + day_atr * 0.8,  dp)
                    t2       = round(entry + day_atr * 1.6,  dp)
                    t3       = round(entry + day_atr * 2.5,  dp)
                    stop     = round(max(sim_low * 0.985, entry - day_atr * 0.55), dp)
                    risk     = abs(entry - stop)
                    rr       = round(abs(t1 - entry) / risk, 1) if risk > 0 else 0

                    shares   = int(sim_invest / entry)
                    actual_invest = round(shares * entry, 2)

                    def pct_from_entry(t):
                        return round(abs(t - entry) / entry * 100, 1) if entry else 0

                    st.session_state["sim_state"] = {
                        "trade_id":      f"{sim_ticker}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                        "ticker":        sim_ticker,
                        "invest":        sim_invest,
                        "price":         live_now,
                        "entry":         entry,
                        "t1": t1, "t2": t2, "t3": t3,
                        "stop":          stop,
                        "shares":        shares,
                        "actual_invest": actual_invest,
                        "dp":            dp,
                        "rr":            rr,
                        "t1_pct":        pct_from_entry(t1),
                        "t2_pct":        pct_from_entry(t2),
                        "t3_pct":        pct_from_entry(t3),
                        "stop_pct":      pct_from_entry(stop),
                        "status":        "WAITING",
                        "shares_held":   shares,
                        "shares_sold_t1": 0,
                        "shares_sold_t2": 0,
                        "shares_sold_t3": 0,
                        "cash_from_t1":   0.0,
                        "cash_from_t2":   0.0,
                        "cash_from_t3":   0.0,
                        "cash_from_stop": 0.0,
                        "stop_hit":       False,
                    }
                    st.session_state["sim_log"] = []

                except Exception as e:
                    st.error(f"Error fetching {sim_ticker}: {e}")
                    st.stop()

        s   = st.session_state["sim_state"]
        log = st.session_state.get("sim_log", [])
        dp  = s["dp"]

        # ── Live price refresh — fast_info matches Robinhood ──────────────────
        live_price = get_live_price(s["ticker"])
        if live_price <= 0:
            live_price = s["price"]

        price_chg_pct = round((live_price - s["price"]) / s["price"] * 100, 2) if s["price"] else 0
        price_color   = "#4caf82" if live_price >= s["entry"] else "#e05c5c"

        # ── Status header ──────────────────────────────────────────────────────
        status_colors = {"WAITING": "#c9924a", "IN_TRADE": "#4caf82", "CLOSED": "#8892c8"}
        status_labels = {"WAITING": "⏳ Waiting for Entry Signal",
                         "IN_TRADE": "🟢 Trade Active",
                         "CLOSED": "🏁 Trade Closed"}
        s_clr = status_colors.get(s["status"], "#cdd2ee")
        s_lbl = status_labels.get(s["status"], s["status"])

        html(f"""
<div style='background:#1e2235;border-radius:12px;padding:16px 20px;margin-bottom:14px;
            border-left:4px solid {s_clr}'>
<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px'>
<div>
  <span style='font-size:1.4rem;font-weight:800;color:#cdd2ee'>{s['ticker']}</span>
  <span style='font-size:0.9rem;color:#5a6080;margin-left:8px'>Trade Simulator</span>
  <div style='margin-top:5px'>
    <span style='font-size:1.1rem;font-weight:700;color:{s_clr}'>{s_lbl}</span>
  </div>
</div>
<div style='text-align:right'>
  <div style='font-size:1.6rem;font-weight:700;color:{price_color}'>${live_price:.{dp}f}</div>
  <div style='font-size:0.82rem;color:{"#4caf82" if price_chg_pct>=0 else "#e05c5c"}'>{price_chg_pct:+.2f}% today</div>
  <div style='font-size:0.75rem;color:#5a6080;margin-top:2px'>Refreshes on each interaction</div>
</div>
</div>
</div>""")

        # ── Level overview ─────────────────────────────────────────────────────
        html(f"""
<div style='background:#161929;border:1px solid #2a2f4a;border-radius:9px;
            padding:12px 14px;margin-bottom:14px'>
<div style='font-size:0.68rem;color:#5a6080;text-transform:uppercase;
            letter-spacing:1px;margin-bottom:10px'>📐 Your Trade Levels for {s['ticker']}</div>
<div style='display:flex;gap:12px;flex-wrap:wrap'>
<div style='text-align:center;min-width:80px'>
  <div style='font-size:0.62rem;color:#5a6080;text-transform:uppercase'>Stop</div>
  <div style='font-size:1rem;font-weight:700;color:#ff5252'>${s['stop']}</div>
  <div style='font-size:0.68rem;color:#e05c5c'>-{s['stop_pct']}%</div>
</div>
<div style='text-align:center;min-width:80px'>
  <div style='font-size:0.62rem;color:#5a6080;text-transform:uppercase'>Entry</div>
  <div style='font-size:1rem;font-weight:700;color:#c5cae9'>${s['entry']}</div>
  <div style='font-size:0.68rem;color:#7986cb'>trigger</div>
</div>
<div style='text-align:center;min-width:80px;background:#1a2e1a;border-radius:7px;padding:4px 8px'>
  <div style='font-size:0.62rem;color:#5a6080;text-transform:uppercase'>Now 🔵</div>
  <div style='font-size:1rem;font-weight:700;color:{price_color}'>${live_price:.{dp}f}</div>
  <div style='font-size:0.68rem;color:#7986cb'>{price_chg_pct:+.2f}%</div>
</div>
<div style='text-align:center;min-width:80px'>
  <div style='font-size:0.62rem;color:#5a6080;text-transform:uppercase'>T1</div>
  <div style='font-size:1rem;font-weight:700;color:#00e676'>${s['t1']}</div>
  <div style='font-size:0.68rem;color:#4caf82'>+{s['t1_pct']}%</div>
</div>
<div style='text-align:center;min-width:80px'>
  <div style='font-size:0.62rem;color:#5a6080;text-transform:uppercase'>T2</div>
  <div style='font-size:1rem;font-weight:700;color:#69f0ae'>${s['t2']}</div>
  <div style='font-size:0.68rem;color:#4caf82'>+{s['t2_pct']}%</div>
</div>
<div style='text-align:center;min-width:80px'>
  <div style='font-size:0.62rem;color:#5a6080;text-transform:uppercase'>T3 🚀</div>
  <div style='font-size:1rem;font-weight:700;color:#b9f6ca'>${s['t3']}</div>
  <div style='font-size:0.68rem;color:#4caf82'>+{s['t3_pct']}%</div>
</div>
<div style='text-align:center;min-width:80px'>
  <div style='font-size:0.62rem;color:#5a6080;text-transform:uppercase'>R/R</div>
  <div style='font-size:1rem;font-weight:700;color:#8892c8'>1:{s['rr']}</div>
  <div style='font-size:0.68rem;color:#5a6080'>ratio</div>
</div>
</div>
</div>""")

        # ── Interactive Price Chart (styled like Google/Yahoo Finance) ──────────
        # Period selector stored in session state
        _period_key = f"sim_chart_period_{s['ticker']}"
        if _period_key not in st.session_state:
            st.session_state[_period_key] = "1D"

        _periods = ["1D", "1W", "1M", "3M", "YTD", "1Y", "5Y", "MAX"]
        _p_cols  = st.columns(len(_periods) + 1)
        for _i, _p in enumerate(_periods):
            with _p_cols[_i]:
                _active = st.session_state[_period_key] == _p
                if st.button(
                    _p,
                    key=f"sim_period_{s['ticker']}_{_p}",
                    type="primary" if _active else "secondary",
                ):
                    st.session_state[_period_key] = _p
                    st.rerun()

        _selected_period = st.session_state[_period_key]

        # Map period to yfinance params
        _period_map = {
            "1D":  ("1d",  "5m"),
            "1W":  ("5d",  "30m"),
            "1M":  ("1mo", "1d"),
            "3M":  ("3mo", "1d"),
            "YTD": ("ytd", "1d"),
            "1Y":  ("1y",  "1d"),
            "5Y":  ("5y",  "1wk"),
            "MAX": ("max", "1mo"),
        }
        _yf_period, _yf_interval = _period_map[_selected_period]

        @st.cache_data(ttl=60)
        def _fetch_chart_data(ticker, period, interval):
            try:
                df = yf.download(ticker, period=period, interval=interval,
                                 auto_adjust=True, progress=False)
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                return df.dropna().reset_index()
            except Exception:
                return pd.DataFrame()

        _chart_df = _fetch_chart_data(s["ticker"], _yf_period, _yf_interval)

        if not _chart_df.empty and "Close" in _chart_df.columns:
            _tcol = "Datetime" if "Datetime" in _chart_df.columns else _chart_df.columns[0]
            _xs   = _chart_df[_tcol].tolist()
            _ys   = _chart_df["Close"].tolist()
            _open = _ys[0] if _ys else 0
            _last = _ys[-1] if _ys else 0
            _is_up = _last >= _open

            # Colours matching the screenshot (orange/red gradient line)
            _line_clr   = "#e8622a" if not _is_up else "#4caf82"
            _fill_clr   = "rgba(232,98,42,0.08)" if not _is_up else "rgba(76,175,130,0.08)"
            _dot_clr    = _line_clr

            # Dotted horizontal "high" reference line (like the dotted line in screenshot)
            _high = max(_ys)

            fig_sim = go.Figure()

            # Fill area
            fig_sim.add_trace(go.Scatter(
                x=_xs, y=_ys,
                mode="lines",
                fill="tozeroy",
                fillcolor=_fill_clr,
                line=dict(color=_line_clr, width=2.5, shape="spline", smoothing=0.3),
                name="Price",
                hovertemplate="<b>%{x}</b><br><b style='font-size:14px'>$%{y:.4f}</b><extra></extra>",
            ))

            # Invisible scatter for the crosshair dot (Plotly shows it on hover)
            fig_sim.add_trace(go.Scatter(
                x=_xs, y=_ys,
                mode="markers",
                marker=dict(
                    color=_dot_clr,
                    size=10,
                    line=dict(color="#ffffff", width=2),
                    opacity=0,   # hidden until hover
                ),
                hoverinfo="skip",
                showlegend=False,
            ))

            # Dotted high reference line
            fig_sim.add_hline(
                y=_high,
                line=dict(color="rgba(136,136,136,0.27)", width=1, dash="dot"),
            )

            # Level lines — only on 1D view
            if _selected_period == "1D":
                for _lvl, _lbl, _clr, _dash in [
                    (s["entry"], f"Entry ${s['entry']}", "#c5cae9", "dash"),
                    (s["stop"],  f"Stop ${s['stop']}",  "#ff5252",  "dash"),
                    (s["t1"],    f"T1 ${s['t1']}",      "#00e676",  "dot"),
                    (s["t2"],    f"T2 ${s['t2']}",      "#69f0ae",  "dot"),
                    (s["t3"],    f"T3 ${s['t3']}",      "#b9f6ca",  "dot"),
                ]:
                    fig_sim.add_hline(
                        y=_lvl,
                        line=dict(color=_clr, width=1.2, dash=_dash),
                        annotation_text=_lbl,
                        annotation_font_color=_clr,
                        annotation_font_size=10,
                        annotation_position="right",
                    )

                # Buy/sell event markers from trade log
                _log_ev = st.session_state.get("sim_log", [])
                for _ev in _log_ev:
                    _ec = "#4caf82" if "BUY" in _ev["action"] else "#e05c5c"
                    _es = "triangle-up" if "BUY" in _ev["action"] else "triangle-down"
                    fig_sim.add_trace(go.Scatter(
                        x=[_xs[-1]], y=[_ev["price"]],
                        mode="markers+text",
                        marker=dict(symbol=_es, size=14, color=_ec,
                                    line=dict(color="#fff", width=1.5)),
                        text=[_ev["action"]], textposition="top center",
                        textfont=dict(color=_ec, size=9),
                        hovertemplate=f"<b>{_ev['action']}</b><br>${_ev['price']}<extra></extra>",
                        showlegend=False,
                    ))

            _tick_fmt = "%H:%M" if _selected_period == "1D" else (
                        "%b %d" if _selected_period in ("1W","1M","3M","YTD") else "%b %Y")

            fig_sim.update_layout(
                paper_bgcolor="#ffffff",
                plot_bgcolor="#ffffff",
                font=dict(color="#333333", family="Inter, sans-serif"),
                xaxis=dict(
                    gridcolor="#eeeeee",
                    tickfont=dict(color="#888888", size=11),
                    tickformat=_tick_fmt,
                    rangeslider=dict(visible=False),
                    showline=False,
                    zeroline=False,
                    showspikes=True,
                    spikecolor="#aaaaaa",
                    spikethickness=1,
                    spikedash="solid",
                    spikemode="across+toaxis",
                ),
                yaxis=dict(
                    gridcolor="#eeeeee",
                    tickfont=dict(color="#888888", size=11),
                    showline=False,
                    zeroline=False,
                    side="right",
                    showspikes=True,
                    spikecolor="#aaaaaa",
                    spikethickness=1,
                    spikedash="solid",
                    spikemode="across+toaxis",
                    tickprefix="$",
                ),
                hovermode="x unified",
                hoverlabel=dict(
                    bgcolor="#ffffff",
                    bordercolor="#dddddd",
                    font=dict(color="#333333", size=13),
                    namelength=0,
                ),
                margin=dict(t=10, l=0, r=70, b=10),
                height=300,
                showlegend=False,
            )

            # Spike dot — make it visible on hover via JS trick
            fig_sim.update_traces(
                selector=dict(mode="markers"),
                marker=dict(opacity=1),
            )

            st.plotly_chart(fig_sim, use_container_width=True, config={
                "displayModeBar": False,
            })

            # Price change summary under chart
            _chg     = round(_last - _open, 4 if _last < 5 else 2)
            _chg_pct = round(_chg / _open * 100, 2) if _open else 0
            _chg_clr = _line_clr
            st.markdown(
                f"<div style='font-size:0.78rem;color:{_chg_clr};font-weight:600;margin-top:-8px'>"
                f"{'▲' if _chg>=0 else '▼'} ${abs(_chg)} ({_chg_pct:+.2f}%) "
                f"<span style='color:#888;font-weight:400'>· {_selected_period}</span></div>",
                unsafe_allow_html=True
            )
        else:
            st.caption("No chart data available — market may be closed.")

        # ── Position summary ───────────────────────────────────────────────────

        # ── Position summary ───────────────────────────────────────────────────
        html(f"""
<div style='background:#1e2235;border-radius:9px;padding:11px 14px;margin-bottom:14px;
            border:1px solid #2a2f4a'>
<div style='font-size:0.68rem;color:#5a6080;text-transform:uppercase;
            letter-spacing:1px;margin-bottom:8px'>💼 Your Position</div>
<div style='display:flex;gap:20px;flex-wrap:wrap;font-size:0.85rem'>
  <div><span style='color:#5a6080'>Investment:</span> <span style='color:#cdd2ee;font-weight:600'>${sim_invest:,.2f}</span></div>
  <div><span style='color:#5a6080'>Shares:</span> <span style='color:#cdd2ee;font-weight:600'>{s['shares']}</span></div>
  <div><span style='color:#5a6080'>Avg entry:</span> <span style='color:#cdd2ee;font-weight:600'>${s['entry']}</span></div>
  <div><span style='color:#5a6080'>Cost basis:</span> <span style='color:#cdd2ee;font-weight:600'>${s['actual_invest']:,.2f}</span></div>
  <div><span style='color:#5a6080'>Shares held:</span> <span style='color:#4caf82;font-weight:600'>{s['shares_held']}</span></div>
  <div><span style='color:#5a6080'>Max loss:</span> <span style='color:#e05c5c;font-weight:600'>-${round(s['shares'] * abs(s['entry'] - s['stop']), 2):,.2f}</span></div>
</div>
</div>""")

        # ── Action buttons ─────────────────────────────────────────────────────
        st.markdown("---")

        if s["status"] == "WAITING":
            # Check if entry is triggered
            if live_price >= s["entry"]:
                html(f"""
<div style='background:#132010;border:2px solid #4caf82;border-radius:10px;
            padding:14px 18px;margin-bottom:12px;text-align:center'>
<div style='font-size:1.1rem;font-weight:700;color:#4caf82;margin-bottom:4px'>
  🟢 ENTRY SIGNAL TRIGGERED!</div>
<div style='color:#a8aece;font-size:0.85rem'>
  Live price <b style='color:#4caf82'>${live_price:.{dp}f}</b> is above your entry level
  <b>${s['entry']}</b>.<br>Click <b>Buy Now</b> to start the trade simulation.
</div>
</div>""")
                # Flash alert for simulator entry signal — dedup + visibility aware
                components.html(f"""
<script>
(function(){{
  var doc    = window.parent.document;
  var ticker = '{s["ticker"]}';
  var simKey = 'sim_alerted_' + ticker;

  // Market hours guard: 9:30 AM – 4:00 PM ET only
  var now = new Date();
  var et  = new Date(now.toLocaleString('en-US', {{timeZone: 'America/New_York'}}));
  var dow = et.getDay();
  var totalMin = et.getHours() * 60 + et.getMinutes();
  if (dow === 0 || dow === 6 || totalMin < 9*60+30 || totalMin >= 16*60) return;

  // Dedup: only alert once per session per ticker
  if (sessionStorage.getItem(simKey)) return;
  sessionStorage.setItem(simKey, '1');

  var old = doc.getElementById('buy-flash-toast');
  if (old) old.remove();

  var tabActive = (doc.visibilityState === 'visible');

  if (tabActive) {{
    var flash = doc.createElement('div');
    flash.style.cssText = 'position:fixed;top:0;left:0;width:100%;height:100%;background:rgba(76,175,130,0.18);z-index:999998;pointer-events:none;transition:opacity 0.25s';
    doc.body.appendChild(flash);
    setTimeout(function(){{ flash.style.opacity='0'; }},250);
    setTimeout(function(){{ if(flash.parentNode) flash.remove(); }},520);
  }}

  var toast = doc.createElement('div');
  toast.id = 'buy-flash-toast';
  toast.style.cssText = 'position:fixed;top:0;left:50%;' +
    (tabActive ? 'transform:translateX(-50%)' : 'transform:translateX(-50%) translateY(-110%);opacity:0') +
    ';z-index:999999;background:linear-gradient(90deg,#0d2a18,#132010,#0d2a18);border:2px solid #4caf82;border-top:none;border-radius:0 0 14px 14px;padding:12px 28px 14px 28px;display:flex;align-items:center;gap:14px;box-shadow:0 4px 32px rgba(76,175,130,0.45);font-family:Inter,sans-serif;cursor:pointer;' +
    (tabActive ? 'animation:toast-drop 0.35s cubic-bezier(.22,1,.36,1)' : '');
  var dot = doc.createElement('span');
  dot.style.cssText = 'width:13px;height:13px;border-radius:50%;background:#4caf82;flex-shrink:0;animation:dt-pulse 1s infinite';
  toast.appendChild(dot);
  var txt = doc.createElement('div');
  txt.innerHTML = '<div style="font-size:0.72rem;color:#3fa854;text-transform:uppercase;letter-spacing:1.5px;font-weight:700">🚀 BUY NOW — Simulator Entry</div>' +
    '<div style="font-size:1.05rem;font-weight:800;color:#cdd2ee;margin-top:2px">{s["ticker"]} @ ${live_price:.{dp}f}</div>' +
    '<div style="font-size:0.75rem;color:#7a82a8;margin-top:2px">Price above entry ${s["entry"]} · Click Buy Now button below</div>';
  toast.appendChild(txt);
  var closeBtn2 = doc.createElement('span');
  closeBtn2.innerText='✕'; closeBtn2.style.cssText='color:#3a3f5a;font-size:1.1rem;cursor:pointer;margin-left:8px;flex-shrink:0';
  closeBtn2.onclick=function(e){{e.stopPropagation();toast.remove();sessionStorage.removeItem(simKey);}};
  toast.appendChild(closeBtn2);
  toast.onclick=function(){{toast.remove();sessionStorage.removeItem(simKey);}};
  doc.body.appendChild(toast);

  // Show on tab visibility if it was hidden
  if (!tabActive) {{
    doc.addEventListener('visibilitychange', function _sv() {{
      if (doc.visibilityState === 'visible') {{
        var t = doc.getElementById('buy-flash-toast');
        if (t) {{ t.style.opacity='1'; t.style.animation='toast-drop 0.35s cubic-bezier(.22,1,.36,1)'; }}
        doc.removeEventListener('visibilitychange', _sv);
      }}
    }});
  }}

  if (!doc.getElementById('buy-flash-styles')) {{
    var st2=doc.createElement('style'); st2.id='buy-flash-styles';
    st2.textContent='@keyframes toast-drop{{from{{transform:translateX(-50%) translateY(-110%);opacity:0}}to{{transform:translateX(-50%) translateY(0);opacity:1}}}}@keyframes dt-pulse{{0%{{box-shadow:0 0 0 0 rgba(76,175,130,.8)}}70%{{box-shadow:0 0 0 9px rgba(76,175,130,0)}}100%{{box-shadow:0 0 0 0 rgba(76,175,130,0)}}}}';
    doc.head.appendChild(st2);
  }}
  if(window.Notification&&Notification.permission==='granted'){{
    new Notification('🚀 BUY NOW — {s["ticker"]}',{{
      body:'Entry confirmed @ ${live_price:.{dp}f}. Entry: ${s["entry"]}',
      tag:'sim-alert-{s["ticker"]}', renotify:false
    }});
  }}
}})();
</script>
""", height=0)
            else:
                gap_to_entry = round(((s['entry'] - live_price) / live_price) * 100, 2)
                html(f"""
<div style='background:#1f1a0a;border:1px solid #c9924a55;border-radius:10px;
            padding:12px 16px;margin-bottom:12px;text-align:center'>
<div style='font-size:0.92rem;font-weight:600;color:#c9924a;margin-bottom:4px'>
  ⏳ Waiting — price needs to close above ${s['entry']}</div>
<div style='color:#7a82a8;font-size:0.82rem'>
  Current price <b style='color:#cdd2ee'>${live_price:.{dp}f}</b> —
  still <b style='color:#c9924a'>{gap_to_entry}%</b> away from entry.
  Watch the 5-min candles on TradingView.
</div>
</div>""")

            # ── AI Buy Suggestion ──────────────────────────────────────────────
            # Load existing score from disk (agent may have already scored it)
            _buy_ci    = load_confidence_scores().get(s["ticker"], {})
            _buy_score = _buy_ci.get("score")
            _buy_grade = _buy_ci.get("grade", "")
            _buy_warns = _buy_ci.get("warnings", [])
            _buy_pens  = _buy_ci.get("penalties", {})
            _buy_reason= _buy_ci.get("reason", "")

            # Run fresh if no score yet
            if _buy_score is None and AGENT_AVAILABLE:
                with st.spinner("🤖 AI is analysing this trade before you buy..."):
                    try:
                        from confidence_agent import score_ticker as _score_ticker
                        _fresh = _score_ticker(s["ticker"])
                        _buy_score = _fresh.get("score")
                        _buy_grade = _fresh.get("grade", "")
                        _buy_warns = _fresh.get("warnings", [])
                        _buy_pens  = _fresh.get("penalties", {})
                        _buy_reason= _fresh.get("reason", "")
                    except Exception:
                        pass

            if _buy_score is not None:
                # Colour and verdict
                if _buy_score >= 70:
                    _adv_bg  = "#0a2010"; _adv_bdr = "#4caf82"; _adv_clr = "#4caf82"
                    _verdict = "✅ BUY LOOKS GOOD"
                    _advice  = "Conditions are favourable. Proceed if 5-min candle confirms entry."
                elif _buy_score >= 45:
                    _adv_bg  = "#1f1a0a"; _adv_bdr = "#c9924a"; _adv_clr = "#c9924a"
                    _verdict = "⚠️ PROCEED WITH CAUTION"
                    _advice  = "Mixed signals. Consider smaller position size or skip."
                else:
                    _adv_bg  = "#2a0a0a"; _adv_bdr = "#e05c5c"; _adv_clr = "#e05c5c"
                    _verdict = "🚫 AI SUGGESTS: DO NOT BUY"
                    _advice  = "Multiple risk flags detected. High probability of loss."

                _pen_total = _buy_pens.get("total", 0)
                _raw_score = _buy_ci.get("raw_score", _buy_score)
                _pen_parts = []
                for _pk, _pl in [("timing","⏰"), ("float","🔢"), ("intraday_move","📈"),
                                  ("multiday_run","🏃"), ("gap","📊"), ("volume","📉"),
                                  ("market","🌍"), ("spread","↔️")]:
                    if _buy_pens.get(_pk):
                        _pen_parts.append(f"{_pl} -{_buy_pens[_pk]}")

                _warns_html = "".join(
                    f"<div style='font-size:0.75rem;color:#a8aece;padding:3px 0;"
                    f"border-bottom:1px solid #2a2f2a'>{w}</div>"
                    for w in _buy_warns if w
                )
                _pen_html = (
                    f"<div style='font-size:0.72rem;color:#c9924a;margin-top:4px'>"
                    f"Raw {_raw_score} − {_pen_total} = <b style='color:{_adv_clr}'>{_buy_score}</b>"
                    f" &nbsp;·&nbsp; {' &nbsp; '.join(_pen_parts)}</div>"
                ) if _pen_total > 0 else ""

                html(f"""
<div style='background:{_adv_bg};border:2px solid {_adv_bdr};border-radius:12px;
            padding:16px 18px;margin-bottom:14px'>
  <div style='display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:8px'>
    <div>
      <div style='font-size:1rem;font-weight:800;color:{_adv_clr};margin-bottom:4px'>
        🤖 {_verdict}
      </div>
      <div style='font-size:0.85rem;color:#a8aece;margin-bottom:6px'>{_advice}</div>
      <div style='font-size:0.8rem;color:#7a82a8;font-style:italic'>"{_buy_reason}"</div>
      {_pen_html}
    </div>
    <div style='text-align:center;background:#16192a;border-radius:10px;padding:10px 16px;min-width:90px'>
      <div style='font-size:0.65rem;color:#5a6080;text-transform:uppercase;letter-spacing:1px'>AI Score</div>
      <div style='font-size:2rem;font-weight:900;color:{_adv_clr}'>{_buy_score}</div>
      <div style='font-size:0.72rem;color:{_adv_clr}'>{_buy_grade}</div>
    </div>
  </div>
  {f"<div style='margin-top:10px;border-top:1px solid #2a2f2a;padding-top:8px'>{_warns_html}</div>" if _buy_warns else ""}
</div>""")

            # ── Auto-sell trigger selector ─────────────────────────────────────
            st.markdown("**Set Auto-Sell Trigger (I will sell automatically when reached):**")
            _trig_opts = {
                f"T1 — ${s['t1']} (+{s['t1_pct']}%)": "T1",
                f"T2 — ${s['t2']} (+{s['t2_pct']}%)": "T2",
                f"T3 🚀 — ${s['t3']} (+{s['t3_pct']}%)": "T3",
                "No auto-sell (I will sell manually)": "MANUAL",
            }
            _trig_sel = st.radio(
                "Auto-sell at:", list(_trig_opts.keys()),
                index=0, key="sim_trigger_sel", horizontal=True,
                help="I will watch the price every 30s and auto-sell when your chosen target is hit."
            )
            _trig_val = _trig_opts[_trig_sel]

            btn_c1, btn_c2, btn_c3 = st.columns([1, 1, 2])
            with btn_c1:
                _btn_label = "🟢 Buy Now" if (_buy_score is None or _buy_score >= 45) else "⚠️ Buy Anyway (Risky)"
                _btn_type  = "primary" if (_buy_score is None or _buy_score >= 70) else "secondary"
                if st.button(_btn_label, key="sim_buy", type=_btn_type):
                    s["status"]        = "IN_TRADE"
                    s["shares_held"]   = s["shares"]
                    s["auto_trigger"]  = _trig_val   # store the chosen trigger
                    log.append({"action": "BUY", "price": live_price,
                                "shares": s["shares"],
                                "value": round(live_price * s["shares"], 2),
                                "note": f"Bought {s['shares']} shares @ ${live_price:.{dp}f} · auto-sell at {_trig_val}"})
                    st.session_state["sim_log"] = log
                    save_sim_trade(s, log)
                    st.rerun()
            with btn_c2:
                if st.button("🚫 Skip This Trade", key="sim_skip"):
                    st.session_state.pop("sim_state", None)
                    st.session_state.pop("sim_log",   None)
                    st.rerun()

        elif s["status"] == "IN_TRADE":
            # ── Auto-sell watcher (checks every 10s during market hours) ──────
            # Call unconditionally — watcher skips internally when trigger=MANUAL
            sim_auto_sell_watcher()

            _trigger = s.get("auto_trigger", "MANUAL")
            if _trigger != "MANUAL":
                _tgt_map = {"T1": s["t1"], "T2": s["t2"], "T3": s["t3"]}
                _tgt     = _tgt_map.get(_trigger, 0)
                html(f"""
<div style='background:#0a1a10;border:1px solid #4caf8233;border-radius:8px;
            padding:10px 14px;margin-bottom:10px;display:flex;align-items:center;gap:10px'>
  <span style='width:10px;height:10px;border-radius:50%;background:#4caf82;
               flex-shrink:0;animation:dt-pulse 1.5s infinite;display:inline-block'></span>
  <div style='font-size:0.82rem;color:#a8aece'>
    <b style='color:#4caf82'>🤖 Auto-Sell ACTIVE</b> — watching for
    <b style='color:#69f0ae'>{_trigger} @ ${_tgt}</b> every 10 seconds.
    I will sell automatically when the price reaches this level.
    <span style='color:#5a6080'>No action needed from you.</span>
  </div>
</div>""")

            unrealised_pnl  = round((live_price - s["entry"]) * s["shares_held"], 2)
            total_cash_out  = s["cash_from_t1"] + s["cash_from_t2"] + s["cash_from_t3"] + s["cash_from_stop"]
            remaining_value = round(live_price * s["shares_held"], 2)
            total_current   = round(total_cash_out + remaining_value, 2)
            total_pnl       = round(total_current - s["actual_invest"], 2)
            pnl_color       = "#4caf82" if total_pnl >= 0 else "#e05c5c"
            pnl_pct         = round(total_pnl / s["actual_invest"] * 100, 2) if s["actual_invest"] else 0

            html(f"""
<div style='background:#1a2e1a;border:1px solid #4caf8244;border-radius:10px;
            padding:14px 18px;margin-bottom:14px'>
<div style='font-size:0.68rem;color:#5a6080;text-transform:uppercase;
            letter-spacing:1px;margin-bottom:10px'>📊 Live P&L</div>
<div style='display:flex;gap:24px;flex-wrap:wrap'>
  <div>
    <div style='font-size:0.7rem;color:#5a6080'>Total P&L</div>
    <div style='font-size:1.6rem;font-weight:800;color:{pnl_color}'>{"+$" if total_pnl>=0 else "-$"}{abs(total_pnl):,.2f}</div>
    <div style='font-size:0.82rem;color:{pnl_color}'>{pnl_pct:+.2f}% on ${s["actual_invest"]:,.2f}</div>
  </div>
  <div>
    <div style='font-size:0.7rem;color:#5a6080'>Unrealised (held)</div>
    <div style='font-size:1.1rem;font-weight:700;color:{"#4caf82" if unrealised_pnl>=0 else "#e05c5c"}'>{"+$" if unrealised_pnl>=0 else "-$"}{abs(unrealised_pnl):,.2f}</div>
    <div style='font-size:0.75rem;color:#5a6080'>{s["shares_held"]} shares @ ${live_price:.{dp}f}</div>
  </div>
  <div>
    <div style='font-size:0.7rem;color:#5a6080'>Locked In (sold)</div>
    <div style='font-size:1.1rem;font-weight:700;color:#4caf82'>${total_cash_out:,.2f}</div>
    <div style='font-size:0.75rem;color:#5a6080'>cash already secured</div>
  </div>
</div>
</div>""")

            # Smart action suggestion
            if live_price >= s["t3"] and s["shares_sold_t3"] == 0:
                suggestion = f"🚀 T3 reached! Consider selling all remaining {s['shares_held']} shares now."
                sug_color  = "#b9f6ca"
            elif live_price >= s["t2"] and s["shares_sold_t2"] == 0:
                suggestion = f"🟢 T2 reached! Sell your remaining {s['shares_held']} shares for full profit."
                sug_color  = "#69f0ae"
            elif live_price >= s["t1"] and s["shares_sold_t1"] == 0:
                suggestion = f"🟡 T1 reached! Sell 50% ({s['shares_held']//2} shares) and move stop to entry."
                sug_color  = "#00e676"
            elif live_price <= s["stop"]:
                suggestion = f"🔴 STOP HIT! Exit all {s['shares_held']} shares immediately to limit loss."
                sug_color  = "#ff5252"
            else:
                suggestion = f"⏳ Holding... watching for T1 at ${s['t1']}. Current price ${live_price:.{dp}f}."
                sug_color  = "#c9924a"

            html(f"""
<div style='background:#1a1d30;border:1px solid #2a2f4a;border-radius:9px;
            padding:11px 14px;margin-bottom:14px'>
<div style='font-size:0.85rem;font-weight:600;color:{sug_color}'>💡 Suggestion: {suggestion}</div>
</div>""")

            # Sell buttons
            st.markdown("**Sell Actions:**")
            ba1, ba2, ba3, ba4 = st.columns(4)

            with ba1:
                half = max(s["shares_held"] // 2, 1)
                if st.button(f"Sell 50% at T1\n({half} shares @ ${s['t1']})", key="sim_sell_t1",
                             disabled=(s["shares_held"] == 0 or s["shares_sold_t1"] > 0)):
                    sell_price = max(live_price, s["t1"])
                    cash = round(half * sell_price, 2)
                    s["shares_held"]    -= half
                    s["shares_sold_t1"]  = half
                    s["cash_from_t1"]    = cash
                    log.append({"action": "SELL T1", "price": sell_price,
                                "shares": half, "value": cash,
                                "note": f"Sold {half} shares @ ${sell_price:.{dp}f} → +${cash:,.2f}"})
                    st.session_state["sim_log"] = log
                    save_sim_trade(s, log)
                    st.rerun()

            with ba2:
                if st.button(f"Sell rest at T2\n({s['shares_held']} shares @ ${s['t2']})",
                             key="sim_sell_t2",
                             disabled=(s["shares_held"] == 0 or s["shares_sold_t2"] > 0)):
                    sell_price = max(live_price, s["t2"])
                    cash = round(s["shares_held"] * sell_price, 2)
                    s["shares_sold_t2"] = s["shares_held"]
                    s["cash_from_t2"]   = cash
                    s["shares_held"]    = 0
                    s["status"]         = "CLOSED"
                    log.append({"action": "SELL T2", "price": sell_price,
                                "shares": s["shares_sold_t2"], "value": cash,
                                "note": f"Sold {s['shares_sold_t2']} shares @ ${sell_price:.{dp}f} → +${cash:,.2f}"})
                    st.session_state["sim_log"] = log
                    save_sim_trade(s, log)
                    st.rerun()

            with ba3:
                if st.button(f"Sell all at T3 🚀\n({s['shares_held']} shares @ ${s['t3']})",
                             key="sim_sell_t3",
                             disabled=(s["shares_held"] == 0 or s["shares_sold_t3"] > 0)):
                    sell_price = max(live_price, s["t3"])
                    cash = round(s["shares_held"] * sell_price, 2)
                    s["shares_sold_t3"] = s["shares_held"]
                    s["cash_from_t3"]   = cash
                    s["shares_held"]    = 0
                    s["status"]         = "CLOSED"
                    log.append({"action": "SELL T3 🚀", "price": sell_price,
                                "shares": s["shares_sold_t3"], "value": cash,
                                "note": f"Sold {s['shares_sold_t3']} shares @ ${sell_price:.{dp}f} → +${cash:,.2f}"})
                    st.session_state["sim_log"] = log
                    save_sim_trade(s, log)
                    st.rerun()

            with ba4:
                if st.button(f"🔴 Hit Stop Loss\n({s['shares_held']} shares @ ${s['stop']})",
                             key="sim_stop",
                             disabled=(s["shares_held"] == 0)):
                    sell_price = min(live_price, s["stop"])
                    cash = round(s["shares_held"] * sell_price, 2)
                    s["cash_from_stop"] = cash
                    s["stop_hit"]       = True
                    s["shares_held"]    = 0
                    s["status"]         = "CLOSED"
                    log.append({"action": "STOP LOSS", "price": sell_price,
                                "shares": s["shares_held"], "value": cash,
                                "note": f"Stop hit — sold @ ${sell_price:.{dp}f} → ${cash:,.2f}"})
                    st.session_state["sim_log"] = log
                    save_sim_trade(s, log)
                    st.rerun()

            # ── Custom Sell Panel ──────────────────────────────────────────────
            st.markdown("<br>", unsafe_allow_html=True)
            html(f"""
<div style='background:#1e2235;border:1px solid #3a4270;border-radius:10px;
            padding:14px 18px;margin-bottom:6px'>
<div style='font-size:0.72rem;color:#8892c8;text-transform:uppercase;
            letter-spacing:1px;margin-bottom:12px;font-weight:700'>
  🛒 Sell Custom Amount — At Any Price You Choose
</div>
<div style='font-size:0.8rem;color:#7a82a8;margin-bottom:10px'>
  You currently hold <b style='color:#4caf82'>{s['shares_held']} shares</b>
  bought at <b style='color:#cdd2ee'>${s['entry']}</b> each.
  Live price now: <b style='color:{price_color}'>${live_price:.{dp}f}</b>.
  Enter how many shares to sell and at what price.
</div>
</div>""")

            cs1, cs2, cs3 = st.columns([1.2, 1.2, 1.6])
            with cs1:
                custom_shares = st.number_input(
                    "Shares to sell",
                    min_value=1,
                    max_value=max(s["shares_held"], 1),
                    value=max(s["shares_held"], 1),
                    step=1,
                    key="sim_custom_shares",
                    disabled=(s["shares_held"] == 0)
                )
            with cs2:
                custom_price = st.number_input(
                    "Sell price ($)",
                    min_value=0.0001,
                    value=float(round(live_price, dp)),
                    step=float(10 ** -dp),
                    format=f"%.{dp}f",
                    key="sim_custom_price",
                    disabled=(s["shares_held"] == 0)
                )
            with cs3:
                st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
                do_custom_sell = st.button("💸 Sell Now at Custom Price",
                                           key="sim_custom_sell",
                                           disabled=(s["shares_held"] == 0),
                                           type="primary")

            # Live preview of what this sell means
            if s["shares_held"] > 0:
                custom_cash     = round(custom_shares * custom_price, 2)
                custom_cost     = round(custom_shares * s["entry"], 2)
                custom_pnl      = round(custom_cash - custom_cost, 2)
                custom_pnl_pct  = round(custom_pnl / custom_cost * 100, 2) if custom_cost else 0
                remaining_after = s["shares_held"] - custom_shares
                custom_clr      = "#4caf82" if custom_pnl >= 0 else "#e05c5c"

                html(f"""
<div style='background:{"#132010" if custom_pnl>=0 else "#241818"};
            border:1px solid {"#4caf8244" if custom_pnl>=0 else "#e05c5c44"};
            border-radius:9px;padding:12px 16px;margin-bottom:10px'>
<div style='font-size:0.7rem;color:#5a6080;text-transform:uppercase;
            letter-spacing:1px;margin-bottom:8px'>📊 Preview — If you sell {custom_shares} shares @ ${custom_price:.{dp}f}</div>
<div style='display:flex;gap:24px;flex-wrap:wrap;font-size:0.85rem'>
  <div>
    <div style='color:#5a6080;font-size:0.7rem'>You receive</div>
    <div style='color:#cdd2ee;font-weight:700;font-size:1.1rem'>${custom_cash:,.2f}</div>
  </div>
  <div>
    <div style='color:#5a6080;font-size:0.7rem'>Cost of these shares</div>
    <div style='color:#cdd2ee;font-weight:700;font-size:1.1rem'>-${custom_cost:,.2f}</div>
  </div>
  <div>
    <div style='color:#5a6080;font-size:0.7rem'>Gain / Loss on this sell</div>
    <div style='color:{custom_clr};font-weight:800;font-size:1.2rem'>
      {"+$" if custom_pnl>=0 else "-$"}{abs(custom_pnl):,.2f}
      <span style='font-size:0.82rem'>({custom_pnl_pct:+.2f}%)</span>
    </div>
  </div>
  <div>
    <div style='color:#5a6080;font-size:0.7rem'>Shares remaining</div>
    <div style='color:{"#4caf82" if remaining_after>0 else "#7a82a8"};font-weight:700;font-size:1.1rem'>
      {remaining_after}
    </div>
  </div>
</div>
</div>""")

            if do_custom_sell and s["shares_held"] > 0:
                custom_cash_final = round(custom_shares * custom_price, 2)
                s["shares_held"]       -= custom_shares
                s["cash_from_t2"]      += custom_cash_final   # pool into generic cash bucket
                remaining_after_sell    = s["shares_held"]
                if remaining_after_sell == 0:
                    s["status"] = "CLOSED"
                log.append({
                    "action": "CUSTOM SELL",
                    "price":  custom_price,
                    "shares": custom_shares,
                    "value":  custom_cash_final,
                    "note":   (f"Sold {custom_shares} shares @ ${custom_price:.{dp}f} → "
                               f"+${custom_cash_final:,.2f} · "
                               f"{remaining_after_sell} shares remaining")
                })
                st.session_state["sim_log"] = log
                save_sim_trade(s, log)
                st.rerun()

        elif s["status"] == "CLOSED":
            total_cash = (s["cash_from_t1"] + s["cash_from_t2"] +
                          s["cash_from_t3"] + s["cash_from_stop"])
            total_pnl  = round(total_cash - s["actual_invest"], 2)
            pnl_pct    = round(total_pnl / s["actual_invest"] * 100, 2) if s["actual_invest"] else 0
            pnl_color  = "#4caf82" if total_pnl >= 0 else "#e05c5c"
            result_lbl = "🏆 PROFIT" if total_pnl > 0 else ("💀 LOSS" if total_pnl < 0 else "🤝 BREAK EVEN")

            html(f"""
<div style='background:{"#132010" if total_pnl>=0 else "#241818"};
            border:2px solid {"#4caf82" if total_pnl>=0 else "#e05c5c"};
            border-radius:12px;padding:20px 24px;margin-bottom:16px;text-align:center'>
<div style='font-size:1rem;color:#5a6080;text-transform:uppercase;
            letter-spacing:2px;margin-bottom:6px'>{result_lbl}</div>
<div style='font-size:2.2rem;font-weight:900;color:{pnl_color}'>
  {"+$" if total_pnl>=0 else "-$"}{abs(total_pnl):,.2f}
</div>
<div style='font-size:1rem;color:{pnl_color};margin-top:4px'>{pnl_pct:+.2f}% return on ${s["actual_invest"]:,.2f}</div>
<div style='font-size:0.85rem;color:#5a6080;margin-top:8px'>
  Started: ${s["actual_invest"]:,.2f} &nbsp;→&nbsp; Ended: ${total_cash:,.2f}
</div>
</div>""")

            # Breakdown
            html(f"""
<div style='background:#1e2235;border-radius:10px;padding:14px 18px;margin-bottom:14px'>
<div style='font-size:0.7rem;color:#5a6080;text-transform:uppercase;
            letter-spacing:1px;margin-bottom:10px'>💰 Sell Breakdown</div>
<div style='display:flex;flex-direction:column;gap:7px;font-size:0.85rem'>
{"<div style='display:flex;justify-content:space-between'><span style='color:#7a82a8'>T1 sold (" + str(s['shares_sold_t1']) + " shares)</span><span style='color:#00e676;font-weight:600'>+$" + f"{s['cash_from_t1']:,.2f}" + "</span></div>" if s['cash_from_t1'] else ""}
{"<div style='display:flex;justify-content:space-between'><span style='color:#7a82a8'>T2 sold (" + str(s['shares_sold_t2']) + " shares)</span><span style='color:#69f0ae;font-weight:600'>+$" + f"{s['cash_from_t2']:,.2f}" + "</span></div>" if s['cash_from_t2'] else ""}
{"<div style='display:flex;justify-content:space-between'><span style='color:#7a82a8'>T3 sold (" + str(s['shares_sold_t3']) + " shares)</span><span style='color:#b9f6ca;font-weight:600'>+$" + f"{s['cash_from_t3']:,.2f}" + "</span></div>" if s['cash_from_t3'] else ""}
{"<div style='display:flex;justify-content:space-between'><span style='color:#e05c5c'>Stop loss exit</span><span style='color:#ff5252;font-weight:600'>$" + f"{s['cash_from_stop']:,.2f}" + "</span></div>" if s['cash_from_stop'] else ""}
<div style='border-top:1px solid #2a2f4a;padding-top:7px;display:flex;justify-content:space-between'>
  <span style='color:#a8aece;font-weight:600'>Total received</span>
  <span style='color:#cdd2ee;font-weight:700'>${total_cash:,.2f}</span>
</div>
<div style='display:flex;justify-content:space-between'>
  <span style='color:#a8aece;font-weight:600'>Original investment</span>
  <span style='color:#cdd2ee;font-weight:700'>-${s["actual_invest"]:,.2f}</span>
</div>
<div style='border-top:1px solid #2a2f4a;padding-top:7px;display:flex;justify-content:space-between'>
  <span style='color:#cdd2ee;font-weight:700;font-size:0.95rem'>Net P&L</span>
  <span style='color:{pnl_color};font-weight:900;font-size:1.1rem'>{"+$" if total_pnl>=0 else "-$"}{abs(total_pnl):,.2f}</span>
</div>
</div>
</div>""")

            if st.button("🔄 Start New Simulation", key="sim_reset"):
                st.session_state.pop("sim_state", None)
                st.session_state.pop("sim_log",   None)
                st.rerun()

        # ── Trade Log ──────────────────────────────────────────────────────────
        if log:
            st.markdown("---")
            st.markdown("**📋 Trade Log**")
            for i, entry_log in enumerate(log):
                clr = "#4caf82" if "BUY" in entry_log["action"] else ("#e05c5c" if "STOP" in entry_log["action"] else "#00e676")
                html(f"""
<div style='background:#1a1d30;border-left:3px solid {clr};border-radius:6px;
            padding:8px 12px;margin-bottom:6px;font-size:0.82rem'>
<span style='color:{clr};font-weight:700;margin-right:10px'>{entry_log["action"]}</span>
<span style='color:#a8aece'>{entry_log["note"]}</span>
</div>""")

    else:
        html("""
<div style='text-align:center;padding:60px 20px;color:#6e7aaa'>
<div style='font-size:3rem'>🎮</div>
<div style='font-size:1.1rem;margin-top:12px'>Enter a stock ticker and investment amount above,<br>then click <b>Load Stock</b> to start.</div>
<div style='font-size:0.82rem;margin-top:8px;color:#555'>
  The simulator will show you live entry/exit levels and track your simulated P&L step by step.
</div>
</div>""")

    # ── Trade History ──────────────────────────────────────────────────────────
    st.markdown("---")

    _th_col1, _th_col2 = st.columns([3, 1])
    with _th_col1:
        st.markdown("### 📚 Past Simulated Trades")

    # ── Loss Analysis & Learnings panel ───────────────────────────────────────
    _sim_learn_file = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "simulator_learnings.json")
    if os.path.exists(_sim_learn_file):
        try:
            _sim_lessons = json.load(open(_sim_learn_file))
            if _sim_lessons:
                with st.expander(f"📖 Loss Analysis & Learnings — {len(_sim_lessons)} trades analysed",
                                 expanded=True):
                    for _sl in reversed(_sim_lessons):  # newest first
                        _pnl      = _sl.get("pnl", 0)
                        _pnl_pct  = _sl.get("pnl_pct", 0)
                        _pnl_clr  = "#e05c5c" if _pnl < 0 else "#4caf82"
                        _outcome  = _sl.get("outcome", "")
                        _out_icon = "🔴" if "STOP" in _outcome else "🟡"

                        html(f"""
<div style='background:#1e2235;border-left:3px solid {_pnl_clr};border-radius:8px;
            padding:12px 16px;margin-bottom:12px'>
  <div style='display:flex;justify-content:space-between;align-items:flex-start;
              flex-wrap:wrap;gap:6px;margin-bottom:8px'>
    <div>
      <span style='font-size:1.1rem;font-weight:800;color:#cdd2ee'>{_out_icon} {_sl.get("ticker","")}</span>
      <span style='font-size:0.75rem;color:#5a6080;margin-left:8px'>{_sl.get("date","")} · {_outcome}</span>
    </div>
    <div style='font-size:1.1rem;font-weight:800;color:{_pnl_clr}'>
      {"+$" if _pnl>=0 else "-$"}{abs(_pnl):,.2f}
      <span style='font-size:0.8rem'>({_pnl_pct:+.1f}%)</span>
    </div>
  </div>

  <div style='font-size:0.72rem;color:#5a6080;text-transform:uppercase;
              letter-spacing:1px;margin-bottom:5px'>🔍 Root Causes</div>
  {"".join(f"<div style='font-size:0.8rem;color:#e05c5c;padding:3px 0;border-bottom:1px solid #2a2f2a'>❌ {rc}</div>" for rc in _sl.get("root_causes",[]))}

  <div style='font-size:0.72rem;color:#5a6080;text-transform:uppercase;
              letter-spacing:1px;margin-top:8px;margin-bottom:5px'>✅ Learnings For Next Trade</div>
  {"".join(f"<div style='font-size:0.8rem;color:#4caf82;padding:3px 0;border-bottom:1px solid #1e2e1e'>💡 {ln}</div>" for ln in _sl.get("learnings",[]))}
</div>""")
        except Exception:
            pass

    with _th_col2:
        st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
        if st.button("🗑️ Clear All Trades", key="sim_clear_all", type="secondary"):
            st.session_state["sim_confirm_clear"] = True

    # Confirmation dialog
    if st.session_state.get("sim_confirm_clear"):
        st.warning("⚠️ This will permanently delete **all** saved simulator trades. Are you sure?")
        _cc1, _cc2, _cc3 = st.columns([1, 1, 4])
        with _cc1:
            if st.button("✅ Yes, Delete All", key="sim_confirm_yes", type="primary"):
                import glob
                _deleted = 0
                for _f in glob.glob(os.path.join(SIM_DIR, "sim_*.json")):
                    try:
                        os.remove(_f)
                        _deleted += 1
                    except Exception:
                        pass
                # Clear all simulator-related session state
                for _k in ["sim_confirm_clear", "sim_state", "sim_log",
                           "sim_ticker", "_pending_sim_ticker"]:
                    st.session_state.pop(_k, None)
                st.session_state["_sim_just_cleared"] = True
                st.success(f"✅ Deleted {_deleted} trade(s). Simulator reset.")
                st.rerun()
        with _cc2:
            if st.button("Cancel", key="sim_confirm_no"):
                st.session_state.pop("sim_confirm_clear", None)
                st.rerun()

    all_trades = list_sim_trades()
    if not all_trades:
        st.info("No saved trades yet. Complete a simulation and it will appear here.")
    else:
        # Summary stats across all closed trades
        closed = []
        for t in all_trades:
            _s, _l = load_sim_trade(t["trade_id"])
            if _s and _s.get("status") == "CLOSED":
                total_cash_t = (_s.get("cash_from_t1", 0) + _s.get("cash_from_t2", 0) +
                                _s.get("cash_from_t3", 0) + _s.get("cash_from_stop", 0))
                pnl = round(total_cash_t - _s.get("actual_invest", 0), 2)
                closed.append({"ticker": _s["ticker"], "invest": _s["actual_invest"],
                               "pnl": pnl, "total_cash": total_cash_t, "state": _s, "log": _l})

        if closed:
            total_invested = sum(c["invest"] for c in closed)
            total_pnl_all  = sum(c["pnl"] for c in closed)
            wins  = sum(1 for c in closed if c["pnl"] > 0)
            losses = sum(1 for c in closed if c["pnl"] < 0)
            overall_pct = round(total_pnl_all / total_invested * 100, 2) if total_invested else 0
            ov_color = "#4caf82" if total_pnl_all >= 0 else "#e05c5c"

            html(f"""
<div style='background:#1e2235;border-radius:10px;padding:14px 18px;margin-bottom:16px;
            border:1px solid #2a2f4a'>
<div style='font-size:0.7rem;color:#5a6080;text-transform:uppercase;
            letter-spacing:1px;margin-bottom:10px'>📊 Overall Performance</div>
<div style='display:flex;gap:24px;flex-wrap:wrap;font-size:0.85rem'>
  <div><span style='color:#5a6080'>Closed Trades:</span> <span style='color:#cdd2ee;font-weight:700'>{len(closed)}</span></div>
  <div><span style='color:#5a6080'>Wins:</span> <span style='color:#4caf82;font-weight:700'>{wins}</span></div>
  <div><span style='color:#5a6080'>Losses:</span> <span style='color:#e05c5c;font-weight:700'>{losses}</span></div>
  <div><span style='color:#5a6080'>Total Invested:</span> <span style='color:#cdd2ee;font-weight:700'>${total_invested:,.2f}</span></div>
  <div><span style='color:#5a6080'>Total P&L:</span>
    <span style='color:{ov_color};font-weight:800;font-size:1rem'>
      {"+$" if total_pnl_all>=0 else "-$"}{abs(total_pnl_all):,.2f} ({overall_pct:+.2f}%)
    </span>
  </div>
</div>
</div>""")

        for t in all_trades:
            _s, _l = load_sim_trade(t["trade_id"])
            if not _s:
                continue
            total_cash_t = (_s.get("cash_from_t1", 0) + _s.get("cash_from_t2", 0) +
                            _s.get("cash_from_t3", 0) + _s.get("cash_from_stop", 0))
            pnl     = round(total_cash_t - _s.get("actual_invest", 0), 2)
            pnl_pct = round(pnl / _s["actual_invest"] * 100, 2) if _s.get("actual_invest") else 0
            pnl_clr = "#4caf82" if pnl >= 0 else "#e05c5c"
            status  = _s.get("status", "")
            status_icon = "✅" if status == "CLOSED" and pnl >= 0 else ("❌" if status == "CLOSED" and pnl < 0 else "🟡")
            dp_t    = _s.get("dp", 2)

            with st.expander(f"{status_icon} {_s['ticker']} — ${_s.get('actual_invest',0):,.2f} invested · "
                             f"P&L: {'+$' if pnl>=0 else '-$'}{abs(pnl):,.2f} ({pnl_pct:+.2f}%) · {status} · {t['saved_at'][:16]}"):

                # Levels recap
                html(f"""
<div style='display:flex;gap:16px;flex-wrap:wrap;font-size:0.82rem;margin-bottom:10px'>
  <div><span style='color:#5a6080'>Entry:</span> <span style='color:#cdd2ee'>${_s.get('entry')}</span></div>
  <div><span style='color:#5a6080'>T1:</span> <span style='color:#00e676'>${_s.get('t1')}</span></div>
  <div><span style='color:#5a6080'>T2:</span> <span style='color:#69f0ae'>${_s.get('t2')}</span></div>
  <div><span style='color:#5a6080'>T3:</span> <span style='color:#b9f6ca'>${_s.get('t3')}</span></div>
  <div><span style='color:#5a6080'>Stop:</span> <span style='color:#ff5252'>${_s.get('stop')}</span></div>
  <div><span style='color:#5a6080'>Shares:</span> <span style='color:#cdd2ee'>{_s.get('shares')}</span></div>
</div>""")

                # P&L summary
                html(f"""
<div style='background:{"#132010" if pnl>=0 else "#241818"};border-radius:8px;
            padding:10px 14px;margin-bottom:10px;display:flex;gap:24px;flex-wrap:wrap'>
  <div><span style='color:#5a6080;font-size:0.72rem'>Invested</span>
       <div style='color:#cdd2ee;font-weight:700'>${_s.get("actual_invest",0):,.2f}</div></div>
  <div><span style='color:#5a6080;font-size:0.72rem'>Received</span>
       <div style='color:#cdd2ee;font-weight:700'>${total_cash_t:,.2f}</div></div>
  <div><span style='color:#5a6080;font-size:0.72rem'>Net P&L</span>
       <div style='color:{pnl_clr};font-weight:800;font-size:1.1rem'>
         {"+$" if pnl>=0 else "-$"}{abs(pnl):,.2f} ({pnl_pct:+.2f}%)</div></div>
</div>""")

                # Trade log
                if _l:
                    for entry_log in _l:
                        lclr = "#4caf82" if "BUY" in entry_log["action"] else ("#e05c5c" if "STOP" in entry_log["action"] else "#00e676")
                        html(f"""
<div style='background:#1a1d30;border-left:3px solid {lclr};border-radius:5px;
            padding:7px 11px;margin-bottom:5px;font-size:0.8rem'>
<span style='color:{lclr};font-weight:700;margin-right:8px'>{entry_log["action"]}</span>
<span style='color:#a8aece'>{entry_log["note"]}</span>
</div>""")

                # Delete individual trade
                _del_key = f"del_{t['trade_id']}"
                _conf_key = f"del_confirm_{t['trade_id']}"
                if st.session_state.get(_conf_key):
                    st.warning(f"Delete this {_s['ticker']} trade?")
                    _d1, _d2 = st.columns([1, 1])
                    with _d1:
                        if st.button("✅ Yes, delete", key=f"del_yes_{t['trade_id']}"):
                            _fp = _sim_file(t["trade_id"])
                            if os.path.exists(_fp):
                                os.remove(_fp)
                            st.session_state.pop(_conf_key, None)
                            st.rerun()
                    with _d2:
                        if st.button("Cancel", key=f"del_no_{t['trade_id']}"):
                            st.session_state.pop(_conf_key, None)
                            st.rerun()
                else:
                    if st.button(f"🗑️ Delete this trade", key=_del_key):
                        st.session_state[_conf_key] = True
                        st.rerun()

    rsim1, rsim2, rsim3 = st.columns([1, 1, 4])
    with rsim1:
        if st.button("🔄 Refresh Price", key="refresh_sim"):
            st.rerun()
    html("""
<hr style='border-color:#2d3154;margin-top:30px'>
<div style='text-align:center;color:#555;font-size:0.75rem'>
Simulation uses live Yahoo Finance prices · No real money involved · For educational purposes only
</div>""")


# ═══════════════════════════════════════════════════════════════════════════════
# PUMP & DUMP RADAR TAB
# ═══════════════════════════════════════════════════════════════════════════════
with tab_pump:

    html("""
<h2 style='color:#ff7043;font-size:1.4rem;margin-bottom:4px'>🚨 Pump & Dump Radar</h2>
<p style='color:#6e7aaa;font-size:0.85rem'>
Scans for potential pump-and-dump stocks — primarily China micro-caps with tiny floats,
extreme volume spikes, and parabolic price runs. <b>Ride the pump early, exit before the dump.</b>
</p>
<div style='background:#1f0a00;border:1px solid #ff5722;border-radius:8px;
            padding:10px 16px;margin-bottom:12px;font-size:0.8rem;color:#ff7043'>
⚠️ <b>High Risk:</b> These stocks are extremely volatile and manipulated.
Enter only in the <b>EARLY stage</b>. Exit fast. Never hold overnight.
</div>""")

    # ── Scan controls ─────────────────────────────────────────────────────────
    _pc1, _pc2, _pc3 = st.columns([1, 1, 2])
    with _pc1:
        _pd_scan = st.button("🔍 Scan Now", key="pd_scan", use_container_width=True)
    with _pc2:
        _pd_china_only = st.checkbox("China origin only", value=False, key="pd_china_only")
    with _pc3:
        _pd_stage = st.selectbox("Stage filter", ["All Stages", "EARLY — WATCH NOW",
                                                   "MID — RIDE CAREFULLY", "LATE / DUMP RISK"],
                                  key="pd_stage")

    if _pd_scan or "pd_results" in st.session_state:
        if _pd_scan or "pd_results" not in st.session_state:
            with st.spinner("Scanning for pump candidates…"):
                st.session_state["pd_results"] = fetch_pump_dump_candidates(top_n=30)

        _pd_rows = st.session_state.get("pd_results", [])

        # Apply filters
        if _pd_china_only:
            _pd_rows = [r for r in _pd_rows if r.get("is_china")]
        if _pd_stage != "All Stages":
            _pd_rows = [r for r in _pd_rows if r.get("stage") == _pd_stage]

        if not _pd_rows:
            st.info("No candidates found matching the current filters.")
        else:
            st.markdown(f"**{len(_pd_rows)} candidates found** — click any card to open its full profile")
            st.markdown("<br>", unsafe_allow_html=True)

            # ── Candidate cards ───────────────────────────────────────────────
            for _pr in _pd_rows:
                _ptk  = _pr["ticker"]
                _pclr = _pr["stage_clr"]
                _fm   = _pr["float_m"]
                _fr   = _pr["float_rotation"]
                _flag = "🇨🇳" if _pr.get("is_china") else "🌐"
                _float_str = f"{_fm:.1f}M" if _fm < 999 else "N/A"
                _cap_str   = _fmt_large(_pr["mkt_cap"]) if _pr["mkt_cap"] else "N/A"
                _dp_p      = 4 if _pr["price"] < 5 else 2

                # Float rotation warning
                _fr_clr = "#e05c5c" if _fr >= 3 else ("#c9924a" if _fr >= 1 else "#4caf82")
                _fr_lbl = f"⚠️ {_fr:.1f}x — DUMP RISK" if _fr >= 3 else (
                          f"⚡ {_fr:.1f}x — MID STAGE" if _fr >= 1 else
                          f"✅ {_fr:.1f}x — EARLY")

                with st.expander(
                    f"{_flag} {_ptk} — {_pr['company'][:40]}  |  "
                    f"${_pr['price']:.{_dp_p}f}  |  Gap {_pr['gap_pct']:+.0f}%  |  "
                    f"Vol {_pr['vol_ratio']:.0f}x  |  Score {_pr['score']}  |  {_pr['stage']}",
                    expanded=False
                ):
                    # ── Summary metrics row ───────────────────────────────────
                    _pm1,_pm2,_pm3,_pm4,_pm5,_pm6 = st.columns(6)
                    for _mc, _ml, _mv, _mclr in [
                        (_pm1, "Price",         f"${_pr['price']:.{_dp_p}f}",         "#cdd2ee"),
                        (_pm2, "Gap Today",     f"{_pr['gap_pct']:+.1f}%",             _pclr),
                        (_pm3, "Volume Ratio",  f"{_pr['vol_ratio']:.0f}x",            _pclr),
                        (_pm4, "3-Day Run",     f"{_pr['run_3d']:+.0f}%",             _pclr),
                        (_pm5, "Float",         _float_str,                            "#c9924a" if _fm < 5 else "#8892c8"),
                        (_pm6, "Mkt Cap",       _cap_str,                              "#8892c8"),
                    ]:
                        _mc.markdown(f"""
<div class='metric-card'>
  <div class='metric-label'>{_ml}</div>
  <div class='metric-value' style='color:{_mclr}'>{_mv}</div>
</div>""", unsafe_allow_html=True)

                    st.markdown("<br>", unsafe_allow_html=True)

                    # Stage + float rotation alert
                    html(f"""
<div style='display:flex;gap:12px;flex-wrap:wrap;margin-bottom:12px'>
  <div style='background:{_pclr}22;border:1px solid {_pclr}55;border-radius:8px;
              padding:8px 14px;font-size:0.85rem;font-weight:700;color:{_pclr}'>
    📍 Stage: {_pr['stage']}
  </div>
  <div style='background:{_fr_clr}22;border:1px solid {_fr_clr}55;border-radius:8px;
              padding:8px 14px;font-size:0.85rem;font-weight:700;color:{_fr_clr}'>
    🔄 Float Rotation: {_fr_lbl}
  </div>
  <div style='background:#1e2235;border:1px solid #2a2f4a;border-radius:8px;
              padding:8px 14px;font-size:0.85rem;color:#8892c8'>
    {_flag} {_pr['country']} · {_pr['city']}
  </div>
  <div style='background:#1e2235;border:1px solid #2a2f4a;border-radius:8px;
              padding:8px 14px;font-size:0.85rem;color:#8892c8'>
    📊 Pump Score: <b style='color:{_pclr}'>{_pr['score']}/100</b>
  </div>
</div>""")

                    # ── Load full profile button ──────────────────────────────
                    if st.button(f"📈 Load Full Profile — {_ptk}", key=f"pd_profile_{_ptk}"):
                        st.session_state[f"pd_open_{_ptk}"] = True

                    if st.session_state.get(f"pd_open_{_ptk}"):
                        with st.spinner(f"Loading {_ptk} profile…"):
                            _prof = fetch_pump_profile(_ptk)

                        if _prof.get("error"):
                            st.error(f"Could not load {_ptk}: {_prof['error']}")
                        else:
                            _pp   = _prof["price"]
                            _pdp  = _prof["dp"]
                            _pflt = _prof["float_sh"] / 1e6 if _prof["float_sh"] else 0
                            _pso  = _prof["shares_out"] / 1e6 if _prof["shares_out"] else 0
                            _lock = round(_pso / _pflt, 1) if _pflt > 0 else 0

                            st.markdown("---")
                            html(f"""
<div style='margin-bottom:12px'>
  <div style='font-size:1.3rem;font-weight:800;color:#ff7043'>
    {_flag} {_prof['name']}
    <span style='font-size:0.9rem;color:#5a6080;font-weight:400'> ({_ptk})</span>
  </div>
  <div style='font-size:0.78rem;color:#6e7aaa;margin-top:3px'>
    {_prof['sector']} · {_prof['industry']} · {_prof['country']}, {_prof['city']}
  </div>
</div>""")

                            # Key risk metrics
                            _kr1,_kr2,_kr3,_kr4,_kr5 = st.columns(5)
                            for _kc,_kl,_kv,_kcl in [
                                (_kr1,"Float",     f"{_pflt:.2f}M sh",  "#e05c5c" if _pflt<2 else "#c9924a" if _pflt<5 else "#8892c8"),
                                (_kr2,"Lock-up",   f"{_lock:.0f}x",     "#e05c5c" if _lock>20 else "#c9924a" if _lock>10 else "#8892c8"),
                                (_kr3,"Short %",   f"{(_prof['short_pct'] or 0)*100:.1f}%", "#8892c8"),
                                (_kr4,"52W High",  f"${_prof['hi52']:.{_pdp}f}",  "#cdd2ee"),
                                (_kr5,"Beta",      f"{_prof['beta']:.2f}",         "#c9924a" if (_prof['beta'] or 0)>3 else "#8892c8"),
                            ]:
                                _kc.markdown(f"""
<div class='metric-card'>
  <div class='metric-label'>{_kl}</div>
  <div class='metric-value' style='color:{_kcl}'>{_kv}</div>
</div>""", unsafe_allow_html=True)

                            st.markdown("<br>", unsafe_allow_html=True)

                            # ── Price charts side by side ─────────────────────
                            _ch1, _ch2 = st.columns(2)

                            with _ch1:
                                st.markdown("**📅 1-Year Daily Chart**")
                                _h1y = _prof["hist_1y"]
                                if not _h1y.empty:
                                    _fig1 = go.Figure()
                                    _fig1.add_trace(go.Scatter(
                                        x=_h1y.index, y=_h1y["Close"],
                                        mode="lines", name="Close",
                                        line=dict(color="#ff7043", width=1.8),
                                        fill="tozeroy",
                                        fillcolor="rgba(255,112,67,0.08)"
                                    ))
                                    _fig1.update_layout(
                                        height=280, margin=dict(t=10,b=20,l=10,r=10),
                                        paper_bgcolor="#16192a", plot_bgcolor="#16192a",
                                        xaxis=dict(gridcolor="#2a2f4a", tickfont=dict(color="#8892c8",size=10)),
                                        yaxis=dict(gridcolor="#2a2f4a", tickfont=dict(color="#8892c8",size=10),
                                                   tickprefix="$"),
                                        showlegend=False,
                                    )
                                    st.plotly_chart(_fig1, use_container_width=True,
                                                    config={"displayModeBar": False})

                            with _ch2:
                                st.markdown("**⚡ 5-Day 5-Min Chart**")
                                _h5d = _prof["hist_5d"]
                                if not _h5d.empty:
                                    _fig2 = go.Figure()
                                    _clrs = ["#4caf82" if float(r["Close"]) >= float(r["Open"])
                                             else "#e05c5c" for _, r in _h5d.iterrows()]
                                    _fig2.add_trace(go.Candlestick(
                                        x=_h5d.index,
                                        open=_h5d["Open"], high=_h5d["High"],
                                        low=_h5d["Low"],   close=_h5d["Close"],
                                        increasing_line_color="#4caf82",
                                        decreasing_line_color="#e05c5c",
                                        name=_ptk,
                                    ))
                                    _fig2.update_layout(
                                        height=280, margin=dict(t=10,b=20,l=10,r=10),
                                        paper_bgcolor="#16192a", plot_bgcolor="#16192a",
                                        xaxis=dict(gridcolor="#2a2f4a", tickfont=dict(color="#8892c8",size=10),
                                                   rangeslider=dict(visible=False)),
                                        yaxis=dict(gridcolor="#2a2f4a", tickfont=dict(color="#8892c8",size=10),
                                                   tickprefix="$"),
                                        showlegend=False,
                                    )
                                    st.plotly_chart(_fig2, use_container_width=True,
                                                    config={"displayModeBar": False})

                            # ── Business summary ──────────────────────────────
                            if _prof.get("summary"):
                                st.markdown(f"""
<div style='background:#1e2235;border:1px solid #2a2f4a;border-radius:8px;
            padding:12px 16px;font-size:0.8rem;color:#8892c8;margin-top:8px'>
<b style='color:#c5cae9'>About</b><br>{_prof['summary']}…
</div>""", unsafe_allow_html=True)

                            # ── Latest news ───────────────────────────────────
                            if _prof.get("news"):
                                st.markdown("**📰 Latest News**")
                                for _pn in _prof["news"][:5]:
                                    _ptitle = _pn.get("title","")
                                    _plink  = _pn.get("link","")
                                    _ppub   = _pn.get("publisher","")
                                    if not _ptitle:
                                        continue
                                    _plnk = f"[read]({_plink})" if _plink else ""
                                    st.markdown(
                                        f"<div class='news-item'>"
                                        f"<div class='news-title'>📰 {_ptitle} {_plnk}</div>"
                                        f"<div class='news-meta'>{_ppub}</div></div>",
                                        unsafe_allow_html=True)

                            if st.button(f"✕ Close Profile", key=f"pd_close_{_ptk}"):
                                st.session_state.pop(f"pd_open_{_ptk}", None)
                                st.rerun()

    else:
        html("""
<div style='text-align:center;padding:60px 20px;color:#6e7aaa'>
  <div style='font-size:3rem'>🚨</div>
  <div style='font-size:1.1rem;margin-top:12px'>Click <b>Scan Now</b> to find active pump candidates.</div>
  <div style='font-size:0.82rem;margin-top:8px;color:#555'>
    Scans NASDAQ movers + China micro-cap watchlist for extreme volume, gap, and float signals.
  </div>
</div>""")
