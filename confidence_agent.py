"""
Confidence Agent — background thread scorer using DeepSeek LLM + 8 penalty checks.
"""

import os
import json
import threading
import time
from datetime import date, datetime, timezone

import yfinance as yf

SCORES_DIR = os.path.join(os.path.dirname(os.path.abspath(_file_)), "confidence_scores")
_lock = threading.Lock()


# ── DeepSeek client ───────────────────────────────────────────────────────────
def _client():
    from openai import OpenAI
    api_key  = os.environ.get("DEEPSEEK_API_KEY", "")
    base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    if not api_key:
        raise EnvironmentError("DEEPSEEK_API_KEY not set.")
    return OpenAI(api_key=api_key, base_url=base_url)


# ── Score file helpers ────────────────────────────────────────────────────────
def _scores_file() -> str:
    os.makedirs(SCORES_DIR, exist_ok=True)
    return os.path.join(SCORES_DIR, f"scores_{date.today().isoformat()}.json")

def load_scores() -> dict:
    path = _scores_file()
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)

def _save_scores(scores: dict):
    with open(_scores_file(), "w") as f:
        json.dump(scores, f, indent=2)


# ── Fetch headlines ───────────────────────────────────────────────────────────
def _get_headlines(ticker: str, max_items: int = 5) -> list:
    try:
        raw = yf.Ticker(ticker).news or []
        out = []
        for item in raw[:max_items]:
            title = (item.get("content") or {}).get("title") or item.get("title", "")
            if title:
                out.append(title[:120])
        return out
    except Exception:
        return []


# ── Check 1: Entry timing ─────────────────────────────────────────────────────
def _timing_penalty() -> tuple:
    """Return (penalty, warning) based on current ET time."""
    try:
        import zoneinfo
        et = zoneinfo.ZoneInfo("America/New_York")
    except Exception:
        # Fallback: rough UTC-4 offset
        from datetime import timezone, timedelta
        et = timezone(timedelta(hours=-4))

    now_et = datetime.now(et)
    h, m   = now_et.hour, now_et.minute
    total  = h * 60 + m

    if total < 9 * 60 + 30:
        return 0, ""   # pre-market — no penalty, no data yet
    elif total < 11 * 60:
        return 0, ""   # 9:30–11:00 — prime time, no penalty
    elif total < 13 * 60:
        return 5, "⏰ Mid-morning entry (11–1 PM) — momentum may be fading"
    elif total < 14 * 60:
        return 12, "⏰ Noon entry (1–2 PM) — lunch hour, low conviction"
    elif total < 15 * 60:
        return 20, "⏰ Afternoon entry (2–3 PM) — limited time to reach targets"
    else:
        return 30, "⏰ Late entry (after 3 PM) — less than 1 hour to close, very risky"


# ── Check 2: Volume strength ──────────────────────────────────────────────────
def _volume_penalty(ticker: str) -> tuple:
    """Return (penalty, warning). Low volume = weak conviction."""
    try:
        df = yf.download(ticker, period="5d", interval="1d",
                         auto_adjust=True, progress=False)
        if isinstance(df.columns, type(df.columns)) and hasattr(df.columns, 'get_level_values'):
            if hasattr(df.columns, 'nlevels') and df.columns.nlevels > 1:
                df.columns = df.columns.get_level_values(0)
        df = df.dropna()
        if len(df) < 2:
            return 0, ""
        today_vol = float(df["Volume"].iloc[-1])
        avg_vol   = float(df["Volume"].iloc[:-1].mean())
        if avg_vol <= 0:
            return 0, ""
        ratio = today_vol / avg_vol

        if ratio >= 10:
            return 0, f"✅ Volume {ratio:.1f}x average — very strong conviction"
        elif ratio >= 5:
            return 0, f"✅ Volume {ratio:.1f}x average — solid conviction"
        elif ratio >= 2:
            return 8, f"⚠️ Volume {ratio:.1f}x average — moderate, below 5x threshold"
        else:
            return 20, f"🚫 Volume {ratio:.1f}x average — very weak, no institutional interest"
    except Exception:
        return 0, ""


# ── Check 3: Gap already captured ────────────────────────────────────────────
def _gap_penalty(ticker: str) -> tuple:
    """Return (penalty, warning). Large pre-market gap = catalyst already priced in."""
    try:
        df = yf.download(ticker, period="5d", interval="1d",
                         auto_adjust=True, progress=False)
        if hasattr(df.columns, 'nlevels') and df.columns.nlevels > 1:
            df.columns = df.columns.get_level_values(0)
        df = df.dropna()
        if len(df) < 2:
            return 0, ""
        prev_close = float(df["Close"].iloc[-2])
        today_open = float(df["Open"].iloc[-1])
        if prev_close <= 0:
            return 0, ""
        gap_pct = (today_open - prev_close) / prev_close * 100

        if gap_pct >= 200:
            return 35, f"🚫 Gap +{gap_pct:.0f}% — extreme gap, nearly all upside already captured"
        elif gap_pct >= 100:
            return 25, f"⚠️ Gap +{gap_pct:.0f}% — huge gap, catalyst fully priced in"
        elif gap_pct >= 50:
            return 15, f"⚠️ Gap +{gap_pct:.0f}% — large gap, most upside already captured"
        elif gap_pct >= 20:
            return 5,  f"ℹ️ Gap +{gap_pct:.0f}% — moderate gap, some room remains"
        elif gap_pct <= -10:
            return 10, f"⚠️ Gap down {gap_pct:.0f}% — negative pre-market momentum"
        else:
            return 0, f"✅ Gap {gap_pct:+.1f}% — manageable, catalyst not yet fully priced"
    except Exception:
        return 0, ""


# ── Check 4: Broader market ───────────────────────────────────────────────────
def _market_penalty() -> tuple:
    """Return (penalty, warning) based on SPY today's change."""
    try:
        df = yf.download("SPY", period="2d", interval="1d",
                         auto_adjust=True, progress=False)
        if hasattr(df.columns, 'nlevels') and df.columns.nlevels > 1:
            df.columns = df.columns.get_level_values(0)
        df = df.dropna()
        if len(df) < 2:
            return 0, ""
        spy_chg = (float(df["Close"].iloc[-1]) - float(df["Close"].iloc[-2])) / float(df["Close"].iloc[-2]) * 100

        if spy_chg <= -2:
            return 20, f"🚫 SPY {spy_chg:+.1f}% — broad market selloff, strong headwind for penny stocks"
        elif spy_chg <= -1:
            return 10, f"⚠️ SPY {spy_chg:+.1f}% — market weakness, reduces momentum probability"
        elif spy_chg >= 1:
            return 0,  f"✅ SPY {spy_chg:+.1f}% — rising market, tailwind for momentum plays"
        else:
            return 0,  f"ℹ️ SPY {spy_chg:+.1f}% — flat market, neutral"
    except Exception:
        return 0, ""


# ── Check 5: Float size ───────────────────────────────────────────────────────
def _float_penalty(ticker: str) -> tuple:
    """Tiny float = extreme volatility, dump risk after spike."""
    try:
        info  = yf.Ticker(ticker).info or {}
        float_shares = info.get("floatShares", 0) or 0
        if float_shares <= 0:
            return 0, ""
        float_m = float_shares / 1_000_000

        if float_m < 2:
            return 30, f"🚫 Float {float_m:.1f}M shares — extremely tiny, severe dump risk after spike"
        elif float_m < 5:
            return 20, f"⚠️ Float {float_m:.1f}M shares — very small float, high volatility both ways"
        elif float_m < 15:
            return 10, f"⚠️ Float {float_m:.1f}M shares — small float, price can reverse sharply"
        else:
            return 0,  f"✅ Float {float_m:.0f}M shares — adequate liquidity"
    except Exception:
        return 0, ""


# ── Check 6: Intraday move already (price vs open) ───────────────────────────
def _intraday_move_penalty(ticker: str) -> tuple:
    """If stock is already up 100%+ from today's open, most upside is gone."""
    try:
        df = yf.download(ticker, period="1d", interval="5m",
                         auto_adjust=True, progress=False)
        if hasattr(df.columns, 'nlevels') and df.columns.nlevels > 1:
            df.columns = df.columns.get_level_values(0)
        df = df.dropna()
        if len(df) < 2:
            return 0, ""
        open_p  = float(df["Open"].iloc[0])
        curr_p  = float(df["Close"].iloc[-1])
        if open_p <= 0:
            return 0, ""
        move_pct = (curr_p - open_p) / open_p * 100

        if move_pct >= 300:
            return 35, f"🚫 Already up {move_pct:.0f}% from open — extreme intraday move, most upside captured"
        elif move_pct >= 150:
            return 25, f"🚫 Already up {move_pct:.0f}% from open — huge intraday move, high reversal risk"
        elif move_pct >= 75:
            return 15, f"⚠️ Already up {move_pct:.0f}% from open — significant move, late entry risk"
        elif move_pct >= 30:
            return 8,  f"ℹ️ Already up {move_pct:.0f}% from open — moderate move, some upside remains"
        elif move_pct <= -20:
            return 15, f"⚠️ Down {move_pct:.0f}% from open — strong selling pressure today"
        else:
            return 0,  f"✅ Up {move_pct:.0f}% from open — reasonable entry point"
    except Exception:
        return 0, ""


# ── Check 7: Multi-day run (5-day momentum extreme) ──────────────────────────
def _multiday_run_penalty(ticker: str) -> tuple:
    """Stock up 200%+ in 5 days = late in the cycle, distribution likely."""
    try:
        df = yf.download(ticker, period="10d", interval="1d",
                         auto_adjust=True, progress=False)
        if hasattr(df.columns, 'nlevels') and df.columns.nlevels > 1:
            df.columns = df.columns.get_level_values(0)
        df = df.dropna()
        if len(df) < 6:
            return 0, ""
        price_5d_ago = float(df["Close"].iloc[-6])
        price_now    = float(df["Close"].iloc[-1])
        if price_5d_ago <= 0:
            return 0, ""
        run_pct = (price_now - price_5d_ago) / price_5d_ago * 100

        if run_pct >= 500:
            return 30, f"🚫 Up {run_pct:.0f}% in 5 days — parabolic run, distribution phase likely"
        elif run_pct >= 200:
            return 20, f"⚠️ Up {run_pct:.0f}% in 5 days — extended run, high reversal risk"
        elif run_pct >= 100:
            return 10, f"⚠️ Up {run_pct:.0f}% in 5 days — strong momentum but getting extended"
        elif run_pct <= -30:
            return 15, f"⚠️ Down {run_pct:.0f}% in 5 days — in a downtrend"
        else:
            return 0,  f"✅ {run_pct:+.0f}% over 5 days — reasonable momentum"
    except Exception:
        return 0, ""


# ── Check 8: Bid-ask spread ───────────────────────────────────────────────────
def _spread_penalty(ticker: str) -> tuple:
    """Wide bid-ask spread = illiquid, high slippage, price mismatch vs brokers."""
    try:
        info = yf.Ticker(ticker).info or {}
        bid  = info.get("bid",  0) or 0
        ask  = info.get("ask",  0) or 0
        price = info.get("regularMarketPrice", 0) or 0
        if bid <= 0 or ask <= 0 or price <= 0:
            return 0, ""
        spread_pct = (ask - bid) / price * 100

        if spread_pct >= 10:
            return 40, f"🚫 Bid-ask spread {spread_pct:.1f}% (${bid:.3f}/${ask:.3f}) — extremely wide, instant ~{spread_pct/2:.0f}% loss on entry"
        elif spread_pct >= 5:
            return 25, f"⚠️ Bid-ask spread {spread_pct:.1f}% (${bid:.3f}/${ask:.3f}) — very wide, high slippage risk"
        elif spread_pct >= 2:
            return 12, f"⚠️ Bid-ask spread {spread_pct:.1f}% (${bid:.3f}/${ask:.3f}) — wide spread, expect slippage"
        elif spread_pct >= 1:
            return 5,  f"ℹ️ Bid-ask spread {spread_pct:.1f}% (${bid:.3f}/${ask:.3f}) — moderate spread"
        else:
            return 0,  f"✅ Bid-ask spread {spread_pct:.1f}% — tight, good liquidity"
    except Exception:
        return 0, ""



_SYSTEM_PROMPT = """\
You are a professional day-trading analyst. Given a stock ticker and its recent \
news headlines, analyse the sentiment deeply and return a JSON object with exactly \
these fields:

  "score":       integer 0-100 (news sentiment only; 0=very bearish, 50=neutral, 100=very bullish)
  "reason":      one sentence max 15 words summarising the news quality
  "sentiment":   one of "BUY" | "SELL" | "HOLD" | "VOLATILE"
  "hold_time":   how long to hold if buying — one of "INTRADAY" | "1-3 DAYS" | "1 WEEK+" | "AVOID"
  "catalysts":   list of up to 3 short strings — the key news drivers (e.g. "FDA approval", "earnings beat")
  "risks":       list of up to 2 short strings — the key risks from the news (e.g. "dilution", "lawsuit")

Rules:
- "sentiment" = BUY when news is strongly positive and momentum is fresh
- "sentiment" = SELL when news is negative, company in trouble, or catalyst already fully played
- "sentiment" = VOLATILE when news is mixed or stock likely to swing both ways
- "sentiment" = HOLD when no clear catalyst either way
- "hold_time"  = INTRADAY for day-trade catalysts (gap, volume spike, short squeeze)
- "hold_time"  = 1-3 DAYS for multi-day momentum plays
- "hold_time"  = 1 WEEK+ for fundamental story plays
- "hold_time"  = AVOID when risk outweighs reward

Respond with raw JSON only. No markdown, no explanation outside the JSON."""


# ── Main scorer ───────────────────────────────────────────────────────────────
def score_ticker(ticker: str) -> dict:
    headlines = _get_headlines(ticker)
    scored_at = datetime.now().isoformat(timespec="seconds")

    # Run all 8 checks
    t_pen,  t_warn  = _timing_penalty()
    v_pen,  v_warn  = _volume_penalty(ticker)
    g_pen,  g_warn  = _gap_penalty(ticker)
    m_pen,  m_warn  = _market_penalty()
    f_pen,  f_warn  = _float_penalty(ticker)
    i_pen,  i_warn  = _intraday_move_penalty(ticker)
    r_pen,  r_warn  = _multiday_run_penalty(ticker)
    sp_pen, sp_warn = _spread_penalty(ticker)

    total_penalty = t_pen + v_pen + g_pen + m_pen + f_pen + i_pen + r_pen + sp_pen

    # Warnings list (non-empty only)
    warnings = [w for w in [t_warn, v_warn, g_warn, m_warn, f_warn, i_warn, r_warn, sp_warn] if w]

    # Get raw news score from Claude
    if not headlines:
        raw_score  = 50
        news_reason = "No recent news — neutral."
        sentiment   = "HOLD"
        hold_time   = "AVOID"
        catalysts   = []
        risks       = []
    else:
        headlines_text = "\n".join(f"- {h}" for h in headlines)
        user_msg = (f"Ticker: {ticker}\n\nRecent headlines:\n{headlines_text}\n\n"
                    f"Risk flags already computed (do NOT factor into your score):\n" +
                    "\n".join(f"- {w}" for w in warnings if w))
        try:
            client = _client()
            response = client.chat.completions.create(
                model=os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"),
                max_tokens=512,
                temperature=0.3,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user",   "content": user_msg},
                ],
            )
            raw = response.choices[0].message.content.strip()
            if raw.startswith(""):
                raw = raw.split("")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            parsed      = json.loads(raw)
            raw_score   = int(parsed.get("score", 50))
            news_reason = str(parsed.get("reason", ""))
            sentiment   = str(parsed.get("sentiment", "HOLD")).upper()
            hold_time   = str(parsed.get("hold_time", "INTRADAY")).upper()
            catalysts   = [str(c) for c in parsed.get("catalysts", [])[:3]]
            risks       = [str(r) for r in parsed.get("risks", [])[:2]]
        except Exception as e:
            raw_score   = 50
            news_reason = f"error: {str(e)[:60]}"
            sentiment   = "HOLD"
            hold_time   = "INTRADAY"
            catalysts   = []
            risks       = []

    # Apply penalties (floor at 0)
    final_score = max(0, raw_score - total_penalty)

    # Grade
    if final_score >= 70:
        grade = "HIGH"
    elif final_score >= 45:
        grade = "MEDIUM"
    else:
        grade = "LOW"

    return {
        "score":         final_score,
        "raw_score":     raw_score,
        "grade":         grade,
        "reason":        news_reason,
        "sentiment":     sentiment,
        "hold_time":     hold_time,
        "catalysts":     catalysts,
        "risks":         risks,
        "warnings":      warnings,
        "penalties": {
            "timing":        t_pen,
            "volume":        v_pen,
            "gap":           g_pen,
            "market":        m_pen,
            "float":         f_pen,
            "intraday_move": i_pen,
            "multiday_run":  r_pen,
            "spread":        sp_pen,
            "total":         total_penalty,
        },
        "headlines":     headlines,
        "scored_at":     scored_at,
    }


# ── Background worker ─────────────────────────────────────────────────────────
def _worker(tickers: list, on_done=None):
    scores = load_scores()

    for ticker in tickers:
        existing = scores.get(ticker, {})
        # Always re-score: skip only if scored successfully within last 10 minutes
        # (prevents double-scoring if two scans run back-to-back, but ensures fresh
        # scores on every new scan session during the trading day)
        if existing.get("score") is not None and existing.get("scored_at"):
            try:
                age = (datetime.now() -
                       datetime.fromisoformat(existing["scored_at"])).total_seconds()
                if age < 600:   # 10 min — short enough to get fresh scores each scan
                    continue
            except Exception:
                pass

        result = score_ticker(ticker)
        with _lock:
            scores[ticker] = result
            _save_scores(scores)

        time.sleep(0.3)

    if on_done:
        on_done(scores)


def score_tickers_background(tickers: list, on_done=None) -> threading.Thread:
    t = threading.Thread(target=_worker, args=(tickers, on_done), daemon=True)
    t.start()
    return t