"""
NSE Unified Trading Hub — Pivot Boss & Mark Minervini SEPA
===========================================================
Combines two institutional-grade technical frameworks adapted for Indian markets (NSE)
into a single Streamlit app with a sidebar strategy selector:

1. 📊 Pivot Boss (Franklin O. Ochoa, Jr.):
   - Central Pivot Range (CPR), Expanded Floor Pivots (R1-R4 / S1-S4), Camarilla (H3-H5 / L3-L5)
   - Two-Day CPR Relationships & CPR Width Forecasting
   - Ochoa's 4 Candlestick Reversal Detectors (Wick, Extreme, Outside, Doji)
   - India Pre-Market Flight Plan (IST, India VIX, NIFTY Tue / SENSEX Thu Expiries)

2. 🚀 Minervini SEPA & VCP (Mark Minervini):
   - 8-Point Stage 2 Trend Template Screener + Universe RS Rating (1-99)
   - Quantitative VCP (T1 -> T2 -> T3) & Volume Dry-Up (VDU) Detector
   - 3-Panel Plotly SEPA Chart (Price/DMAs, Volume/50d Avg, RS Line vs NIFTY 50)
   - Staggered Selling Into Strength & Max 7-8% Stop-Loss Position Sizer
   - Broad Market NIFTY 50 Regime Health & Fundamental Checklist

Run locally:
    pip install streamlit pandas numpy plotly yfinance requests
    streamlit run nse_trading_hub.py
"""

import io
import os
import requests
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

try:
    import yfinance as yf
except ImportError:
    yf = None

# -----------------------------------------------------------------------------
# Page Config
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="NSE Unified Trading Hub",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Shared NSE Stock Universes (December 2026)
# -----------------------------------------------------------------------------
TOP_25_LIQUID_FO = [
    "RELIANCE", "HDFCBANK", "ICICIBANK", "SBIN", "INFY",
    "TCS", "BHARTIARTL", "LT", "BAJFINANCE", "AXISBANK",
    "KOTAKBANK", "ITC", "M&M", "SUNPHARMA", "TITAN",
    "MARUTI", "TATASTEEL", "JSWSTEEL", "BEL", "ETERNAL",
    "TRENT", "HAL", "INDUSINDBK", "SHRIRAMFIN", "ULTRACEMCO"
]

RECENT_2026_FO_ADDITIONS = [
    "COROMANDEL", "CUB", "DATAPATTNS", "KARURVYSYA",
    "NAVINFLUOR", "SYRMA", "APARINDS"
]

NIFTY_50_STOCKS = [
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK",
    "BAJAJ-AUTO", "BAJFINANCE", "BAJAJFINSV", "BEL", "BHARTIARTL",
    "CIPLA", "COALINDIA", "DRREDDY", "EICHERMOT", "ETERNAL",
    "GRASIM", "HCLTECH", "HDFCBANK", "HDFCLIFE", "HEROMOTOCO",
    "HINDALCO", "HINDUNILVR", "ICICIBANK", "INDUSINDBK", "INFY",
    "ITC", "JIOFIN", "JSWSTEEL", "KOTAKBANK", "LT",
    "M&M", "MARUTI", "NESTLEIND", "NTPC", "ONGC",
    "POWERGRID", "RELIANCE", "SBILIFE", "SBIN", "SHRIRAMFIN",
    "SUNPHARMA", "TATACONSUM", "TATASTEEL", "TCS", "TECHM",
    "TITAN", "TRENT", "ULTRACEMCO", "WIPRO"
]

MOMENTUM_LEADERS_WATCHLIST = [
    "HAL", "BEL", "TRENT", "DIXON", "PERSISTENT",
    "COFORGE", "POLYCAB", "CUMMINSIND", "SIEMENS", "ABB",
    "CGPOWER", "BSE", "CDSL", "MCX", "KAYNES",
    "SOLARINDS", "TIINDIA", "TVSMOTOR", "BHARATFORG", "DATAPATTNS",
    "NAVINFLUOR", "COROMANDEL", "APARINDS", "SYRMA", "TITAN"
]


@st.cache_data(ttl=3600)
def fetch_full_nse_fo_list() -> list[str]:
    url = "https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "text/csv,*/*",
        "Referer": "https://www.nseindia.com/",
    }
    try:
        resp = requests.get(url, headers=headers, timeout=10)
        resp.raise_for_status()
        df_lots = pd.read_csv(io.StringIO(resp.text))
        df_lots.columns = [c.strip().upper() for c in df_lots.columns]
        sym_col = [c for c in df_lots.columns if "SYMBOL" in c][0]
        symbols = (
            df_lots[sym_col]
            .astype(str)
            .str.strip()
            .loc[lambda s: ~s.isin(["SYMBOL", "NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50", ""])]
            .unique()
            .tolist()
        )
        if len(symbols) > 50:
            return symbols
    except Exception:
        pass
    return TOP_25_LIQUID_FO.copy()


# =============================================================================
# MODULE 1: PIVOT BOSS ENGINE (FRANKLIN OCHOA)
# =============================================================================
def compute_pivots(high: float, low: float, close: float) -> dict:
    rng = high - low
    p = (high + low + close) / 3.0
    raw_bc = (high + low) / 2.0
    raw_tc = (p - raw_bc) + p
    tc, bc = max(raw_tc, raw_bc), min(raw_tc, raw_bc)
    cpr_width_pct = ((tc - bc) / p) * 100.0 if p else 0.0

    r1 = 2 * p - low
    s1 = 2 * p - high
    r2 = p + rng
    s2 = p - rng
    r3 = r1 + rng
    s3 = s1 - rng
    r4 = r3 + (r2 - r1)
    s4 = s3 - (s1 - s2)

    h3 = close + rng * 1.1 / 4.0
    h4 = close + rng * 1.1 / 2.0
    h5 = (high / low) * close if low else close
    l3 = close - rng * 1.1 / 4.0
    l4 = close - rng * 1.1 / 2.0
    l5 = close - (h5 - close)

    return {
        "P": round(p, 2), "TC": round(tc, 2), "BC": round(bc, 2),
        "CPR_Width_%": round(cpr_width_pct, 3),
        "R1": round(r1, 2), "R2": round(r2, 2), "R3": round(r3, 2), "R4": round(r4, 2),
        "S1": round(s1, 2), "S2": round(s2, 2), "S3": round(s3, 2), "S4": round(s4, 2),
        "H3": round(h3, 2), "H4": round(h4, 2), "H5": round(h5, 2),
        "L3": round(l3, 2), "L4": round(l4, 2), "L5": round(l5, 2),
    }


def classify_two_day_cpr(today_tc: float, today_bc: float, prev_tc: float, prev_bc: float) -> str:
    tol = 0.0005 * today_tc
    if abs(today_tc - prev_tc) <= tol and abs(today_bc - prev_bc) <= tol:
        return "Unchanged Value"
    if today_bc > prev_tc:
        return "Higher Value (Bullish)"
    if today_tc < prev_bc:
        return "Lower Value (Bearish)"
    if today_tc <= prev_tc and today_bc >= prev_bc:
        return "Inside Value (Breakout)"
    if today_tc >= prev_tc and today_bc <= prev_bc:
        return "Outside Value (Sideways)"
    if today_tc > prev_tc and today_bc > prev_bc:
        return "Overlapping Higher (Mod. Bullish)"
    return "Overlapping Lower (Mod. Bearish)"


def classify_cpr_width(width_pct: float, hist_widths: pd.Series | None = None) -> str:
    if hist_widths is not None and len(hist_widths.dropna()) >= 10:
        pct_rank = (hist_widths <= width_pct).mean()
        if pct_rank <= 0.25:
            return "Narrow (Trending)"
        elif pct_rank >= 0.75:
            return "Wide (Sideways)"
        return "Normal"
    if width_pct < 0.25:
        return "Narrow (Trending)"
    elif width_pct > 0.65:
        return "Wide (Sideways)"
    return "Normal"


def generate_pivot_strategy(symbol: str, ltp: float, open_px: float, piv: dict,
                            two_day_rel: str, width_regime: str, atr14: float) -> dict:
    tc, bc, p = piv["TC"], piv["BC"], piv["P"]
    r1, r2, r3 = piv["R1"], piv["R2"], piv["R3"]
    s1, s2, s3 = piv["S1"], piv["S2"], piv["S3"]
    h3, h4, h5 = piv["H3"], piv["H4"], piv["H5"]
    l3, l4, l5 = piv["L3"], piv["L4"], piv["L5"]

    bias = "Bullish" if ltp > tc else ("Bearish" if ltp < bc else "Neutral (In CPR)")

    if "Inside Value" in two_day_rel or "Narrow" in width_regime:
        strategy = "Narrow CPR / Breakaway"
        if bias == "Bullish":
            direction = "LONG Breakout"
            entry = f"Above {h4} (or dip to {tc})"
            sl = round(bc, 2)
            t1, t2 = r2, round(max(h5, r3), 2)
        else:
            direction = "SHORT Breakdown"
            entry = f"Below {l4} (or rally to {bc})"
            sl = round(tc, 2)
            t1, t2 = s2, round(min(l5, s3), 2)
    elif "Wide" in width_regime or "Outside Value" in two_day_rel:
        strategy = "Wide CPR / Cam H3-L3 Reversion"
        if ltp >= p:
            direction = "SHORT Fade at H3"
            entry = f"Rejection at H3 ({h3})"
            sl = round(h4, 2)
            t1, t2 = p, l3
        else:
            direction = "LONG Bounce at L3"
            entry = f"Reversal at L3 ({l3})"
            sl = round(l4, 2)
            t1, t2 = p, h3
    elif "Higher" in two_day_rel or "Bullish" in two_day_rel:
        strategy = "Trending CPR Pullback"
        direction = "LONG Pullback"
        entry = f"Dip to CPR ({bc}-{tc}) / L3 ({l3})"
        sl = round(bc - 0.25 * atr14, 2)
        t1, t2 = r1, r2
    elif "Lower" in two_day_rel or "Bearish" in two_day_rel:
        strategy = "Trending CPR Pullback"
        direction = "SHORT Pullback"
        entry = f"Rally to CPR ({bc}-{tc}) / H3 ({h3})"
        sl = round(tc + 0.25 * atr14, 2)
        t1, t2 = s1, s2
    else:
        strategy = "Camarilla Range / Breakout"
        if ltp >= p:
            direction = "LONG > H4 / Fade H3"
            entry = f"Breakout > {h4} or Buy {tc}"
            sl = round(bc, 2)
            t1, t2 = r1, h5
        else:
            direction = "SHORT < L4 / Fade L3"
            entry = f"Breakdown < {l4} or Sell {bc}"
            sl = round(tc, 2)
            t1, t2 = s1, l5

    return {
        "Symbol": symbol, "LTP": round(ltp, 2), "Open": round(open_px, 2),
        "CPR (BC-TC)": f"{bc} - {tc}", "CPR_Width_%": piv["CPR_Width_%"],
        "Width_Regime": width_regime, "Context": two_day_rel, "Bias": bias,
        "Strategy": strategy, "Action": direction, "Entry_Zone": entry,
        "Stop_Loss": sl, "Target_1": t1, "Target_2": t2,
        "Cam_L3_H3": f"{l3} / {h3}", "Cam_L4_H4": f"{l4} / {h4}",
        "ATR14": round(atr14, 2), **piv,
    }


def detect_ochoa_candlesticks(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    o, h, l, c = d["Open"], d["High"], d["Low"], d["Close"]
    rng = (h - l).replace(0, np.nan)
    body = (c - o).abs()
    avg_rng = rng.rolling(20, min_periods=5).mean()
    sma10 = c.rolling(10, min_periods=5).mean()

    lower_wick = np.minimum(o, c) - l
    upper_wick = h - np.maximum(o, c)

    bull_wick = (lower_wick >= 2.5 * body) & ((c - l) / rng >= 0.65)
    bear_wick = (upper_wick >= 2.5 * body) & ((h - c) / rng >= 0.65)

    prev_rng = rng.shift(1)
    prev_body_pct = body.shift(1) / prev_rng
    prev_is_extreme = (prev_rng >= 1.8 * avg_rng.shift(1)) & (prev_body_pct >= 0.50) & (prev_body_pct <= 0.85)
    bull_extreme = prev_is_extreme & (c.shift(1) < o.shift(1)) & (c > o)
    bear_extreme = prev_is_extreme & (c.shift(1) > o.shift(1)) & (c < o)

    bull_outside = (l < l.shift(1)) & (c > h.shift(1)) & (rng >= 1.05 * avg_rng)
    bear_outside = (h > h.shift(1)) & (c < l.shift(1)) & (rng >= 1.05 * avg_rng)

    prev_doji = body.shift(1) <= 0.10 * prev_rng
    bull_doji = prev_doji & (h.shift(1) < sma10.shift(1)) & (c > h.shift(1))
    bear_doji = prev_doji & (l.shift(1) > sma10.shift(1)) & (c < l.shift(1))

    bull_labels, bear_labels = [], []
    for i in range(len(d)):
        bl, br = [], []
        if bull_wick.iloc[i]: bl.append("Wick")
        if bull_extreme.iloc[i]: bl.append("Extreme")
        if bull_outside.iloc[i]: bl.append("Outside")
        if bull_doji.iloc[i]: bl.append("Doji")
        if bear_wick.iloc[i]: br.append("Wick")
        if bear_extreme.iloc[i]: br.append("Extreme")
        if bear_outside.iloc[i]: br.append("Outside")
        if bear_doji.iloc[i]: br.append("Doji")
        bull_labels.append(", ".join(bl))
        bear_labels.append(", ".join(br))

    d["Bull_Signal"] = bull_labels
    d["Bear_Signal"] = bear_labels
    return d


@st.cache_data(ttl=900, show_spinner=False)
def scan_pivot_boss_eod(symbols: tuple[str, ...]) -> pd.DataFrame:
    if yf is None:
        return pd.DataFrame()
    tickers = [f"{s}.NS" for s in symbols]
    data = yf.download(tickers, period="45d", interval="1d", group_by="ticker", auto_adjust=False, progress=False)
    rows = []
    for sym in symbols:
        tkr = f"{sym}.NS"
        try:
            df = data[tkr].dropna() if len(tickers) > 1 else data.dropna()
            if len(df) < 15:
                continue
            high, low, close = df["High"], df["Low"], df["Close"]
            prev_close = close.shift(1)
            tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
            atr14 = float(tr.rolling(14).mean().iloc[-1])

            hist_p = (high + low + close) / 3.0
            hist_bc = (high + low) / 2.0
            hist_tc = (hist_p - hist_bc) + hist_p
            hist_widths = ((hist_tc - hist_bc).abs() / hist_p) * 100.0

            prev_row, curr_row = df.iloc[-2], df.iloc[-1]
            piv_prev = compute_pivots(float(prev_row["High"]), float(prev_row["Low"]), float(prev_row["Close"]))
            piv_next = compute_pivots(float(curr_row["High"]), float(curr_row["Low"]), float(curr_row["Close"]))
            two_day_rel = classify_two_day_cpr(piv_next["TC"], piv_next["BC"], piv_prev["TC"], piv_prev["BC"])
            width_regime = classify_cpr_width(piv_next["CPR_Width_%"], hist_widths.tail(20))

            rows.append(
                generate_pivot_strategy(sym, float(curr_row["Close"]), float(curr_row["Open"]),
                                        piv_next, two_day_rel, width_regime, atr14)
            )
        except Exception:
            continue
    return pd.DataFrame(rows)


@st.cache_data(ttl=300, show_spinner=False)
def fetch_pivot_chart_data(symbol: str, timeframe: str = "15m") -> pd.DataFrame:
    if yf is None:
        return pd.DataFrame()
    period = "5d" if timeframe in ("5m", "15m") else "3mo"
    df = yf.download(f"{symbol}.NS", period=period, interval=timeframe, auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna()
    if not df.empty and df.index.tz is not None:
        df.index = df.index.tz_convert("Asia/Kolkata")
    return df


# =============================================================================
# MODULE 2: MINERVINI SEPA & VCP ENGINE
# =============================================================================
@st.cache_data(ttl=900, show_spinner=False)
def fetch_nifty_benchmark() -> pd.DataFrame:
    if yf is None:
        return pd.DataFrame()
    df = yf.download("^NSEI", period="18mo", interval="1d", auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()


def compute_weighted_rs_raw(close: pd.Series) -> float:
    n = len(close)
    c_now = float(close.iloc[-1])

    def ret(days: int) -> float:
        idx = max(0, n - 1 - days)
        base = float(close.iloc[idx])
        return ((c_now / base) - 1.0) * 100.0 if base > 0 else 0.0

    return 0.40 * ret(63) + 0.20 * ret(126) + 0.20 * ret(189) + 0.20 * ret(252)


def evaluate_stock_sepa(symbol: str, df: pd.DataFrame, nifty_close: pd.Series,
                        min_above_low_pct: float, slope_days: int, max_stop_pct: float) -> dict | None:
    if len(df) < 220:
        return None
    close, high, low, vol = df["Close"].astype(float), df["High"].astype(float), df["Low"].astype(float), df["Volume"].astype(float)
    sma50, sma150, sma200 = close.rolling(50).mean(), close.rolling(150).mean(), close.rolling(200).mean()
    vol50 = vol.rolling(50).mean()

    ltp, s50, s150, s200 = float(close.iloc[-1]), float(sma50.iloc[-1]), float(sma150.iloc[-1]), float(sma200.iloc[-1])
    s200_prev = float(sma200.iloc[-1 - slope_days]) if len(sma200.dropna()) > slope_days else np.nan
    if any(np.isnan(x) for x in [ltp, s50, s150, s200, s200_prev]):
        return None

    lookback_52w = min(len(df), 252)
    high_52w, low_52w = float(high.tail(lookback_52w).max()), float(low.tail(lookback_52w).min())
    pct_above_low = ((ltp - low_52w) / low_52w) * 100.0 if low_52w > 0 else 0.0
    pct_from_high = ((high_52w - ltp) / high_52w) * 100.0 if high_52w > 0 else 100.0
    avg_turnover_cr = float((close.tail(20) * vol.tail(20)).mean()) / 1e7

    c1 = (ltp > s150) and (ltp > s200)
    c2 = s150 > s200
    c3 = s200 > s200_prev
    c4 = (s50 > s150) and (s50 > s200)
    c5 = ltp > s50
    c6 = pct_above_low >= min_above_low_pct
    c7 = pct_from_high <= 25.0

    rs_raw = compute_weighted_rs_raw(close)
    nifty_ret_3m = ((float(nifty_close.iloc[-1]) / float(nifty_close.iloc[-64])) - 1.0) * 100.0 if len(nifty_close) > 63 else 0.0
    stock_ret_3m = ((ltp / float(close.iloc[-64])) - 1.0) * 100.0 if len(close) > 63 else 0.0
    alpha_3m = stock_ret_3m - nifty_ret_3m

    def range_pct(w: pd.DataFrame) -> float:
        hh, ll = float(w["High"].max()), float(w["Low"].min())
        return ((hh - ll) / hh) * 100.0 if hh > 0 else 0.0

    t1, t2, t3 = range_pct(df.iloc[-45:-20]), range_pct(df.iloc[-20:-8]), range_pct(df.iloc[-8:])
    is_contracting = (t1 > t2) and (t2 > t3) and (t3 <= 12.0)

    v5 = float(vol.tail(5).mean())
    v50 = float(vol50.iloc[-1]) if not np.isnan(vol50.iloc[-1]) else 1.0
    vdu_ratio = v5 / v50 if v50 > 0 else 1.0
    today_vol_ratio = float(vol.iloc[-1]) / v50 if v50 > 0 else 1.0

    pivot_price = float(high.iloc[-15:-1].max())
    dist_to_pivot = ((pivot_price - ltp) / pivot_price) * 100.0 if pivot_price > 0 else 0.0
    tight_low = float(low.tail(8).min())
    stop_loss = max(tight_low * 0.995, pivot_price * (1.0 - max_stop_pct / 100.0))
    risk_pct = ((pivot_price - stop_loss) / pivot_price) * 100.0 if pivot_price > 0 else max_stop_pct

    low_8w, high_8w = float(low.tail(45).min()), float(high.tail(45).max())
    surge_8w = ((high_8w - low_8w) / low_8w) * 100.0 if low_8w > 0 else 0.0
    pullback_8w = ((high_8w - ltp) / high_8w) * 100.0 if high_8w > 0 else 0.0
    is_power_play = (surge_8w >= 80.0) and (pullback_8w <= 25.0)

    return {
        "Symbol": symbol, "LTP": round(ltp, 2), "SMA50": round(s50, 2), "SMA150": round(s150, 2), "SMA200": round(s200, 2),
        "Above_52W_Low_%": round(pct_above_low, 1), "From_52W_High_%": round(pct_from_high, 1),
        "Avg_Turnover_Cr": round(avg_turnover_cr, 1), "RS_Raw": rs_raw, "Alpha_3M_%": round(alpha_3m, 1),
        "C1": c1, "C2": c2, "C3": c3, "C4": c4, "C5": c5, "C6": c6, "C7": c7,
        "VCP_Shape": f"{t1:.1f}% → {t2:.1f}% → {t3:.1f}%", "Is_Contracting": is_contracting,
        "VDU_Ratio": round(vdu_ratio, 2), "Today_Vol_x": round(today_vol_ratio, 2), "Has_VDU": vdu_ratio < 0.85,
        "Pivot_Price": round(pivot_price, 2), "Dist_to_Pivot_%": round(dist_to_pivot, 2),
        "Stop_Loss": round(stop_loss, 2), "Risk_%": round(risk_pct, 2), "Power_Play": is_power_play,
    }


@st.cache_data(ttl=900, show_spinner=False)
def run_sepa_scan(symbols: tuple[str, ...], min_above_low: float, slope_days: int,
                  min_rs: int, max_stop: float) -> pd.DataFrame:
    if yf is None:
        return pd.DataFrame()
    nifty_df = fetch_nifty_benchmark()
    nifty_close = nifty_df["Close"] if not nifty_df.empty else pd.Series(dtype=float)
    tickers = [f"{s}.NS" for s in symbols]
    data = yf.download(tickers, period="18mo", interval="1d", group_by="ticker", auto_adjust=False, progress=False)

    rows = []
    for sym in symbols:
        tkr = f"{sym}.NS"
        try:
            df = data[tkr].dropna() if len(tickers) > 1 else data.dropna()
            res = evaluate_stock_sepa(sym, df, nifty_close, min_above_low, slope_days, max_stop)
            if res is not None:
                rows.append(res)
        except Exception:
            continue

    if not rows:
        return pd.DataFrame()

    out = pd.DataFrame(rows)
    out["RS_Rating"] = (out["RS_Raw"].rank(pct=True) * 98 + 1).round(0).astype(int)
    out["C8"] = out["RS_Rating"] >= min_rs
    out["TT_Score"] = out[["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"]].sum(axis=1)
    out["Stage2_Pass"] = out["TT_Score"] == 8

    statuses = []
    for _, r in out.iterrows():
        if r["Stage2_Pass"]:
            if r["LTP"] >= r["Pivot_Price"] and r["Today_Vol_x"] >= 1.4:
                statuses.append("🚀 BREAKOUT (Vol Surge)")
            elif r["Is_Contracting"] and (-2.0 <= r["Dist_to_Pivot_%"] <= 5.0):
                statuses.append("🎯 VCP CHEAT / NEAR PIVOT")
            elif r["Power_Play"]:
                statuses.append("⚡ POWER PLAY (HTF)")
            else:
                statuses.append("📈 STAGE 2 LEADER")
        elif r["TT_Score"] >= 6:
            statuses.append("👀 DEVELOPING STAGE 2")
        else:
            statuses.append("⏸️ NON-STAGE 2")

    out["Setup_Status"] = statuses
    return out.sort_values(["Stage2_Pass", "TT_Score", "RS_Rating"], ascending=[False, False, False])


@st.cache_data(ttl=600, show_spinner=False)
def fetch_single_stock_1y(symbol: str) -> pd.DataFrame:
    if yf is None:
        return pd.DataFrame()
    df = yf.download(f"{symbol}.NS", period="15mo", interval="1d", auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()


# =============================================================================
# MASTER SIDEBAR NAVIGATION
# =============================================================================
st.sidebar.title("🧭 NSE Trading Hub")
active_module = st.sidebar.radio(
    "Select Strategy Engine",
    ["📊 Pivot Boss (Ochoa — Intraday/Swing)", "🚀 Minervini SEPA & VCP (Positional)"],
    key="master_strategy_selector",
)
st.sidebar.markdown("---")


# =============================================================================
# VIEW 1: PIVOT BOSS MODULE
# =============================================================================
def render_pivot_boss():
    st.sidebar.subheader("🎯 Pivot Boss Controls")
    data_mode = st.sidebar.radio("Data Source", ["Live NSE EOD (yfinance)", "Upload / Load CSV Snapshot"], key="pb_data_mode")

    df_signals = pd.DataFrame()
    if data_mode == "Live NSE EOD (yfinance)":
        univ = st.sidebar.selectbox(
            "NSE Futures Universe",
            ["Top 25 Liquid NSE Futures (Dec 2026)", "Recent 2026 F&O Additions", "Full NSE F&O Universe (fo_mktlots.csv)", "Custom Watchlist"],
            key="pb_universe",
        )
        if univ == "Top 25 Liquid NSE Futures (Dec 2026)":
            symbols = TOP_25_LIQUID_FO
        elif univ == "Recent 2026 F&O Additions":
            symbols = RECENT_2026_FO_ADDITIONS
        elif univ == "Full NSE F&O Universe (fo_mktlots.csv)":
            symbols = fetch_full_nse_fo_list()
        else:
            raw = st.sidebar.text_area("NSE Symbols (comma-separated)", "RELIANCE, HDFCBANK, ICICIBANK, SBIN, TITAN, TCS, LT", key="pb_custom")
            symbols = [s.strip().upper() for s in raw.split(",") if s.strip()]

        if st.sidebar.button("🔄 Refresh Pivot Scan", type="primary", key="pb_refresh"):
            st.cache_data.clear()

        with st.spinner(f"Scanning {len(symbols)} NSE Futures stocks..."):
            df_signals = scan_pivot_boss_eod(tuple(symbols))
    else:
        uploaded = st.sidebar.file_uploader("Upload Pivot Boss CSV", type=["csv"], key="pb_upload")
        default_csv = "nse_futures_analysis_20261223.csv"
        if uploaded is not None:
            df_signals = pd.read_csv(uploaded)
        elif os.path.exists(default_csv):
            st.sidebar.info(f"Loaded local snapshot: `{default_csv}`")
            df_signals = pd.read_csv(default_csv)
        else:
            st.sidebar.warning("Upload a CSV generated by `nse_futures_pivot_analyzer.py`.")

    st.sidebar.markdown("---")
    st.sidebar.subheader("⚖️ Position Sizer")
    capital = st.sidebar.number_input("Trading Capital (₹)", 50_000, 50_000_000, 500_000, 50_000, key="pb_cap")
    risk_pct = st.sidebar.slider("Risk per Trade (%)", 0.25, 2.0, 1.0, 0.25, key="pb_risk")
    risk_amount = capital * (risk_pct / 100.0)
    st.sidebar.caption(f"Max Risk / Trade: **₹{risk_amount:,.0f}**")

    st.title("📊 NSE Futures Pivot Boss Dashboard")
    st.caption("India-Adapted *Secrets of a Pivot Boss* (CPR • Expanded Floor Pivots • Camarilla • Candlestick Setups)")

    t1, t2, t3 = st.tabs(["📋 F&O Strategy Scanner", "📈 Interactive Chart & Setup Lab", "✈️ Pre-Market Flight Plan (IST)"])

    with t1:
        if df_signals.empty:
            st.warning("No data loaded. Select Live NSE EOD or upload a CSV in the sidebar.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Stocks Scanned", len(df_signals))
            c2.metric("🔥 Narrow CPR (Breakout)", int(df_signals["Width_Regime"].str.contains("Narrow", na=False).sum()))
            c3.metric("🟢 Long / 🔴 Short", f"{int(df_signals['Action'].str.contains('LONG', na=False).sum())} / {int(df_signals['Action'].str.contains('SHORT', na=False).sum())}")
            c4.metric("↔️ Wide CPR (Range)", int(df_signals["Width_Regime"].str.contains("Wide", na=False).sum()))

            f1, f2, f3 = st.columns(3)
            w_opts = sorted(df_signals["Width_Regime"].dropna().unique())
            a_opts = sorted(df_signals["Action"].dropna().unique())
            w_filt = f1.multiselect("CPR Width Regime", w_opts, default=w_opts, key="pb_wfilt")
            a_filt = f2.multiselect("Action", a_opts, default=a_opts, key="pb_afilt")
            max_w = float(df_signals["CPR_Width_%"].max())
            w_cap = f3.slider("Max CPR Width (%)", 0.05, max(1.0, round(max_w + 0.1, 2)), round(max_w + 0.1, 2), 0.05, key="pb_wcap")

            filtered = df_signals[
                df_signals["Width_Regime"].isin(w_filt) & df_signals["Action"].isin(a_filt) & (df_signals["CPR_Width_%"] <= w_cap)
            ].sort_values("CPR_Width_%")

            cols = [c for c in ["Symbol", "LTP", "CPR (BC-TC)", "CPR_Width_%", "Width_Regime", "Context", "Action", "Entry_Zone", "Stop_Loss", "Target_1", "Target_2", "Cam_L3_H3", "Cam_L4_H4"] if c in filtered.columns]
            st.dataframe(filtered[cols], use_container_width=True, hide_index=True)
            st.download_button("⬇️ Download Filtered Signals CSV", filtered.to_csv(index=False).encode("utf-8"), "nse_pivot_boss_filtered.csv", "text/csv", key="pb_dl")

    with t2:
        if df_signals.empty:
            st.info("Load stocks in the Scanner tab to inspect charts.")
        else:
            col_s, col_tf, col_ov = st.columns([2, 1, 2])
            sel_sym = col_s.selectbox("Select Stock", df_signals["Symbol"].tolist(), key="pb_sym")
            sel_tf = col_tf.selectbox("Timeframe", ["15m", "5m", "1d"], index=0, key="pb_tf")
            overlays = col_ov.multiselect(
                "Overlays",
                ["CPR (TC/P/BC)", "Floor Pivots (R1-R2 / S1-S2)", "Camarilla (H3-H4 / L3-L4)", "Ochoa Candlestick Reversals"],
                default=["CPR (TC/P/BC)", "Camarilla (H3-H4 / L3-L4)", "Ochoa Candlestick Reversals"],
                key="pb_ov",
            )
            row = df_signals[df_signals["Symbol"] == sel_sym].iloc[0]

            st.subheader(f"{sel_sym} — {row['Strategy']} ({row['Action']})")
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("LTP", f"₹{row['LTP']:,.2f}")
            m2.metric("CPR Width", f"{row['CPR_Width_%']}%", row["Width_Regime"])
            m3.metric("Stop-Loss", f"₹{row['Stop_Loss']:,.2f}")
            m4.metric("Target 1 / 2", f"₹{row['Target_1']:,.2f} / ₹{row['Target_2']:,.2f}")
            rps = abs(float(row["LTP"]) - float(row["Stop_Loss"]))
            m5.metric("Suggested Qty", f"{int(risk_amount / rps) if rps > 0 else 0:,}", f"Risk/Sh: ₹{rps:.2f}")
            st.info(f"**Entry Trigger:** {row['Entry_Zone']}  |  **Context:** {row['Context']}")

            cdf = fetch_pivot_chart_data(sel_sym, sel_tf)
            if cdf.empty:
                st.warning("Could not fetch live candles via yfinance.")
            else:
                cdf = detect_ochoa_candlesticks(cdf)
                fig = go.Figure(go.Candlestick(x=cdf.index, open=cdf["Open"], high=cdf["High"], low=cdf["Low"], close=cdf["Close"], name=sel_sym))
                if "CPR (TC/P/BC)" in overlays and all(k in row for k in ("TC", "P", "BC")):
                    fig.add_hrect(y0=float(row["BC"]), y1=float(row["TC"]), fillcolor="rgba(59, 130, 246, 0.15)", line_width=0, annotation_text="CPR")
                    fig.add_hline(y=float(row["P"]), line_dash="dash", line_color="#3b82f6", annotation_text=f"P ({row['P']})")
                if "Floor Pivots (R1-R2 / S1-S2)" in overlays and all(k in row for k in ("R1", "R2", "S1", "S2")):
                    for lvl, clr in [("R2", "#ef4444"), ("R1", "#f87171"), ("S1", "#4ade80"), ("S2", "#22c55e")]:
                        fig.add_hline(y=float(row[lvl]), line_dash="dot", line_color=clr, annotation_text=f"{lvl} ({row[lvl]})")
                if "Camarilla (H3-H4 / L3-L4)" in overlays and all(k in row for k in ("H3", "H4", "L3", "L4")):
                    for lvl, clr in [("H4", "#10b981"), ("H3", "#f59e0b"), ("L3", "#f59e0b"), ("L4", "#ef4444")]:
                        fig.add_hline(y=float(row[lvl]), line_dash="dashdot", line_color=clr, annotation_text=f"{lvl} ({row[lvl]})")
                if "Ochoa Candlestick Reversals" in overlays:
                    bp, br = cdf[cdf["Bull_Signal"] != ""], cdf[cdf["Bear_Signal"] != ""]
                    if not bp.empty:
                        fig.add_trace(go.Scatter(x=bp.index, y=bp["Low"] * 0.998, mode="markers", marker=dict(symbol="triangle-up", size=11, color="#22c55e"), text=bp["Bull_Signal"], name="Bullish Reversal"))
                    if not br.empty:
                        fig.add_trace(go.Scatter(x=br.index, y=br["High"] * 1.002, mode="markers", marker=dict(symbol="triangle-down", size=11, color="#ef4444"), text=br["Bear_Signal"], name="Bearish Reversal"))
                fig.update_layout(height=620, template="plotly_dark", xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=30, b=10))
                st.plotly_chart(fig, use_container_width=True)

    with t3:
        st.subheader("✈️ India Pre-Market Flight Plan (8:45 – 9:15 AM IST)")
        ca, cb = st.columns(2)
        with ca:
            vix = st.number_input("Current India VIX", 8.0, 45.0, 13.5, 0.5, key="pb_vix")
            if vix < 12:
                st.info("**Low VIX (< 12):** Favor Camarilla H3/L3 reversals and quick targets at P or R1/S1.")
            elif vix <= 17:
                st.success("**Normal VIX (12–17):** Full Pivot Boss playbook active.")
            else:
                st.warning("**High VIX (> 18):** Use Expanded Floor Pivots (R3/R4, S3/S4) and wider 15-min ATR stops.")
            exp = st.selectbox("Session Type", ["Regular Trading Day", "NIFTY Weekly Expiry (Tuesday)", "SENSEX Weekly Expiry (Thursday)", "Monthly F&O Expiry"], key="pb_exp")
            if "Weekly Expiry" in exp:
                st.warning("**Expiry Pinning Filter:** Avoid chasing H4/L4 breakouts after 1:30 PM IST on Wide CPR days.")
        with cb:
            st.markdown("### Daily Checklist")
            st.checkbox("8:45 AM — Check GIFT Nifty gap & India VIX regime", key="pb_c1")
            st.checkbox("8:55 AM — Filter Top 5 Narrow CPR (< 0.25%) & Inside Value stocks", key="pb_c2")
            st.checkbox("9:08 AM — Compare NSE Pre-Open vs CPR & Camarilla H3/L3", key="pb_c3")
            st.checkbox("9:15 AM — Wait for first 15-min candle close on Breakaway plays", key="pb_c4")
            st.checkbox("3:15 PM — Square off intraday Trend Day positions", key="pb_c5")


# =============================================================================
# VIEW 2: MINERVINI SEPA & VCP MODULE
# =============================================================================
def render_minervini_sepa():
    st.sidebar.subheader("🚀 Minervini SEPA Controls")
    univ = st.sidebar.selectbox(
        "NSE Stock Universe",
        ["NIFTY 50 Index Stocks", "Momentum & Growth Leaders (25)", "Top 25 Liquid NSE Futures", "Full NSE F&O Universe (fo_mktlots.csv)", "Custom Watchlist"],
        key="mm_universe",
    )
    if univ == "NIFTY 50 Index Stocks":
        symbols = NIFTY_50_STOCKS
    elif univ == "Momentum & Growth Leaders (25)":
        symbols = MOMENTUM_LEADERS_WATCHLIST
    elif univ == "Top 25 Liquid NSE Futures":
        symbols = TOP_25_LIQUID_FO
    elif univ == "Full NSE F&O Universe (fo_mktlots.csv)":
        symbols = fetch_full_nse_fo_list()
    else:
        raw = st.sidebar.text_area("NSE Symbols (comma-separated)", "TRENT, BEL, HAL, TITAN, BAJFINANCE, ICICIBANK, DIXON, PERSISTENT, POLYCAB, BSE", key="mm_custom")
        symbols = [s.strip().upper() for s in raw.split(",") if s.strip()]

    st.sidebar.markdown("---")
    st.sidebar.subheader("📐 Trend Template Parameters")
    min_above_low = st.sidebar.radio("Rule 6: Min % Above 52W Low", [25.0, 30.0], index=1, horizontal=True, key="mm_low")
    slope_window = st.sidebar.selectbox("Rule 3: 200-DMA Rising Window", [("1 Month (21d)", 21), ("4 Months (84d)", 84)], format_func=lambda x: x[0], key="mm_slope")[1]
    min_rs = st.sidebar.slider("Rule 8: Min RS Rating", 60, 95, 70, 5, key="mm_rs")
    max_stop = st.sidebar.slider("Max Stop-Loss Cap (%)", 4.0, 10.0, 8.0, 0.5, key="mm_stop")
    min_turnover = st.sidebar.number_input("India Liquidity Filter (Min ₹ Cr/Day)", 0.0, 500.0, 10.0, 5.0, key="mm_liq")

    if st.sidebar.button("🔄 Refresh SEPA Scan", type="primary", key="mm_refresh"):
        st.cache_data.clear()

    with st.spinner(f"Running 8-Point Trend Template & VCP scan on {len(symbols)} NSE stocks..."):
        df_scan = run_sepa_scan(tuple(symbols), min_above_low, slope_window, min_rs, max_stop)

    st.title("🚀 NSE Mark Minervini SEPA & VCP Dashboard")
    st.caption("Stage 2 Trend Template (8 Criteria) • Volatility Contraction Pattern (VCP) • Relative Strength vs NIFTY 50")

    t1, t2, t3, t4 = st.tabs(["🏆 Stage 2 & VCP Screener", "📈 SEPA Chart & Base Lab", "⚖️ Risk & Staggered Exit Planner", "🧭 Market Regime & SEPA Checklist"])

    with t1:
        if df_scan.empty:
            st.warning("No data returned. Check internet connectivity or `yfinance` installation.")
        else:
            liq_df = df_scan[df_scan["Avg_Turnover_Cr"] >= min_turnover].copy()
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Liquid Stocks Scanned", len(liq_df))
            c2.metric("✅ Stage 2 Passers (8/8)", int(liq_df["Stage2_Pass"].sum()))
            c3.metric("🎯 Contracting VCPs", int((liq_df["Stage2_Pass"] & liq_df["Is_Contracting"]).sum()))
            c4.metric("🚀 Volume Breakouts", int(liq_df["Setup_Status"].str.contains("BREAKOUT").sum()))

            f1, f2, f3 = st.columns(3)
            only_s2 = f1.checkbox("Show Only 8/8 Stage 2 Passers", value=False, key="mm_s2")
            only_vcp = f2.checkbox("Show Only Contracting VCPs (T1 > T2 > T3)", value=False, key="mm_vcp")
            s_opts = sorted(liq_df["Setup_Status"].unique().tolist())
            sel_s = f3.multiselect("Setup Status", s_opts, default=s_opts, key="mm_stat")

            view = liq_df[liq_df["Setup_Status"].isin(sel_s)]
            if only_s2: view = view[view["Stage2_Pass"]]
            if only_vcp: view = view[view["Is_Contracting"]]

            cols = ["Symbol", "LTP", "TT_Score", "Setup_Status", "RS_Rating", "Alpha_3M_%", "VCP_Shape", "VDU_Ratio", "Pivot_Price", "Dist_to_Pivot_%", "Stop_Loss", "Risk_%", "From_52W_High_%", "Above_52W_Low_%", "Avg_Turnover_Cr"]
            st.dataframe(view[cols], use_container_width=True, hide_index=True)
            st.download_button("⬇️ Download SEPA Watchlist (CSV)", view[cols].to_csv(index=False).encode("utf-8"), "nse_minervini_sepa_watchlist.csv", "text/csv", key="mm_dl")

    with t2:
        if df_scan.empty:
            st.info("Run the screener first to inspect charts.")
        else:
            sel_sym = st.selectbox("Select Stock for SEPA Deep-Dive", df_scan["Symbol"].tolist(), key="mm_sym")
            row = df_scan[df_scan["Symbol"] == sel_sym].iloc[0]
            st.subheader(f"{sel_sym} — {row['Setup_Status']} (Score: {row['TT_Score']}/8)")

            r1, r2, r3, r4 = st.columns(4)
            r1.markdown(f"{'✅' if row['C1'] else '❌'} **1. Price > 150 & 200 DMA**")
            r1.markdown(f"{'✅' if row['C5'] else '❌'} **5. Price > 50 DMA**")
            r2.markdown(f"{'✅' if row['C2'] else '❌'} **2. 150 DMA > 200 DMA**")
            r2.markdown(f"{'✅' if row['C6'] else '❌'} **6. ≥ {min_above_low:.0f}% Above 52W Low** ({row['Above_52W_Low_%']}%)")
            r3.markdown(f"{'✅' if row['C3'] else '❌'} **3. 200 DMA Rising**")
            r3.markdown(f"{'✅' if row['C7'] else '❌'} **7. Within 25% of 52W High** (-{row['From_52W_High_%']}%)")
            r4.markdown(f"{'✅' if row['C4'] else '❌'} **4. 50 DMA > 150 & 200 DMA**")
            r4.markdown(f"{'✅' if row['C8'] else '❌'} **8. RS Rating ≥ {min_rs}** (RS: {row['RS_Rating']})")

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("LTP", f"₹{row['LTP']:,.2f}")
            m2.metric("Pivot Breakout", f"₹{row['Pivot_Price']:,.2f}", f"{row['Dist_to_Pivot_%']}% away")
            m3.metric("Suggested Stop", f"₹{row['Stop_Loss']:,.2f}", f"-{row['Risk_%']}% risk")
            m4.metric("VCP Contraction", row["VCP_Shape"])
            m5.metric("Volume Dry-Up (5d/50d)", f"{row['VDU_Ratio']}x", "Dry-Up ✅" if row["Has_VDU"] else "Normal")

            sdf, ndf = fetch_single_stock_1y(sel_sym), fetch_nifty_benchmark()
            if not sdf.empty:
                sdf["SMA50"], sdf["SMA150"], sdf["SMA200"] = sdf["Close"].rolling(50).mean(), sdf["Close"].rolling(150).mean(), sdf["Close"].rolling(200).mean()
                sdf["VOL50"] = sdf["Volume"].rolling(50).mean()
                pdf = sdf.tail(160).copy()

                fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.60, 0.20, 0.20],
                                    subplot_titles=(f"{sel_sym} Daily Price & SEPA Moving Averages", "Volume & 50-Day Avg", "Relative Strength (RS) Line vs NIFTY 50"))
                fig.add_trace(go.Candlestick(x=pdf.index, open=pdf["Open"], high=pdf["High"], low=pdf["Low"], close=pdf["Close"], name="Price"), row=1, col=1)
                fig.add_trace(go.Scatter(x=pdf.index, y=pdf["SMA50"], line=dict(color="#38bdf8", width=1.6), name="50 DMA"), row=1, col=1)
                fig.add_trace(go.Scatter(x=pdf.index, y=pdf["SMA150"], line=dict(color="#f59e0b", width=1.6), name="150 DMA"), row=1, col=1)
                fig.add_trace(go.Scatter(x=pdf.index, y=pdf["SMA200"], line=dict(color="#ef4444", width=1.8), name="200 DMA"), row=1, col=1)
                fig.add_hline(y=float(row["Pivot_Price"]), line_dash="dash", line_color="#22c55e", annotation_text=f"Pivot ₹{row['Pivot_Price']}", row=1, col=1)
                fig.add_hline(y=float(row["Stop_Loss"]), line_dash="dot", line_color="#ef4444", annotation_text=f"Stop ₹{row['Stop_Loss']}", row=1, col=1)

                vclr = np.where(pdf["Close"] >= pdf["Open"], "#22c55e", "#ef4444")
                fig.add_trace(go.Bar(x=pdf.index, y=pdf["Volume"], marker_color=vclr, name="Volume", opacity=0.75), row=2, col=1)
                fig.add_trace(go.Scatter(x=pdf.index, y=pdf["VOL50"], line=dict(color="#eab308", width=1.5), name="50d Avg Vol"), row=2, col=1)

                if not ndf.empty:
                    aligned = pd.concat([pdf["Close"].rename("S"), ndf["Close"].rename("N")], axis=1).dropna()
                    if not aligned.empty:
                        rs_norm = (aligned["S"] / aligned["N"])
                        rs_norm = (rs_norm / rs_norm.iloc[0]) * 100.0
                        fig.add_trace(go.Scatter(x=aligned.index, y=rs_norm, line=dict(color="#a855f7", width=2.0), name="RS vs NIFTY 50"), row=3, col=1)

                fig.update_layout(height=760, template="plotly_dark", xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=35, b=10))
                st.plotly_chart(fig, use_container_width=True)

    with t3:
        st.subheader("⚖️ Minervini Position Sizing & Staggered Exit Calculator")
        col1, col2 = st.columns(2)
        with col1:
            cap = st.number_input("Total Trading Capital (₹)", 50_000, 100_000_000, 1_000_000, 50_000, key="mm_cap")
            acct_risk = st.slider("Account Equity Risk per Trade (%)", 0.25, 2.5, 1.0, 0.25, key="mm_arisk")
            max_pos = st.slider("Max Position Size (% of Portfolio)", 5.0, 30.0, 20.0, 2.5, key="mm_mpos")
        with col2:
            def_e = float(df_scan.iloc[0]["Pivot_Price"]) if not df_scan.empty else 1000.0
            def_s = float(df_scan.iloc[0]["Stop_Loss"]) if not df_scan.empty else 940.0
            entry_px = st.number_input("Planned Entry / Pivot Price (₹)", 1.0, value=def_e, step=1.0, key="mm_epx")
            sl_px = st.number_input("Stop-Loss Price (₹)", 0.5, value=min(def_s, entry_px * 0.95), step=1.0, key="mm_spx")

        rps = max(0.01, entry_px - sl_px)
        s_pct = (rps / entry_px) * 100.0
        qty = min(int((cap * (acct_risk / 100.0)) / rps), int((cap * (max_pos / 100.0)) / entry_px))
        if s_pct > 8.0:
            st.error(f"⚠️ Stop distance is **{s_pct:.2f}%** — exceeds Minervini's 7–8% maximum stop-loss rule!")
        else:
            st.success(f"✅ Stop distance is **{s_pct:.2f}%** — within Minervini's strict risk threshold.")

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Position Size (Qty)", f"{qty:,} shares")
        k2.metric("Capital Deployed", f"₹{qty * entry_px:,.0f}", f"{(qty * entry_px / cap) * 100:.1f}% of Equity")
        k3.metric("Actual ₹ Risk", f"₹{qty * rps:,.0f}", f"{(qty * rps / cap) * 100:.2f}% of Equity")
        k4.metric("Risk / Share", f"₹{rps:,.2f}")

        plan_df = pd.DataFrame([
            {"Milestone": "Breakeven Trigger (+1.5R)", "Target Price (₹)": round(entry_px + 1.5 * rps, 2), "Gain (%)": round(1.5 * s_pct, 1), "Action": "Raise stop-loss to Breakeven"},
            {"Milestone": "Trim 1/3 Into Strength (+2.0R)", "Target Price (₹)": round(entry_px + 2.0 * rps, 2), "Gain (%)": round(2.0 * s_pct, 1), "Action": f"Sell {qty // 3:,} shares; lock partial profit"},
            {"Milestone": "Trim 1/3 Into Strength (+3.0R)", "Target Price (₹)": round(entry_px + 3.0 * rps, 2), "Gain (%)": round(3.0 * s_pct, 1), "Action": f"Sell {qty // 3:,} shares; trail stop under 20 DMA"},
            {"Milestone": "Core Runner (+5.0R+)", "Target Price (₹)": round(entry_px + 5.0 * rps, 2), "Gain (%)": round(5.0 * s_pct, 1), "Action": f"Hold remaining {qty - 2 * (qty // 3):,} shares until close < 50 DMA"},
        ])
        st.dataframe(plan_df, use_container_width=True, hide_index=True)

    with t4:
        st.subheader("🧭 Broad Market Health (NIFTY 50 Regime)")
        ndf = fetch_nifty_benchmark()
        if not ndf.empty and len(ndf) >= 200:
            nc = ndf["Close"]
            n_ltp, n_50, n_150, n_200 = float(nc.iloc[-1]), float(nc.rolling(50).mean().iloc[-1]), float(nc.rolling(150).mean().iloc[-1]), float(nc.rolling(200).mean().iloc[-1])
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("NIFTY 50 Spot", f"{n_ltp:,.2f}")
            b2.metric("vs 50 DMA", f"{((n_ltp / n_50) - 1) * 100:+.2f}%")
            b3.metric("vs 150 DMA", f"{((n_ltp / n_150) - 1) * 100:+.2f}%")
            b4.metric("vs 200 DMA", f"{((n_ltp / n_200) - 1) * 100:+.2f}%")
            if n_ltp > n_50 and n_50 > n_150 > n_200:
                st.success("**Confirmed Stage 2 Market Uptrend:** Full position sizing allowed on VCP breakouts.")
            elif n_ltp > n_200:
                st.warning("**Choppy / Transitional Market:** Use half position sizes and tighter stops.")
            else:
                st.error("**Market Correction (< 200 DMA):** Preserve capital, stay predominantly in cash.")

        st.markdown("---")
        st.subheader("📋 Pre-Trade SEPA Fundamental & Catalyst Checklist")
        cf1, cf2 = st.columns(2)
        with cf1:
            st.checkbox("Quarterly EPS growth accelerating (YoY ≥ 25%)", key="mm_f1")
            st.checkbox("Quarterly Revenue growth accelerating alongside EPS", key="mm_f2")
            st.checkbox("Operating Profit Margin (OPM) expanding", key="mm_f3")
        with cf2:
            st.checkbox("Clear Catalyst (new product, capex, order book, sector re-rating)", key="mm_f4")
            st.checkbox("Institutional accumulation (FII/DII rising or high-vol up-days)", key="mm_f5")
            st.checkbox("No upper/lower circuit freeze risk (steady daily NSE turnover)", key="mm_f6")


# =============================================================================
# ROUTER
# =============================================================================
if active_module.startswith("📊"):
    render_pivot_boss()
else:
    render_minervini_sepa()
