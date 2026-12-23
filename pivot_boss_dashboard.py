"""
NSE Futures Pivot Boss — Interactive Streamlit Dashboard
========================================================
Based on Franklin O. Ochoa, Jr.'s "Secrets of a Pivot Boss", adapted for Indian markets (NSE F&O).

Features:
- Live NSE EOD Scanner (yfinance) + Offline CSV Loader (works with nse_futures_analysis_*.csv)
- Auto-updated NSE F&O Universe (Top 25 Liquid Dec 2026, Late-2026 Additions, or full fo_mktlots.csv)
- Interactive Watchlist with CPR Width %, Two-Day Relationships, and India-adapted Entry/Exit plans
- Deep-Dive Plotly Candlestick Chart (Daily & 15-min Intraday) with:
    * Shaded Central Pivot Range (TC, P, BC)
    * Expanded Floor Pivots (R1-R3, S1-S3)
    * Camarilla Equation Levels (H3-H5, L3-L5)
    * Ochoa's 4 Candlestick Reversal Detectors (Wick, Extreme, Outside, Doji)
- Built-in Position Sizing & Risk-Reward Calculator (₹ Capital & Risk %)
- Pre-Market Flight Plan & India VIX / Expiry Regime Guide (NIFTY Tue / SENSEX Thu)

Run locally:
    pip install streamlit pandas numpy plotly yfinance requests
    streamlit run pivot_boss_dashboard.py
"""

import io
import os
import requests
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    import yfinance as yf
except ImportError:
    yf = None

# -----------------------------------------------------------------------------
# Page Config & Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="NSE Pivot Boss Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Curated December 2026 NSE F&O Lists
# -----------------------------------------------------------------------------
TOP_NSE_FUTURES_DEC_2026 = [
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


# -----------------------------------------------------------------------------
# Core Pivot Boss Math & Strategy Engine
# -----------------------------------------------------------------------------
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
    return TOP_NSE_FUTURES_DEC_2026.copy()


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


def generate_strategy(symbol: str, ltp: float, open_px: float, piv: dict,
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
        "Symbol": symbol,
        "LTP": round(ltp, 2),
        "Open": round(open_px, 2),
        "CPR (BC-TC)": f"{bc} - {tc}",
        "CPR_Width_%": piv["CPR_Width_%"],
        "Width_Regime": width_regime,
        "Context": two_day_rel,
        "Bias": bias,
        "Strategy": strategy,
        "Action": direction,
        "Entry_Zone": entry,
        "Stop_Loss": sl,
        "Target_1": t1,
        "Target_2": t2,
        "Cam_L3_H3": f"{l3} / {h3}",
        "Cam_L4_H4": f"{l4} / {h4}",
        "ATR14": round(atr14, 2),
        **piv,
    }


def detect_ochoa_candlesticks(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detects Franklin Ochoa's 4 Candlestick Reversal Setups (Chapter 2):
    - Wick Reversal (wick >= 2.5x body, close in top/bottom 35%)
    - Extreme Reversal (bar range >= 1.8x avg range, body 50-85%, opposing next candle)
    - Outside Reversal (L < L[1] & C > H[1] for Bullish; H > H[1] & C < L[1] for Bearish)
    - Doji Reversal (|C - O| <= 10% range, trend vs SMA10, next-bar close confirmation)
    """
    d = df.copy()
    o, h, l, c = d["Open"], d["High"], d["Low"], d["Close"]
    rng = (h - l).replace(0, np.nan)
    body = (c - o).abs()
    avg_rng = rng.rolling(20, min_periods=5).mean()
    sma10 = c.rolling(10, min_periods=5).mean()

    lower_wick = np.minimum(o, c) - l
    upper_wick = h - np.maximum(o, c)

    # 1. Wick Reversal
    bull_wick = (lower_wick >= 2.5 * body) & ((c - l) / rng >= 0.65)
    bear_wick = (upper_wick >= 2.5 * body) & ((h - c) / rng >= 0.65)

    # 2. Extreme Reversal (confirmed on bar i after extreme bar i-1)
    prev_rng = rng.shift(1)
    prev_body_pct = (body.shift(1) / prev_rng)
    prev_is_extreme = (prev_rng >= 1.8 * avg_rng.shift(1)) & (prev_body_pct >= 0.50) & (prev_body_pct <= 0.85)
    bull_extreme = prev_is_extreme & (c.shift(1) < o.shift(1)) & (c > o)
    bear_extreme = prev_is_extreme & (c.shift(1) > o.shift(1)) & (c < o)

    # 3. Outside Reversal
    bull_outside = (l < l.shift(1)) & (c > h.shift(1)) & (rng >= 1.05 * avg_rng)
    bear_outside = (h > h.shift(1)) & (c < l.shift(1)) & (rng >= 1.05 * avg_rng)

    # 4. Doji Reversal (confirmed on bar i after doji bar i-1)
    prev_doji = (body.shift(1) <= 0.10 * prev_rng)
    bull_doji = prev_doji & (h.shift(1) < sma10.shift(1)) & (c > h.shift(1))
    bear_doji = prev_doji & (l.shift(1) > sma10.shift(1)) & (c < l.shift(1))

    bull_labels = []
    bear_labels = []
    for i in range(len(d)):
        bl = []
        br = []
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
def scan_nse_eod(symbols: tuple[str, ...]) -> pd.DataFrame:
    if yf is None:
        st.error("yfinance is not installed. Run `pip install yfinance`.")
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
            tr = pd.concat([
                high - low,
                (high - prev_close).abs(),
                (low - prev_close).abs(),
            ], axis=1).max(axis=1)
            atr14 = float(tr.rolling(14).mean().iloc[-1])

            hist_p = (high + low + close) / 3.0
            hist_bc = (high + low) / 2.0
            hist_tc = (hist_p - hist_bc) + hist_p
            hist_widths = ((hist_tc - hist_bc).abs() / hist_p) * 100.0

            prev_row = df.iloc[-2]
            curr_row = df.iloc[-1]

            piv_prev = compute_pivots(float(prev_row["High"]), float(prev_row["Low"]), float(prev_row["Close"]))
            piv_next = compute_pivots(float(curr_row["High"]), float(curr_row["Low"]), float(curr_row["Close"]))

            two_day_rel = classify_two_day_cpr(piv_next["TC"], piv_next["BC"], piv_prev["TC"], piv_prev["BC"])
            width_regime = classify_cpr_width(piv_next["CPR_Width_%"], hist_widths.tail(20))

            rows.append(
                generate_strategy(
                    symbol=sym,
                    ltp=float(curr_row["Close"]),
                    open_px=float(curr_row["Open"]),
                    piv=piv_next,
                    two_day_rel=two_day_rel,
                    width_regime=width_regime,
                    atr14=atr14,
                )
            )
        except Exception:
            continue

    return pd.DataFrame(rows)


@st.cache_data(ttl=300, show_spinner=False)
def fetch_chart_data(symbol: str, timeframe: str = "15m") -> pd.DataFrame:
    if yf is None:
        return pd.DataFrame()
    tkr = f"{symbol}.NS"
    period = "5d" if timeframe in ("5m", "15m") else "3mo"
    df = yf.download(tkr, period=period, interval=timeframe, auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna()
    if not df.empty and df.index.tz is not None:
        df.index = df.index.tz_convert("Asia/Kolkata")
    return df


# -----------------------------------------------------------------------------
# Sidebar Configuration
# -----------------------------------------------------------------------------
st.sidebar.title("🎯 Pivot Boss Controls")
data_mode = st.sidebar.radio(
    "Data Source",
    ["Live NSE EOD (yfinance)", "Upload / Load CSV Snapshot"],
    index=0,
)

df_signals = pd.DataFrame()

if data_mode == "Live NSE EOD (yfinance)":
    universe_choice = st.sidebar.selectbox(
        "NSE Futures Universe",
        [
            "Top 25 Liquid NSE Futures (Dec 2026)",
            "Recent 2026 F&O Additions",
            "Full NSE F&O Universe (fo_mktlots.csv)",
            "Custom Watchlist",
        ],
    )
    if universe_choice == "Top 25 Liquid NSE Futures (Dec 2026)":
        symbols = TOP_NSE_FUTURES_DEC_2026
    elif universe_choice == "Recent 2026 F&O Additions":
        symbols = RECENT_2026_FO_ADDITIONS
    elif universe_choice == "Full NSE F&O Universe (fo_mktlots.csv)":
        symbols = fetch_full_nse_fo_list()
    else:
        raw_syms = st.sidebar.text_area(
            "Enter NSE Symbols (comma-separated)",
            "RELIANCE, HDFCBANK, ICICIBANK, SBIN, TITAN, TCS, LT",
        )
        symbols = [s.strip().upper() for s in raw_syms.split(",") if s.strip()]

    if st.sidebar.button("🔄 Refresh Live Scan", type="primary"):
        st.cache_data.clear()

    with st.spinner(f"Scanning {len(symbols)} NSE Futures stocks..."):
        df_signals = scan_nse_eod(tuple(symbols))
else:
    uploaded = st.sidebar.file_uploader("Upload Pivot Boss CSV", type=["csv"])
    default_csv = "nse_futures_analysis_20261223.csv"
    if uploaded is not None:
        df_signals = pd.read_csv(uploaded)
    elif os.path.exists(default_csv):
        st.sidebar.info(f"Loaded local snapshot: `{default_csv}`")
        df_signals = pd.read_csv(default_csv)
    else:
        st.sidebar.warning("Upload a CSV generated by `nse_futures_pivot_analyzer.py`.")

# Risk & Sizing Sidebar Inputs
st.sidebar.markdown("---")
st.sidebar.subheader("⚖️ Position Sizer")
capital = st.sidebar.number_input("Trading Capital (₹)", min_value=50_000, max_value=50_000_000, value=500_000, step=50_000)
risk_pct = st.sidebar.slider("Risk per Trade (%)", min_value=0.25, max_value=2.0, value=1.0, step=0.25)
risk_amount = capital * (risk_pct / 100.0)
st.sidebar.caption(f"Max Risk / Trade: **₹{risk_amount:,.0f}**")

# -----------------------------------------------------------------------------
# Main Header & Tabs
# -----------------------------------------------------------------------------
st.title("📊 NSE Futures Pivot Boss Dashboard")
st.caption("India-Adapted Framework from *Secrets of a Pivot Boss* (CPR • Expanded Floor Pivots • Camarilla • Candlestick Setups)")

tab_scanner, tab_chart, tab_flight = st.tabs([
    "📋 F&O Strategy Scanner",
    "📈 Interactive Chart & Setup Lab",
    "✈️ Pre-Market Flight Plan (IST)",
])

# -----------------------------------------------------------------------------
# TAB 1: Watchlist & Strategy Scanner
# -----------------------------------------------------------------------------
with tab_scanner:
    if df_signals.empty:
        st.warning("No data loaded yet. Select Live NSE EOD or upload a CSV in the sidebar.")
    else:
        # KPI Cards
        c1, c2, c3, c4 = st.columns(4)
        narrow_cnt = df_signals["Width_Regime"].str.contains("Narrow", na=False).sum()
        wide_cnt = df_signals["Width_Regime"].str.contains("Wide", na=False).sum()
        long_cnt = df_signals["Action"].str.contains("LONG", na=False).sum()
        short_cnt = df_signals["Action"].str.contains("SHORT", na=False).sum()

        c1.metric("Stocks Scanned", len(df_signals))
        c2.metric("🔥 Narrow CPR (Breakout)", int(narrow_cnt))
        c3.metric("🟢 Long / 🔴 Short Bias", f"{int(long_cnt)} / {int(short_cnt)}")
        c4.metric("↔️ Wide CPR (Range)", int(wide_cnt))

        # Filters
        f1, f2, f3 = st.columns(3)
        width_filter = f1.multiselect(
            "Filter by CPR Width Regime",
            options=sorted(df_signals["Width_Regime"].dropna().unique()),
            default=sorted(df_signals["Width_Regime"].dropna().unique()),
        )
        action_filter = f2.multiselect(
            "Filter by Action",
            options=sorted(df_signals["Action"].dropna().unique()),
            default=sorted(df_signals["Action"].dropna().unique()),
        )
        max_width = float(df_signals["CPR_Width_%"].max()) if not df_signals.empty else 2.0
        width_cap = f3.slider("Max CPR Width (%)", 0.05, max(1.0, round(max_width + 0.1, 2)), round(max_width + 0.1, 2), 0.05)

        filtered = df_signals[
            df_signals["Width_Regime"].isin(width_filter)
            & df_signals["Action"].isin(action_filter)
            & (df_signals["CPR_Width_%"] <= width_cap)
        ].sort_values("CPR_Width_%")

        display_cols = [
            "Symbol", "LTP", "CPR (BC-TC)", "CPR_Width_%", "Width_Regime",
            "Context", "Action", "Entry_Zone", "Stop_Loss", "Target_1", "Target_2",
            "Cam_L3_H3", "Cam_L4_H4"
        ]
        avail_cols = [c for c in display_cols if c in filtered.columns]

        st.dataframe(filtered[avail_cols], use_container_width=True, hide_index=True)

        csv_bytes = filtered.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Filtered Signals CSV",
            data=csv_bytes,
            file_name="nse_pivot_boss_filtered.csv",
            mime="text/csv",
        )

# -----------------------------------------------------------------------------
# TAB 2: Interactive Plotly Chart & Candlestick Reversal Detector
# -----------------------------------------------------------------------------
with tab_chart:
    if df_signals.empty:
        st.info("Load stocks in the Scanner tab to inspect charts.")
    else:
        col_sel, col_tf, col_ov = st.columns([2, 1, 2])
        sel_sym = col_sel.selectbox("Select NSE Futures Stock", df_signals["Symbol"].tolist())
        sel_tf = col_tf.selectbox("Chart Timeframe", ["15m", "5m", "1d"], index=0)
        overlays = col_ov.multiselect(
            "Pivot & Setup Overlays",
            ["CPR (TC/P/BC)", "Floor Pivots (R1-R2 / S1-S2)", "Camarilla (H3-H4 / L3-L4)", "Ochoa Candlestick Reversals"],
            default=["CPR (TC/P/BC)", "Camarilla (H3-H4 / L3-L4)", "Ochoa Candlestick Reversals"],
        )

        row = df_signals[df_signals["Symbol"] == sel_sym].iloc[0]

        # Trade Card + Position Sizer
        st.subheader(f"{sel_sym} — {row['Strategy']} ({row['Action']})")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("LTP", f"₹{row['LTP']:,.2f}")
        m2.metric("CPR Width", f"{row['CPR_Width_%']}%", row["Width_Regime"])
        m3.metric("Stop-Loss", f"₹{row['Stop_Loss']:,.2f}")
        m4.metric("Target 1 / 2", f"₹{row['Target_1']:,.2f} / ₹{row['Target_2']:,.2f}")

        risk_per_share = abs(float(row["LTP"]) - float(row["Stop_Loss"]))
        est_qty = int(risk_amount / risk_per_share) if risk_per_share > 0 else 0
        m5.metric("Suggested Equity Qty", f"{est_qty:,}", f"Risk/Sh: ₹{risk_per_share:.2f}")
        st.info(f"**Entry Trigger:** {row['Entry_Zone']}  |  **Context:** {row['Context']}")

        # Fetch live candles for Plotly
        chart_df = fetch_chart_data(sel_sym, sel_tf)
        if chart_df.empty:
            st.warning("Could not fetch live candles via yfinance right now (check internet connection or yfinance installation).")
        else:
            chart_df = detect_ochoa_candlesticks(chart_df)
            fig = go.Figure()

            fig.add_trace(
                go.Candlestick(
                    x=chart_df.index,
                    open=chart_df["Open"],
                    high=chart_df["High"],
                    low=chart_df["Low"],
                    close=chart_df["Close"],
                    name=sel_sym,
                )
            )

            # Plot Pivot Overlays if numeric columns exist
            if "CPR (TC/P/BC)" in overlays and all(k in row for k in ("TC", "P", "BC")):
                fig.add_hrect(
                    y0=float(row["BC"]), y1=float(row["TC"]),
                    fillcolor="rgba(59, 130, 246, 0.15)", line_width=0,
                    annotation_text="CPR", annotation_position="top left",
                )
                fig.add_hline(y=float(row["P"]), line_dash="dash", line_color="#3b82f6", annotation_text=f"P ({row['P']})")

            if "Floor Pivots (R1-R2 / S1-S2)" in overlays and all(k in row for k in ("R1", "R2", "S1", "S2")):
                for lvl, clr in [("R2", "#ef4444"), ("R1", "#f87171"), ("S1", "#4ade80"), ("S2", "#22c55e")]:
                    fig.add_hline(y=float(row[lvl]), line_dash="dot", line_color=clr, annotation_text=f"{lvl} ({row[lvl]})")

            if "Camarilla (H3-H4 / L3-L4)" in overlays and all(k in row for k in ("H3", "H4", "L3", "L4")):
                for lvl, clr in [("H4", "#10b981"), ("H3", "#f59e0b"), ("L3", "#f59e0b"), ("L4", "#ef4444")]:
                    fig.add_hline(y=float(row[lvl]), line_dash="dashdot", line_color=clr, annotation_text=f"{lvl} ({row[lvl]})")

            if "Ochoa Candlestick Reversals" in overlays:
                bull_pts = chart_df[chart_df["Bull_Signal"] != ""]
                bear_pts = chart_df[chart_df["Bear_Signal"] != ""]
                if not bull_pts.empty:
                    fig.add_trace(
                        go.Scatter(
                            x=bull_pts.index,
                            y=bull_pts["Low"] * 0.998,
                            mode="markers",
                            marker=dict(symbol="triangle-up", size=11, color="#22c55e"),
                            text=bull_pts["Bull_Signal"],
                            hovertemplate="<b>Bullish Reversal:</b> %{text}<br>Price: %{y:.2f}<extra></extra>",
                            name="Bullish Reversal",
                        )
                    )
                if not bear_pts.empty:
                    fig.add_trace(
                        go.Scatter(
                            x=bear_pts.index,
                            y=bear_pts["High"] * 1.002,
                            mode="markers",
                            marker=dict(symbol="triangle-down", size=11, color="#ef4444"),
                            text=bear_pts["Bear_Signal"],
                            hovertemplate="<b>Bearish Reversal:</b> %{text}<br>Price: %{y:.2f}<extra></extra>",
                            name="Bearish Reversal",
                        )
                    )

            fig.update_layout(
                height=620,
                template="plotly_dark",
                xaxis_rangeslider_visible=False,
                margin=dict(l=10, r=10, t=30, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig, use_container_width=True)

# -----------------------------------------------------------------------------
# TAB 3: India Pre-Market Flight Plan
# -----------------------------------------------------------------------------
with tab_flight:
    st.subheader("✈️ India Pre-Market Flight Plan (8:45 – 9:15 AM IST)")
    col_a, col_b = st.columns(2)
    with col_a:
        vix_val = st.number_input("Current India VIX", min_value=8.0, max_value=45.0, value=13.5, step=0.5)
        if vix_val < 12:
            st.info("**Low VIX Regime (< 12):** Expect compressed ranges. Favor Camarilla H3/L3 reversals and book profits early at Central Pivot (P) or R1/S1.")
        elif vix_val <= 17:
            st.success("**Normal VIX Regime (12–17):** Full Pivot Boss playbook active (Narrow CPR Breakaways + Trending Pullbacks).")
        else:
            st.warning("**High VIX Regime (> 18):** Use Expanded Floor Pivots (R3/R4, S3/S4) for targets and wider 15-min ATR trailing stops.")

        expiry_day = st.selectbox("Session Type", ["Regular Trading Day", "NIFTY Weekly Expiry (Tuesday)", "SENSEX Weekly Expiry (Thursday)", "Monthly F&O Expiry"])
        if "Weekly Expiry" in expiry_day:
            st.warning("**Expiry Pinning Filter:** Avoid chasing H4/L4 breakouts after 1:30 PM IST on Wide CPR days; default to H3/L3 fades unless Narrow CPR triggers short-covering.")

    with col_b:
        st.markdown("### Daily Checklist")
        st.checkbox("8:45 AM — Check GIFT Nifty gap & India VIX regime")
        st.checkbox("8:55 AM — Filter Top 5 Narrow CPR (< 0.25%) & Inside Value stocks")
        st.checkbox("9:08 AM — Compare NSE Pre-Open price vs. CPR & Camarilla H3/L3 (Acceptance vs. Rejection)")
        st.checkbox("9:15 AM — Wait for first 15-min candle close before entering Breakaway plays")
        st.checkbox("3:15 PM — Square off intraday Trend Day positions (Session Boundary Stop)")
