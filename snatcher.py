import argparse
import hashlib
import hmac
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from alpaca.data.historical.option import OptionHistoricalDataClient
from alpaca.data.historical.screener import ScreenerClient
from alpaca.data.historical.stock import StockBarsRequest, StockHistoricalDataClient
from alpaca.data.requests import (
    MostActivesRequest,
    OptionBarsRequest,
    OptionChainRequest,
)
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import AssetStatus
from alpaca.trading.requests import GetOptionContractsRequest

ENV_PATH = Path(__file__).with_name(".env")
load_dotenv(ENV_PATH, override=True)

st.set_page_config(page_title="Options Top Gainers Snatcher", page_icon="🎯", layout="wide")

DEFAULT_FALLBACK_TICKERS = [
    "SPY", "QQQ", "IWM", "SMH", "XLF", "NVDA", "TSLA", "AMD",
    "AAPL", "MSFT", "META", "AMZN", "PLTR", "SOFI", "COIN", "MSTR",
]

TIER_RANK = {"MATCH": 0, "NEAR_MATCH": 1, "SKIP": 2}


def _get_secret_or_env(name: str) -> str:
    val = os.getenv(name, "").strip()
    if val:
        return val
    try:
        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:
        pass
    return ""


def _verify_password(entered: str) -> tuple[bool, str]:
    """Verify against APP_PASSWORD_SHA256 (preferred) or APP_PASSWORD."""
    expected_hash = _get_secret_or_env("APP_PASSWORD_SHA256").lower()
    expected_plain = _get_secret_or_env("APP_PASSWORD")

    if expected_hash:
        entered_hash = hashlib.sha256(entered.encode("utf-8")).hexdigest().lower()
        return hmac.compare_digest(entered_hash, expected_hash), ""

    if expected_plain:
        return hmac.compare_digest(entered, expected_plain), ""

    return False, (
        "No password configured. Set `APP_PASSWORD` or `APP_PASSWORD_SHA256` "
        "in `.env`, environment variables, or Streamlit Secrets."
    )


def require_password() -> None:
    """Block access to the app until a valid password is entered."""
    if st.session_state.get("auth_ok") is True:
        return

    st.title("🎯 Options Top Gainers Snatcher")
    st.caption("Authentication required.")

    with st.form("password_gate", clear_on_submit=False):
        pwd = st.text_input("Password", type="password", placeholder="Enter password")
        submitted = st.form_submit_button("Unlock", type="primary")

    if not submitted:
        st.stop()

    ok, config_err = _verify_password(pwd)
    if config_err:
        st.error(config_err)
        st.stop()

    if ok:
        st.session_state["auth_ok"] = True
        st.rerun()
    else:
        st.error("Invalid password.")
        st.stop()


def get_credentials() -> tuple[str, str]:
    api_key = _get_secret_or_env("ALPACA_API_KEY")
    secret_key = _get_secret_or_env("ALPACA_SECRET_KEY")

    if not api_key or not secret_key:
        raise RuntimeError(
            "Missing ALPACA_API_KEY or ALPACA_SECRET_KEY in .env, environment, or Streamlit Secrets."
        )
    return api_key, secret_key


def classify_quote_quality(bid: float, ask: float, mid: float, spread_pct: float) -> str:
    if bid <= 0 or ask <= 0 or mid <= 0 or np.isnan(spread_pct):
        return "NO_QUOTE"
    if spread_pct <= 15.0:
        return "TIGHT"
    if spread_pct <= 40.0:
        return "MODERATE"
    return "WIDE"


def fetch_most_actives(screener: ScreenerClient, top: int) -> list[str]:
    clamped_top = max(1, min(int(top), 100))
    resp = screener.get_most_actives(MostActivesRequest(top=clamped_top))
    items = (
        getattr(resp, "most_actives", None)
        or (resp.get("most_actives", []) if isinstance(resp, dict) else [])
    )
    symbols: list[str] = []
    for item in items:
        sym = (
            item.get("symbol") if isinstance(item, dict) else getattr(item, "symbol", "")
        ).upper().strip()
        if sym and all(ch.isalpha() or ch in ".-" for ch in sym):
            symbols.append(sym)
    return list(dict.fromkeys(symbols))


def fetch_rvol_table(
    stock_client: StockHistoricalDataClient,
    symbols: list[str],
    lookback_days: int = 20,
    exclude_incomplete_today: bool = True,
) -> tuple[pd.DataFrame, dict[str, str]]:
    skipped_rvol: dict[str, str] = {}
    if not symbols:
        return pd.DataFrame(), skipped_rvol

    now_utc = datetime.now(timezone.utc)
    today_utc = now_utc.date()
    end_dt = today_utc
    start_dt = end_dt - timedelta(days=max(lookback_days * 3, 60))

    bars_resp = stock_client.get_stock_bars(
        StockBarsRequest(
            symbol_or_symbols=symbols,
            timeframe=TimeFrame.Day,
            start=start_dt.isoformat(),
            end=end_dt.isoformat(),
        )
    )
    data = getattr(bars_resp, "data", {}) or {}
    rows = []

    for sym in symbols:
        bars = list(data.get(sym, []) or [])
        if not bars:
            skipped_rvol[sym] = "No daily stock bars returned"
            continue

        # Drop today's in-progress bar so partial intraday volume doesn't skew full-day RVOL
        if exclude_incomplete_today and len(bars) >= 2:
            last_ts = getattr(bars[-1], "timestamp", None)
            if last_ts is not None and getattr(last_ts, "date", lambda: None)() == today_utc:
                bars = bars[:-1]

        vols = [float(b.volume) for b in bars if getattr(b, "volume", None) and b.volume > 0]
        if len(vols) < 2:
            skipped_rvol[sym] = f"Insufficient stock bar history (bars={len(vols)})"
            continue

        latest_vol = vols[-1]
        prior = vols[:-1][-lookback_days:]
        avg_vol = float(np.mean(prior)) if prior else np.nan
        rvol = (latest_vol / avg_vol) if avg_vol and avg_vol > 0 else np.nan

        rows.append(
            {
                "ticker": sym,
                "spot": float(bars[-1].close),
                "stock_vol": latest_vol,
                "avg_vol": avg_vol,
                "rvol": rvol,
            }
        )
    return pd.DataFrame(rows), skipped_rvol


def score_ticker_options(
    trade_client: TradingClient,
    opt_client: OptionHistoricalDataClient,
    ticker: str,
    spot: float,
    rvol: float,
    args: argparse.Namespace,
) -> tuple[dict | None, str]:
    today = date.today()
    max_exp = today + timedelta(days=args.dte_max)

    contracts_resp = trade_client.get_option_contracts(
        GetOptionContractsRequest(
            underlying_symbols=[ticker],
            status=AssetStatus.ACTIVE,
            expiration_date_gte=today.isoformat(),
            expiration_date_lte=max_exp.isoformat(),
            limit=1000,
        )
    )
    contracts = getattr(contracts_resp, "option_contracts", None) or []
    if not contracts:
        return None, f"No active option contracts within {args.dte_max} DTE"

    meta_df = pd.DataFrame(
        [
            {
                "symbol": c.symbol,
                "side": str(c.type).split(".")[-1].upper(),
                "strike": float(c.strike_price),
                "open_interest": int(c.open_interest or 0),
            }
            for c in contracts
        ]
    )

    chain_resp = opt_client.get_option_chain(
        OptionChainRequest(
            underlying_symbol=ticker,
            expiration_date_gte=today.isoformat(),
            expiration_date_lte=max_exp.isoformat(),
        )
    )
    if not chain_resp:
        return None, "Option chain snapshot returned empty"

    snap_rows = []
    for sym, snap in chain_resp.items():
        trade = snap.latest_trade
        quote = snap.latest_quote
        greeks = snap.greeks

        last_price = float(trade.price) if trade and trade.price is not None else 0.0
        bid = float(quote.bid_price) if quote and quote.bid_price is not None else 0.0
        ask = float(quote.ask_price) if quote and quote.ask_price is not None else 0.0
        delta = float(greeks.delta) if greeks and greeks.delta is not None else np.nan

        if last_price > 0 and ask > 0 and last_price >= ask:
            aggressor = "AT_OR_ABOVE_ASK"
        elif last_price > 0 and bid > 0 and last_price <= bid:
            aggressor = "AT_OR_BELOW_BID"
        else:
            aggressor = "MID_OR_UNKNOWN"

        snap_rows.append(
            {
                "symbol": sym,
                "last_price": last_price,
                "bid": bid,
                "ask": ask,
                "delta": delta,
                "aggressor": aggressor,
            }
        )

    df = meta_df.merge(pd.DataFrame(snap_rows), on="symbol", how="inner")
    if df.empty:
        return None, "Contracts and chain snapshots had 0 overlapping symbols"

    symbols = df["symbol"].tolist()
    vol_map: dict[str, int] = {}
    for i in range(0, len(symbols), 100):
        batch = symbols[i : i + 100]
        bars = opt_client.get_option_bars(
            OptionBarsRequest(
                symbol_or_symbols=batch,
                timeframe=TimeFrame.Day,
                start=(today - timedelta(days=3)).isoformat(),
            )
        )
        if bars.data:
            for sym, bar_list in bars.data.items():
                if bar_list:
                    vol_map[sym] = int(bar_list[-1].volume)

    df["day_volume"] = df["symbol"].map(vol_map).fillna(0).astype(int)
    df["vol_oi"] = df["day_volume"] / df["open_interest"].replace(0, np.nan)
    df["mid"] = np.where((df["bid"] > 0) & (df["ask"] > 0), (df["bid"] + df["ask"]) / 2.0, 0.0)
    df["spread_pct"] = np.where(df["mid"] > 0, (df["ask"] - df["bid"]) / df["mid"] * 100.0, np.nan)
    df["quote_quality"] = [
        classify_quote_quality(b, a, m, s)
        for b, a, m, s in zip(df["bid"], df["ask"], df["mid"], df["spread_pct"])
    ]
    df["price_ref"] = np.where(df["mid"] > 0, df["mid"], df["last_price"])
    df["notional"] = df["day_volume"] * df["price_ref"] * 100.0

    filtered = df[
        (df["day_volume"] >= args.min_volume)
        & (df["vol_oi"] >= args.min_vol_oi)
        & (df["delta"].isna() | (df["delta"].abs() <= args.max_delta_abs))
    ].copy()
    if filtered.empty:
        max_vol = int(df["day_volume"].max()) if not df.empty else 0
        max_voi = float(df["vol_oi"].max()) if df["vol_oi"].notna().any() else 0.0
        return None, (
            f"0 contracts passed vol>={args.min_volume}, vol/oi>={args.min_vol_oi}, |delta|<={args.max_delta_abs} "
            f"(chain max vol={max_vol}, max vol/oi={max_voi:.2f})"
        )

    total_notional = float(filtered["notional"].sum())
    if total_notional <= 0:
        return None, "Filtered contracts had $0 notional"

    calls = float(filtered.loc[filtered["side"] == "CALL", "notional"].sum())
    puts = float(filtered.loc[filtered["side"] == "PUT", "notional"].sum())
    direction = "CALL" if calls >= puts else "PUT"

    ask_dominant = float(
        filtered.loc[
            (filtered["side"] == direction) & (filtered["aggressor"] == "AT_OR_ABOVE_ASK"),
            "notional",
        ].sum()
    )
    skew = abs(calls - puts) / total_notional
    ask_share = ask_dominant / total_notional

    good_q_notional = float(
        filtered[filtered["quote_quality"].isin(["TIGHT", "MODERATE"])]["notional"].sum()
    )
    good_quote_share = good_q_notional / total_notional
    w_spread = float((filtered["spread_pct"].fillna(999.0) * filtered["notional"]).sum() / total_notional)

    inst_df = filtered[filtered["notional"] >= args.min_inst_notional]
    inst_total = float(inst_df["notional"].sum()) if not inst_df.empty else 0.0
    inst_calls = float(inst_df.loc[inst_df["side"] == "CALL", "notional"].sum()) if not inst_df.empty else 0.0
    inst_puts = float(inst_df.loc[inst_df["side"] == "PUT", "notional"].sum()) if not inst_df.empty else 0.0
    inst_ask = (
        float(inst_df.loc[inst_df["aggressor"] == "AT_OR_ABOVE_ASK", "notional"].sum())
        if not inst_df.empty
        else 0.0
    )
    inst_skew = abs(inst_calls - inst_puts) / inst_total if inst_total > 0 else 0.0
    inst_ask_share = inst_ask / inst_total if inst_total > 0 else 0.0
    inst_yes = (
        len(inst_df) >= 3
        and inst_total >= args.yes_notional_floor
        and inst_skew >= 0.35
        and inst_ask_share >= 0.25
    )

    affordable = filtered[
        (filtered["side"] == direction)
        & (filtered["quote_quality"].isin(["TIGHT", "MODERATE"]))
        & (filtered["spread_pct"] <= args.max_spread_pct)
        & (filtered["price_ref"] * 100.0 <= args.max_order_dollars)
    ]

    passes_gate = (
        len(filtered) >= args.min_contracts
        and good_quote_share >= args.min_good_quote_share
        and w_spread <= args.max_wtd_spread_pct
    )

    reasons: list[str] = []
    if len(filtered) < args.min_contracts:
        reasons.append(f"contracts {len(filtered)}<{args.min_contracts}")
    if good_quote_share < args.min_good_quote_share:
        reasons.append(f"good_quote {good_quote_share:.0%}<{args.min_good_quote_share:.0%}")
    if w_spread > args.max_wtd_spread_pct:
        reasons.append(f"wtd_spread {w_spread:.1f}%>{args.max_wtd_spread_pct:.0f}%")
    if affordable.empty:
        reasons.append(f"no {direction} contract <=${args.max_order_dollars:.0f} & spread<={args.max_spread_pct:.0f}%")

    if passes_gate and inst_yes and not affordable.empty:
        tier = "MATCH"
        reason = "Passed all scanner & institutional gates"
    elif passes_gate and not affordable.empty:
        tier = "NEAR_MATCH"
        reason = f"Passed liquidity/cap gate; inst_yes=False (${inst_total:,.0f}, n={len(inst_df)})"
    else:
        tier = "SKIP"
        reason = ", ".join(reasons) if reasons else "Below target tier"

    score = int(
        np.clip(
            skew * 35.0
            + min(ask_share, 0.5) * 50.0
            + good_quote_share * 15.0
            + (12 if rvol >= 1.5 else 7),
            0,
            100,
        )
    )

    return {
        "ticker": ticker,
        "tier": tier,
        "direction": direction,
        "score": score,
        "spot": round(spot, 2),
        "rvol": round(rvol, 2),
        "contracts": len(filtered),
        "notional": round(total_notional, 0),
        "inst_notional": round(inst_total, 0),
        "wtd_spread_pct": round(w_spread, 1),
        "good_quote_pct": round(good_quote_share * 100.0, 1),
        "affordable_qty_1": len(affordable),
        "reason": reason,
    }, reason


def run_snatcher(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    api_key, secret_key = get_credentials()
    use_paper = not args.live

    screener = ScreenerClient(api_key=api_key, secret_key=secret_key)
    stock_client = StockHistoricalDataClient(api_key=api_key, secret_key=secret_key)
    opt_client = OptionHistoricalDataClient(api_key=api_key, secret_key=secret_key)
    trade_client = TradingClient(api_key=api_key, secret_key=secret_key, paper=use_paper)

    debug_rows: list[dict] = []
    source_used = "most_actives"
    actives: list[str] = []

    try:
        actives = fetch_most_actives(screener, args.top)
    except Exception as exc:
        debug_rows.append({
            "ticker": "_UNIVERSE",
            "stage": "MOST_ACTIVES",
            "outcome": "ERROR",
            "rvol": np.nan,
            "reason": str(exc),
        })

    if not actives and args.fallback_watchlist:
        actives = list(DEFAULT_FALLBACK_TICKERS)
        source_used = "fallback_watchlist"

    diag = {
        "source_used": source_used,
        "actives_count": len(actives),
        "rvol_fetched": 0,
        "rvol_survivors": 0,
        "scored_count": 0,
        "picked": [],
        "status": "OK",
        "message": "",
    }

    if not actives:
        diag["status"] = "EMPTY_UNIVERSE"
        diag["message"] = "No tickers from Alpaca Most Actives and fallback watchlist is off."
        return pd.DataFrame(), pd.DataFrame(debug_rows), diag

    try:
        rvol_df, skipped_rvol = fetch_rvol_table(
            stock_client,
            actives,
            lookback_days=args.rvol_lookback,
            exclude_incomplete_today=args.exclude_incomplete_today,
        )
    except Exception as exc:
        diag["status"] = "ERROR"
        diag["message"] = f"Stock RVOL fetch failed: {exc}"
        debug_rows.append({
            "ticker": "_RVOL_BATCH",
            "stage": "RVOL",
            "outcome": "ERROR",
            "rvol": np.nan,
            "reason": str(exc),
        })
        return pd.DataFrame(), pd.DataFrame(debug_rows), diag

    for sym, reason in skipped_rvol.items():
        debug_rows.append({
            "ticker": sym,
            "stage": "RVOL",
            "outcome": "SKIPPED",
            "rvol": np.nan,
            "reason": reason,
        })

    if rvol_df.empty:
        diag["status"] = "EMPTY_RVOL"
        diag["message"] = f"Fetched {len(actives)} candidates, but no equity bars were returned."
        return pd.DataFrame(), pd.DataFrame(debug_rows), diag

    diag["rvol_fetched"] = int(len(rvol_df))

    below_rvol = rvol_df[rvol_df["rvol"].isna() | (rvol_df["rvol"] < args.min_rvol)]
    for _, row in below_rvol.iterrows():
        r_val = float(row["rvol"]) if pd.notna(row["rvol"]) else np.nan
        debug_rows.append({
            "ticker": row["ticker"],
            "stage": "RVOL",
            "outcome": "SKIPPED",
            "rvol": round(r_val, 2) if pd.notna(r_val) else np.nan,
            "reason": f"RVOL {r_val:.2f}x < {args.min_rvol:.2f}x" if pd.notna(r_val) else "RVOL NaN",
        })

    survivors = rvol_df[rvol_df["rvol"] >= args.min_rvol].sort_values("rvol", ascending=False)
    diag["rvol_survivors"] = int(len(survivors))

    if survivors.empty:
        diag["status"] = "NO_RVOL_MATCH"
        diag["message"] = f"Checked {len(rvol_df)} tickers, but none met RVOL >= {args.min_rvol:.2f}x."
        return pd.DataFrame(), pd.DataFrame(debug_rows), diag

    scored_rows: list[dict] = []
    for _, row in survivors.iterrows():
        sym = str(row["ticker"])
        r_val = float(row["rvol"])
        try:
            res, reason = score_ticker_options(
                trade_client=trade_client,
                opt_client=opt_client,
                ticker=sym,
                spot=float(row["spot"]),
                rvol=r_val,
                args=args,
            )
            if res is None:
                debug_rows.append({
                    "ticker": sym,
                    "stage": "OPTIONS",
                    "outcome": "SKIPPED",
                    "rvol": round(r_val, 2),
                    "reason": reason,
                })
            else:
                scored_rows.append(res)
                debug_rows.append({
                    "ticker": sym,
                    "stage": "OPTIONS",
                    "outcome": res["tier"],
                    "rvol": round(r_val, 2),
                    "reason": reason,
                })
        except Exception as exc:
            debug_rows.append({
                "ticker": sym,
                "stage": "OPTIONS",
                "outcome": "ERROR",
                "rvol": round(r_val, 2),
                "reason": str(exc),
            })

    debug_df = pd.DataFrame(debug_rows)
    diag["scored_count"] = len(scored_rows)

    if not scored_rows:
        diag["status"] = "NO_OPTIONS_MATCH"
        diag["message"] = f"{len(survivors)} tickers passed RVOL, but none passed options chain/filter checks."
        return pd.DataFrame(), debug_df, diag

    results_df = pd.DataFrame(scored_rows)
    results_df["_tier_rank"] = results_df["tier"].map(TIER_RANK).fillna(99)
    results_df = (
        results_df.sort_values(["_tier_rank", "score", "inst_notional"], ascending=[True, False, False])
        .drop(columns=["_tier_rank"])
        .reset_index(drop=True)
    )

    allowed_tiers = {"MATCH", "NEAR_MATCH"} if args.include_near else {"MATCH"}
    picked = results_df[results_df["tier"].isin(allowed_tiers)]["ticker"].tolist()
    diag["picked"] = picked

    if not picked:
        diag["status"] = "NO_TIER_MATCH"
        diag["message"] = (
            f"Scored {len(results_df)} tickers, but 0 met "
            f"{'MATCH/NEAR_MATCH' if args.include_near else 'MATCH'}."
        )
    else:
        diag["message"] = f"Matched {len(picked)} ticker(s): {', '.join(picked)}"

    return results_df, debug_df, diag


# --- Direct Streamlit Entrypoint ---
require_password()

st.title("🎯 Options Top Gainers Snatcher")
st.caption("Intraday Most Actives, RVOL, and institutional options-flow screening with full skip telemetry.")

with st.sidebar:
    if st.button("Lock", use_container_width=True):
        st.session_state["auth_ok"] = False
        st.rerun()
    top = st.number_input("Top Most Actives", min_value=5, max_value=100, value=100, step=5)
    min_rvol = st.number_input("Min RVOL", min_value=0.1, max_value=10.0, value=1.25, step=0.05)
    min_volume = st.number_input("Min Option Volume", min_value=1, value=100, step=25)
    min_vol_oi = st.number_input("Min Vol/OI", min_value=0.1, max_value=1.5, value=0.25, step=0.25)
    dte_max = st.slider("Max DTE", 7, 180, 45)
    exclude_incomplete_today = st.toggle("Exclude Incomplete Today Bar", value=True)
    live = st.toggle("Use Live Endpoint", value=False)
    fallback = st.toggle("Fallback Watchlist if Empty", value=True)
    include_near = st.checkbox("Include NEAR_MATCH", value=True)
    run_clicked = st.button("Run Snatcher", type="primary", use_container_width=True)

if not run_clicked:
    st.info("Configure filters in the sidebar and click **Run Snatcher**.")
    st.stop()

args = argparse.Namespace(
    top=int(top),
    live=bool(live),
    fallback_watchlist=bool(fallback),
    exclude_incomplete_today=bool(exclude_incomplete_today),
    min_rvol=float(min_rvol),
    rvol_lookback=20,
    dte_max=int(dte_max),
    min_volume=int(min_volume),
    min_vol_oi=float(min_vol_oi),
    max_delta_abs=0.80,
    max_spread_pct=15.0,
    max_wtd_spread_pct=35.0,
    min_good_quote_share=0.50,
    min_contracts=5,
    min_inst_notional=50_000.0,
    yes_notional_floor=250_000.0,
    max_order_dollars=1_000.0,
    include_near=bool(include_near),
)

with st.spinner("Scanning Alpaca most actives, RVOL, and options chains..."):
    try:
        results_df, debug_df, diag = run_snatcher(args)
    except Exception as exc:
        st.error(f"Snatcher failed: {exc}")
        st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Universe", diag["actives_count"])
c2.metric("RVOL Passed", diag["rvol_survivors"])
c3.metric("Scored", diag["scored_count"])
c4.metric("Matched", len(diag["picked"]))

if results_df.empty:
    st.warning(f"Nothing found [{diag['status']}]: {diag['message']}")
else:
    if diag["picked"]:
        st.success(diag["message"])
    else:
        st.info(diag["message"])
    st.subheader("Results")
    st.dataframe(results_df, use_container_width=True, hide_index=True)

st.subheader("Per-Ticker Debug Table")
if debug_df.empty:
    st.caption("No per-ticker debug rows recorded.")
else:
    st.dataframe(debug_df, use_container_width=True, hide_index=True)