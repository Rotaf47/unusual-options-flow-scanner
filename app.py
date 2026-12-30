import hashlib
import hmac
import json
import os
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from alpaca.data.historical.option import OptionHistoricalDataClient
from alpaca.data.historical.stock import (
    StockBarsRequest,
    StockHistoricalDataClient,
    StockLatestTradeRequest,
)
from alpaca.data.requests import OptionBarsRequest, OptionChainRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import AssetStatus, OrderSide, TimeInForce
from alpaca.trading.requests import (
    GetOptionContractsRequest,
    LimitOrderRequest,
    MarketOrderRequest,
)

ENV_PATH = Path(__file__).with_name(".env")
load_dotenv(ENV_PATH, override=True)

IV_HISTORY_PATH = Path(".iv_history.json")

st.set_page_config(
    page_title="Unusual Options Scanner",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
    [data-testid="stMetricValue"] {
        font-size: clamp(1.18rem, 1.65vw, 1.65rem) !important;
        line-height: 1.25 !important;
        white-space: normal !important;
        overflow-wrap: anywhere !important;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.9rem !important;
    }
    [data-testid="stMetricDelta"] {
        font-size: 0.85rem !important;
    }
    input[aria-label="Underlying Ticker"] {
        text-transform: uppercase;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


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

    st.title("🔒 Unusual Options Scanner")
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


@dataclass
class RiskLimits:
    max_contracts_per_order: int = 1
    max_order_dollars: float = 1_000.0
    max_spread_pct: float = 15.0
    max_open_positions: int = 5
    cooldown_minutes: int = 30
    require_high_conviction: bool = True


def get_credentials() -> tuple[str, str]:
    """Load Alpaca keys from environment/.env first, falling back to st.secrets."""
    api_key = _get_secret_or_env("ALPACA_API_KEY")
    secret_key = _get_secret_or_env("ALPACA_SECRET_KEY")
    return api_key, secret_key


def format_alpaca_error(err: Exception, context: str) -> str:
    msg = str(err)
    if "401 Authorization Required" in msg or "<html" in msg.lower():
        return (
            f"{context} failed with HTTP 401 (nginx). Check ALPACA_API_KEY / "
            "ALPACA_SECRET_KEY in Streamlit Secrets and confirm the Paper/Live toggle matches."
        )
    return f"{context}: {msg}"


def load_iv_history() -> dict[str, dict[str, float]]:
    """Load persisted per-ticker {symbol: iv} baselines from session_state or disk."""
    if "iv_history" in st.session_state and isinstance(st.session_state["iv_history"], dict):
        return st.session_state["iv_history"]

    history: dict[str, dict[str, float]] = {}
    if IV_HISTORY_PATH.exists():
        try:
            raw = json.loads(IV_HISTORY_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                history = {
                    str(t): {str(s): float(v) for s, v in sym_map.items() if v is not None}
                    for t, sym_map in raw.items()
                    if isinstance(sym_map, dict)
                }
        except Exception:
            history = {}

    st.session_state["iv_history"] = history
    return history


def save_iv_history(history: dict[str, dict[str, float]]) -> None:
    """Persist per-ticker IV baselines in session_state and best-effort to disk."""
    st.session_state["iv_history"] = history
    try:
        IV_HISTORY_PATH.write_text(json.dumps(history, indent=2), encoding="utf-8")
    except Exception:
        pass


def classify_quote_quality(row: pd.Series) -> str:
    if row["bid"] <= 0 or row["ask"] <= 0 or row["mid"] <= 0:
        return "NO_QUOTE"
    if row["spread_pct"] <= 15:
        return "TIGHT"
    if row["spread_pct"] <= 40:
        return "MODERATE"
    return "WIDE"


def compute_stock_rvol_alpaca(
    stock_data_client: StockHistoricalDataClient,
    underlying: str,
    lookback_days: int = 20,
) -> dict:
    """Compute underlying equity RVOL from Alpaca daily stock bars."""
    end_dt = date.today()
    start_dt = end_dt - timedelta(days=max(lookback_days * 3, 60))

    bars_resp = stock_data_client.get_stock_bars(
        StockBarsRequest(
            symbol_or_symbols=underlying,
            timeframe=TimeFrame.Day,
            start=start_dt.isoformat(),
        )
    )

    bar_list = []
    if hasattr(bars_resp, "data") and bars_resp.data:
        bar_list = bars_resp.data.get(underlying, [])
    elif isinstance(bars_resp, dict):
        bar_list = bars_resp.get(underlying, [])

    vols = [
        float(b.volume)
        for b in bar_list
        if getattr(b, "volume", None) is not None and b.volume > 0
    ]
    if len(vols) < 2:
        latest_vol = float(vols[-1]) if vols else 0.0
        return {
            "rvol": np.nan,
            "rvol_20d": np.nan,
            "latest_vol": latest_vol,
            "avg_vol": np.nan,
            "lookback_bars": len(vols),
            "regime": "No data",
        }

    latest_vol = vols[-1]
    prior_vols = vols[:-1]
    window = prior_vols[-lookback_days:] if len(prior_vols) >= lookback_days else prior_vols
    avg_vol = float(np.mean(window)) if window else np.nan
    rvol = (latest_vol / avg_vol) if avg_vol and avg_vol > 0 else np.nan

    window_20 = prior_vols[-20:] if len(prior_vols) >= 20 else prior_vols
    avg_vol_20 = float(np.mean(window_20)) if window_20 else np.nan
    rvol_20d = (latest_vol / avg_vol_20) if avg_vol_20 and avg_vol_20 > 0 else np.nan

    if pd.isna(rvol):
        regime = "No data"
    elif rvol >= 3.0:
        regime = "Unusual activity"
    elif rvol >= 1.75:
        regime = "Strong volume expansion"
    elif rvol >= 1.25:
        regime = "Noticeably elevated"
    elif rvol >= 0.75:
        regime = "Normal trading"
    else:
        regime = "Quiet trading"

    return {
        "rvol": float(rvol) if pd.notna(rvol) else np.nan,
        "rvol_20d": float(rvol_20d) if pd.notna(rvol_20d) else np.nan,
        "latest_vol": latest_vol,
        "avg_vol": avg_vol,
        "lookback_bars": len(window),
        "regime": regime,
    }


def summarize_iv_call_flow(
    df: pd.DataFrame,
    prev_iv_map: dict[str, float] | None = None,
    stable_band: float = 0.015,
    max_iv_change: float = 0.015,
) -> tuple[pd.DataFrame, dict]:
    """Compare current IV against prior scan baseline and measure call-buying alignment."""
    out = df.copy()
    prev_map = prev_iv_map or {}

    out["prev_iv"] = out["symbol"].map(prev_map)
    out["iv_chg"] = np.where(
        out["iv"].notna() & out["prev_iv"].notna(),
        out["iv"] - out["prev_iv"],
        np.nan,
    )

    def _classify_iv(val: float) -> str:
        if pd.isna(val):
            return "NO_HIST"
        if val < -stable_band:
            return "FALLING"
        if val <= max_iv_change:
            return "STABLE"
        return "RISING"

    out["iv_regime"] = out["iv_chg"].apply(_classify_iv)
    out["falling_or_stable_iv"] = out["iv_regime"].isin(["FALLING", "STABLE"])

    call_mask = out["side"] == "CALL"
    hist_call_mask = call_mask & out["iv_chg"].notna()
    ask_call_mask = call_mask & (out["aggressor"] == "AT_OR_ABOVE_ASK")
    bull_iv_mask = call_mask & out["falling_or_stable_iv"]
    bull_iv_ask_mask = ask_call_mask & out["falling_or_stable_iv"]
    rising_call_mask = call_mask & (out["iv_regime"] == "RISING")

    total_call_notional = float(out.loc[call_mask, "notional"].sum())
    hist_call_notional = float(out.loc[hist_call_mask, "notional"].sum())
    bull_iv_notional = float(out.loc[bull_iv_mask, "notional"].sum())
    bull_iv_ask_notional = float(out.loc[bull_iv_ask_mask, "notional"].sum())
    rising_call_notional = float(out.loc[rising_call_mask, "notional"].sum())

    tracked_share = (
        bull_iv_notional / hist_call_notional if hist_call_notional > 0 else 0.0
    )
    rising_call_share = (
        rising_call_notional / hist_call_notional if hist_call_notional > 0 else 0.0
    )
    hist_coverage = (
        hist_call_notional / total_call_notional if total_call_notional > 0 else 0.0
    )

    median_iv = float(out["iv"].median()) if out["iv"].notna().any() else np.nan
    median_iv_chg = float(out["iv_chg"].median()) if out["iv_chg"].notna().any() else np.nan

    has_history = bool(prev_map) and hist_call_notional > 0
    confirmed = has_history and (tracked_share >= 0.50) and (bull_iv_ask_notional > 0)

    if not has_history:
        label = "NO BASELINE"
        bonus = 0
    elif confirmed:
        label = "CONFIRMED"
        bonus = 12 if pd.notna(median_iv_chg) and median_iv_chg < -stable_band else 8
    elif tracked_share >= 0.50:
        label = "PARTIAL"
        bonus = 5
    elif rising_call_share >= 0.60:
        label = "IV SPIKE CHASE"
        bonus = -6
    else:
        label = "MIXED"
        bonus = 0

    return out, {
        "has_history": has_history,
        "confirmed": confirmed,
        "label": label,
        "bonus": bonus,
        "bull_iv_notional": bull_iv_notional,
        "bull_iv_ask_notional": bull_iv_ask_notional,
        "tracked_share": tracked_share,
        "rising_call_share": rising_call_share,
        "hist_coverage": hist_coverage,
        "median_iv": median_iv,
        "median_iv_chg": median_iv_chg,
    }


def compute_conviction_verdict(
    df: pd.DataFrame,
    min_good_quote_share: float = 0.50,
    max_weighted_spread_pct: float = 35.0,
    min_contracts: int = 5,
    high_conviction_score: int = 75,
    iv_flow: dict | None = None,
    rvol: float | None = None,
    min_rvol_confirm: float = 1.25,
) -> dict:
    """Compute a gated research/conviction verdict incorporating IV history and equity RVOL."""
    total = float(df["notional"].sum())
    if df.empty or total <= 0:
        return {
            "verdict": "NO_EDGE",
            "score": 0,
            "good_quote_share": 0.0,
            "weighted_spread_pct": np.nan,
            "skew": 0.0,
            "ask_share": 0.0,
            "iv_bonus": 0,
            "rvol_bonus": 0,
            "reason": "No filtered notional",
        }

    calls = float(df.loc[df["side"] == "CALL", "notional"].sum())
    puts = float(df.loc[df["side"] == "PUT", "notional"].sum())
    ask_calls = float(
        df.loc[(df["side"] == "CALL") & (df["aggressor"] == "AT_OR_ABOVE_ASK"), "notional"].sum()
    )
    ask_puts = float(
        df.loc[(df["side"] == "PUT") & (df["aggressor"] == "AT_OR_ABOVE_ASK"), "notional"].sum()
    )

    valid_q = df[df["quote_quality"].isin(["TIGHT", "MODERATE"])]["notional"].sum()
    good_quote_share = valid_q / total
    w_spread = float((df["spread_pct"].fillna(999.0) * df["notional"]).sum() / total)

    if (
        good_quote_share < min_good_quote_share
        or w_spread > max_weighted_spread_pct
        or len(df) < min_contracts
    ):
        return {
            "verdict": "NO_TRADE / ILLIQUID",
            "score": 20,
            "good_quote_share": good_quote_share,
            "weighted_spread_pct": w_spread,
            "skew": abs(calls - puts) / total,
            "ask_share": max(ask_calls, ask_puts) / total,
            "iv_bonus": 0,
            "rvol_bonus": 0,
            "reason": (
                f"Gate failed — good-quote notional {good_quote_share:.0%} "
                f"(req ≥{min_good_quote_share:.0%}), wtd spread {w_spread:.1f}% "
                f"(max {max_weighted_spread_pct:.0f}%), n={len(df)} (req ≥{min_contracts})"
            ),
        }

    skew = abs(calls - puts) / total
    direction = "BULL" if calls > puts else "BEAR"
    dominant_ask = ask_calls if direction == "BULL" else ask_puts
    opposing_ask = ask_puts if direction == "BULL" else ask_calls
    ask_share = dominant_ask / total

    ask_clean = dominant_ask >= opposing_ask * 2.0 and dominant_ask > 0
    base_score = skew * 40.0 + min(ask_share, 0.5) * 60.0 + good_quote_share * 20.0

    iv_bonus = 0
    iv_note = "IV hist: N/A"
    if iv_flow and iv_flow.get("has_history"):
        if direction == "BULL":
            iv_bonus = int(iv_flow.get("bonus", 0))
        iv_note = f"IV flow: {iv_flow.get('label', 'MIXED')} ({iv_bonus:+d})"

    rvol_bonus = 0
    rvol_note = "RVOL: N/A"
    if rvol is not None and pd.notna(rvol):
        if rvol >= max(min_rvol_confirm * 1.2, 1.5):
            rvol_bonus = 12
        elif rvol >= min_rvol_confirm:
            rvol_bonus = 7
        elif rvol < 0.85:
            rvol_bonus = -8
        rvol_note = f"RVOL {rvol:.2f}x ({rvol_bonus:+d})"

    score = int(np.clip(base_score + iv_bonus + rvol_bonus, 0, 100))

    rvol_confirmed = (rvol is None) or pd.isna(rvol) or (rvol >= min_rvol_confirm)
    if score >= high_conviction_score and ask_clean and rvol_confirmed:
        verdict = f"HIGH CONVICTION {direction}"
    elif skew >= 0.25:
        verdict = f"{direction} LEAN (VERIFY)"
    else:
        verdict = "MIXED / NO_EDGE"

    return {
        "verdict": verdict,
        "score": score,
        "good_quote_share": good_quote_share,
        "weighted_spread_pct": w_spread,
        "skew": skew,
        "ask_share": ask_share,
        "iv_bonus": iv_bonus,
        "rvol_bonus": rvol_bonus,
        "reason": (
            f"Skew {skew:.0%}, ask-share {ask_share:.0%}, "
            f"good-quote {good_quote_share:.0%}, wtd spread {w_spread:.1f}%, "
            f"{iv_note}, {rvol_note}"
        ),
    }


def detect_institutional_move(
    df: pd.DataFrame,
    min_contract_notional: float = 50_000.0,
    yes_notional_floor: float = 250_000.0,
    maybe_notional_floor: float = 100_000.0,
) -> dict:
    """Quick YES / MAYBE / NO check for unusual institutional-sized options prints."""
    if df.empty:
        return {
            "flag": "NO",
            "direction": "NONE",
            "contracts": 0,
            "notional": 0.0,
            "skew": 0.0,
            "ask_share": 0.0,
            "reason": "No contracts in filtered view",
            "top": pd.DataFrame(),
        }

    inst_df = df[df["notional"] >= min_contract_notional].copy()
    if inst_df.empty:
        return {
            "flag": "NO",
            "direction": "NONE",
            "contracts": 0,
            "notional": 0.0,
            "skew": 0.0,
            "ask_share": 0.0,
            "reason": f"No contracts ≥ ${min_contract_notional:,.0f}",
            "top": pd.DataFrame(),
        }

    total = float(inst_df["notional"].sum())
    calls = float(inst_df.loc[inst_df["side"] == "CALL", "notional"].sum())
    puts = float(inst_df.loc[inst_df["side"] == "PUT", "notional"].sum())
    ask_notional = float(
        inst_df.loc[inst_df["aggressor"] == "AT_OR_ABOVE_ASK", "notional"].sum()
    )

    direction = "CALLS" if calls >= puts else "PUTS"
    skew = abs(calls - puts) / total if total > 0 else 0.0
    ask_share = ask_notional / total if total > 0 else 0.0

    if len(inst_df) >= 3 and total >= yes_notional_floor and skew >= 0.35 and ask_share >= 0.25:
        flag = "YES"
        reason = f"Size + breadth + skew + ask flow ({direction})"
    elif total >= maybe_notional_floor and skew >= 0.20:
        flag = "MAYBE"
        reason = f"Moderate size/skew ({direction}) — verify prints"
    else:
        flag = "NO"
        reason = "Below institutional size/skew/ask threshold"

    top_cols = [
        c
        for c in [
            "symbol",
            "side",
            "strike",
            "expiry",
            "day_volume",
            "open_interest",
            "vol_oi",
            "notional",
            "aggressor",
            "iv_chg",
            "iv_regime",
        ]
        if c in inst_df.columns
    ]
    top_df = inst_df.sort_values("notional", ascending=False)[top_cols].head(5)

    return {
        "flag": flag,
        "direction": direction,
        "contracts": len(inst_df),
        "notional": total,
        "skew": skew,
        "ask_share": ask_share,
        "reason": reason,
        "top": top_df,
    }


def check_optimal_cards(
    view_df: pd.DataFrame,
    conviction: dict,
    inst_move: dict,
    iv_flow: dict,
    rvol_val: float,
    min_rvol_confirm: float,
) -> tuple[bool, str | None, list[str]]:
    """Return (is_optimal, target_side, reasons_if_blocked) based on all summary card conditions."""
    reasons: list[str] = []
    verdict = str(conviction.get("verdict", ""))
    target_side: str | None = None

    if verdict == "HIGH CONVICTION BULL":
        target_side = "CALL"
    elif verdict == "HIGH CONVICTION BEAR":
        target_side = "PUT"
    else:
        reasons.append(f"Conviction Verdict is '{verdict}' (requires HIGH CONVICTION)")

    inst_flag = str(inst_move.get("flag", "NO"))
    inst_dir = str(inst_move.get("direction", "NONE"))
    expected_dir = "CALLS" if target_side == "CALL" else "PUTS"
    if inst_flag != "YES":
        reasons.append(f"Institutional Move is '{inst_flag}' (requires YES)")
    elif target_side and inst_dir != expected_dir:
        reasons.append(f"Institutional Move direction '{inst_dir}' conflicts with {verdict}")

    if pd.notna(rvol_val) and float(rvol_val) < float(min_rvol_confirm):
        reasons.append(f"Equity RVOL {rvol_val:.2f}x < {min_rvol_confirm:.2f}x")

    if target_side == "CALL" and iv_flow.get("has_history") and not iv_flow.get("confirmed"):
        reasons.append(f"IV / Call Flow is '{iv_flow.get('label')}' (requires CONFIRMED)")

    if target_side:
        side_df = view_df[
            (view_df["side"] == target_side)
            & (view_df["quote_quality"].isin(["TIGHT", "MODERATE"]))
        ]
        if side_df.empty:
            reasons.append(f"No {target_side} contracts with TIGHT/MODERATE quote quality")

    return (len(reasons) == 0), target_side, reasons


def check_trade_gates(
    trading_client: TradingClient,
    row: pd.Series,
    conviction: dict,
    limits: RiskLimits,
    recent_orders: dict[str, datetime],
    ref_price_override: float | None = None,
) -> tuple[bool, str]:
    verdict = str(conviction.get("verdict", ""))
    if limits.require_high_conviction and not verdict.startswith("HIGH CONVICTION"):
        return False, f"Conviction gate blocked: {verdict}"

    quote_quality = str(row.get("quote_quality", ""))
    spread_pct = float(row.get("spread_pct", 999.0))
    if quote_quality not in ("TIGHT", "MODERATE") or pd.isna(spread_pct) or spread_pct > limits.max_spread_pct:
        return False, f"Quote/spread gate blocked ({quote_quality}, {spread_pct:.1f}%)"

    symbol = str(row["symbol"]).strip().upper()
    last_ts = recent_orders.get(symbol)
    if last_ts is not None:
        elapsed_min = (datetime.now(timezone.utc) - last_ts).total_seconds() / 60.0
        if elapsed_min < limits.cooldown_minutes:
            return False, f"Cooldown active for {symbol} ({elapsed_min:.0f}m < {limits.cooldown_minutes}m)"

    positions = trading_client.get_all_positions()
    if len(positions) >= limits.max_open_positions:
        return False, f"Max open positions reached ({len(positions)}/{limits.max_open_positions})"

    account = trading_client.get_account()
    buying_power = float(account.buying_power)
    ask = float(row.get("ask", 0.0))
    mid = float(row.get("mid", 0.0))
    ref_price = ref_price_override if ref_price_override is not None else (ask if ask > 0 else mid)
    est_cost = ref_price * 100.0 * limits.max_contracts_per_order

    if ref_price <= 0:
        return False, "Missing valid ask/mid price"
    if est_cost > limits.max_order_dollars:
        return False, f"Est. cost ${est_cost:,.0f} exceeds cap ${limits.max_order_dollars:,.0f}"
    if est_cost > buying_power:
        return False, f"Insufficient buying power (${buying_power:,.0f} < ${est_cost:,.0f})"

    return True, "OK"


def submit_option_order(
    trading_client: TradingClient,
    symbol: str,
    qty: int,
    side: OrderSide = OrderSide.BUY,
    order_type: str = "limit",
    limit_price: float | None = None,
    time_in_force: TimeInForce = TimeInForce.DAY,
):
    clean_symbol = symbol.strip().upper()
    if not clean_symbol:
        raise ValueError("Option symbol is required.")
    if order_type == "limit":
        if limit_price is None or limit_price <= 0:
            raise ValueError("Limit order requires a positive limit_price.")
        req = LimitOrderRequest(
            symbol=clean_symbol,
            qty=int(qty),
            side=side,
            time_in_force=time_in_force,
            limit_price=round(float(limit_price), 2),
        )
    else:
        req = MarketOrderRequest(
            symbol=clean_symbol,
            qty=int(qty),
            side=side,
            time_in_force=time_in_force,
        )
    return trading_client.submit_order(order_data=req)


@st.cache_data(ttl=60, show_spinner=False)
def scan_unusual_options_alpaca(
    api_key: str,
    secret_key: str,
    paper: bool,
    underlying: str,
    days_to_expiry_max: int,
    min_volume: int,
    min_vol_oi: float,
    rvol_lookback_days: int = 20,
) -> tuple[pd.DataFrame, dict]:
    underlying = underlying.upper().strip()
    trade_client = TradingClient(api_key=api_key, secret_key=secret_key, paper=paper)
    opt_data_client = OptionHistoricalDataClient(api_key=api_key, secret_key=secret_key)
    stock_data_client = StockHistoricalDataClient(api_key=api_key, secret_key=secret_key)

    # 1. Latest underlying spot price + Equity RVOL
    spot_resp = stock_data_client.get_stock_latest_trade(
        StockLatestTradeRequest(symbol_or_symbols=underlying)
    )
    spot = float(spot_resp[underlying].price)
    rvol_info = compute_stock_rvol_alpaca(
        stock_data_client=stock_data_client,
        underlying=underlying,
        lookback_days=rvol_lookback_days,
    )

    meta_info = {
        "ticker": underlying,
        "spot": spot,
        "rvol": rvol_info["rvol"],
        "rvol_20d": rvol_info["rvol_20d"],
        "stock_vol": rvol_info["latest_vol"],
        "avg_stock_vol": rvol_info["avg_vol"],
        "rvol_regime": rvol_info["regime"],
        "rvol_bars": rvol_info["lookback_bars"],
    }

    # 2. Active contracts metadata (includes open_interest)
    today = date.today()
    max_exp = today + timedelta(days=days_to_expiry_max)
    contracts_resp = trade_client.get_option_contracts(
        GetOptionContractsRequest(
            underlying_symbols=[underlying],
            status=AssetStatus.ACTIVE,
            expiration_date_gte=today.isoformat(),
            expiration_date_lte=max_exp.isoformat(),
            limit=1000,
        )
    )
    contracts = contracts_resp.option_contracts
    if not contracts:
        return pd.DataFrame(), meta_info

    meta_df = pd.DataFrame(
        [
            {
                "symbol": c.symbol,
                "side": str(c.type).split(".")[-1].upper(),
                "expiry": str(c.expiration_date),
                "strike": float(c.strike_price),
                "open_interest": int(c.open_interest or 0),
            }
            for c in contracts
        ]
    )

    # 3. Option chain snapshots (latest quote, latest trade, IV, Greeks)
    chain_resp = opt_data_client.get_option_chain(
        OptionChainRequest(
            underlying_symbol=underlying,
            expiration_date_gte=today.isoformat(),
            expiration_date_lte=max_exp.isoformat(),
        )
    )

    snap_rows = []
    for sym, snap in chain_resp.items():
        trade = snap.latest_trade
        quote = snap.latest_quote
        greeks = snap.greeks

        last_price = float(trade.price) if trade and trade.price is not None else 0.0
        last_size = int(trade.size) if trade and trade.size is not None else 0
        bid = float(quote.bid_price) if quote and quote.bid_price is not None else 0.0
        ask = float(quote.ask_price) if quote and quote.ask_price is not None else 0.0
        iv = float(snap.implied_volatility) if snap.implied_volatility is not None else None
        delta = float(greeks.delta) if greeks and greeks.delta is not None else None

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
                "last_size": last_size,
                "bid": bid,
                "ask": ask,
                "iv": iv,
                "delta": delta,
                "aggressor": aggressor,
            }
        )

    snap_df = pd.DataFrame(snap_rows)
    df = meta_df.merge(snap_df, on="symbol", how="inner")

    # 4. Daily bar volume in batches of 100 symbols
    symbols = df["symbol"].tolist()
    vol_map = {}
    for i in range(0, len(symbols), 100):
        batch = symbols[i : i + 100]
        bars = opt_data_client.get_option_bars(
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
    has_both_quotes = (df["bid"] > 0) & (df["ask"] > 0)
    df["mid"] = np.where(has_both_quotes, (df["bid"] + df["ask"]) / 2.0, 0.0)
    df["spread_pct"] = np.where(
        df["mid"] > 0, (df["ask"] - df["bid"]) / df["mid"] * 100.0, np.nan
    )
    df["quote_quality"] = df.apply(classify_quote_quality, axis=1)

    df["price_ref"] = np.where(df["mid"] > 0, df["mid"], df["last_price"])
    vol_oi_series = df["day_volume"] / df["open_interest"].replace(0, np.nan)
    df["vol_oi"] = pd.to_numeric(vol_oi_series, errors="coerce").astype("float64")
    df["notional"] = df["day_volume"] * df["price_ref"] * 100.0
    df["notional_last"] = df["day_volume"] * df["last_price"] * 100.0
    df["moneyness_pct"] = (df["strike"] - spot) / spot * 100.0
    df["regime"] = np.where(
        df["delta"].abs() > 0.80,
        "DEEP_ITM",
        np.where(df["moneyness_pct"].abs() <= 2.5, "NEAR_ATM", "OTM"),
    )
    df["stock_rvol"] = rvol_info["rvol"]
    df["rvol_interpretation"] = rvol_info["regime"]

    filtered = df[
        (df["day_volume"] >= min_volume) & (df["vol_oi"] >= min_vol_oi)
    ].copy()

    cols = [
        "symbol",
        "expiry",
        "side",
        "regime",
        "strike",
        "moneyness_pct",
        "last_price",
        "bid",
        "ask",
        "mid",
        "spread_pct",
        "quote_quality",
        "day_volume",
        "open_interest",
        "vol_oi",
        "notional",
        "notional_last",
        "iv",
        "delta",
        "aggressor",
        "last_size",
        "stock_rvol",
        "rvol_interpretation",
    ]
    return filtered.sort_values("notional", ascending=False)[cols].reset_index(drop=True), meta_info


# --- UI Layout ---
require_password()

st.title("📊 Unusual Options Scanner")

env_key, env_secret = get_credentials()
iv_history = load_iv_history()

with st.sidebar:
    if st.button("Lock", use_container_width=True):
        st.session_state["auth_ok"] = False
        st.rerun()

    st.header("Scanner Settings")

    def _force_uppercase_ticker() -> None:
        raw = st.session_state.get("ticker_input", "")
        st.session_state["ticker_input"] = "".join(
            ch for ch in raw.upper() if ch.isalpha() or ch in ".-"
        )

    ticker = st.text_input(
        "Underlying Ticker",
        value="SPY",
        key="ticker_input",
        on_change=_force_uppercase_ticker,
    ).strip()
    run_btn = st.button("Run Scan", type="primary", use_container_width=True)
    reset_btn = st.button("Clear Cache / Reset", use_container_width=True)

    days_to_expiry_max = st.slider("Max Days to Expiry", min_value=7, max_value=180, value=45)
    min_volume = st.number_input("Min Daily Volume", min_value=1, value=100, step=50)
    min_vol_oi = st.number_input("Min Vol / OI Ratio", min_value=0.1, value=1.5, step=0.25)
    paper = st.toggle("Use Paper Trading Endpoint", value=True)

    st.divider()
    st.header("Equity RVOL Settings")
    rvol_lookback_days = st.slider("RVOL Lookback (sessions)", min_value=5, max_value=60, value=20, step=5)
    min_rvol_confirm = st.slider("Min RVOL to Confirm Flow", min_value=0.80, max_value=3.00, value=1.25, step=0.05)

    st.divider()
    st.header("Clarity Filters")
    filter_deep_itm = st.toggle("Exclude Deep ITM (Stock Replacement)", value=True)
    max_delta_abs = st.slider(
        "Max |Delta| (when excluding Deep ITM)",
        min_value=0.50,
        max_value=0.99,
        value=0.80,
        step=0.05,
        disabled=not filter_deep_itm,
    )
    max_spread_pct = st.slider(
        "Max Bid/Ask Spread % (0 = no limit)",
        min_value=0,
        max_value=150,
        value=0,
        step=5,
    )

    st.divider()
    st.header("Conviction Gate Thresholds")
    min_good_quote_pct = st.slider("Min Tight/Moderate Notional %", 0, 100, 50, step=5)
    max_wtd_spread_pct = st.slider("Max Weighted Spread %", 10, 150, 35, step=5)
    min_contracts_gate = st.number_input("Min Contracts for Gate", min_value=1, value=5, step=1)
    high_conv_score = st.slider("High Conviction Score Cutoff", 50, 95, 75, step=5)

    st.divider()
    st.header("IV + Call Flow Settings")
    iv_stable_band_pct = st.slider(
        "IV Stable Band (± vol pts)", min_value=0.5, max_value=5.0, value=1.5, step=0.5
    )
    iv_max_chg_pct = st.slider(
        "Max IV Change for Bullish IV (vol pts)", min_value=-3.0, max_value=5.0, value=1.5, step=0.5
    )

    st.divider()
    st.header("Institutional Move Check")
    min_inst_notional = st.number_input(
        "Min Contract Notional ($)", min_value=5_000, value=50_000, step=5_000
    )
    yes_notional_floor = st.number_input(
        "YES Total Notional Floor ($)", min_value=25_000, value=250_000, step=25_000
    )
    maybe_notional_floor = st.number_input(
        "MAYBE Total Notional Floor ($)", min_value=10_000, value=100_000, step=10_000
    )

    with st.expander("API Credentials", expanded=not (env_key and env_secret)):
        api_key = st.text_input("API Key", value=env_key, type="password").strip()
        secret_key = st.text_input("Secret Key", value=env_secret, type="password").strip()

if reset_btn:
    st.cache_data.clear()
    st.session_state.pop("scan_results", None)
    st.session_state.pop("scan_meta", None)
    st.session_state.pop("scan_prev_iv_map", None)
    st.session_state["iv_history"] = {}
    try:
        if IV_HISTORY_PATH.exists():
            IV_HISTORY_PATH.unlink()
    except Exception:
        pass
    st.rerun()

if run_btn:
    if not api_key or not secret_key:
        st.error("Please provide your API Key and Secret Key in the sidebar or Streamlit Secrets.")
    elif not ticker:
        st.error("Please enter a valid underlying ticker.")
    else:
        with st.spinner(f"Scanning {ticker} options chain & equity RVOL..."):
            try:
                results, meta_info = scan_unusual_options_alpaca(
                    api_key=api_key,
                    secret_key=secret_key,
                    paper=paper,
                    underlying=ticker,
                    days_to_expiry_max=days_to_expiry_max,
                    min_volume=int(min_volume),
                    min_vol_oi=float(min_vol_oi),
                    rvol_lookback_days=int(rvol_lookback_days),
                )
                prev_iv_map = dict(iv_history.get(ticker, {}))
                st.session_state["scan_results"] = results
                st.session_state["scan_meta"] = meta_info
                st.session_state["scan_prev_iv_map"] = prev_iv_map

                if not results.empty and "iv" in results.columns:
                    new_iv_map = {
                        str(row["symbol"]): float(row["iv"])
                        for _, row in results.dropna(subset=["iv"]).iterrows()
                    }
                    iv_history[ticker] = new_iv_map
                    save_iv_history(iv_history)
            except Exception as e:
                st.error(format_alpaca_error(e, "Scan failed"))

if "scan_results" not in st.session_state:
    st.info("Configure your filters in the sidebar and click **Run Scan** to pull unusual options activity.")
    st.stop()

raw_results: pd.DataFrame = st.session_state["scan_results"]
meta = st.session_state["scan_meta"]
prev_iv_map: dict[str, float] = st.session_state.get("scan_prev_iv_map", {})

rvol_val = meta.get("rvol", np.nan)
rvol_str = f"{rvol_val:.2f}x" if pd.notna(rvol_val) else "N/A"
rvol_label = meta.get("rvol_regime", "No data")
avg_vol = meta.get("avg_stock_vol", np.nan)
avg_vol_str = f"vs {avg_vol:,.0f} avg" if pd.notna(avg_vol) else ""

st.subheader(f"{meta['ticker']}  •  Spot: ${meta['spot']:,.2f}")

if raw_results.empty:
    st.warning("No contracts matched your filter criteria. Try lowering Min Volume or Min Vol/OI.")
    st.stop()

# Apply post-scan clarity filters
view_df = raw_results.copy()
if filter_deep_itm:
    view_df = view_df[view_df["delta"].isna() | (view_df["delta"].abs() <= max_delta_abs)]
if max_spread_pct > 0:
    view_df = view_df[view_df["spread_pct"].notna() & (view_df["spread_pct"] <= max_spread_pct)]

if view_df.empty:
    st.warning(
        f"All {len(raw_results)} flagged contracts were filtered out by your Delta/Spread limits. "
        "Toggle off Deep ITM exclusion or raise Max Spread %."
    )
    st.stop()

# Compute IV change vs. prior scan baseline and call-buying alignment
view_df, iv_flow = summarize_iv_call_flow(
    view_df,
    prev_iv_map=prev_iv_map,
    stable_band=iv_stable_band_pct / 100.0,
    max_iv_change=iv_max_chg_pct / 100.0,
)

# Summary Metrics, Gated Verdict & Institutional Move Check
total_notional = view_df["notional"].sum()
call_notional = view_df.loc[view_df["side"] == "CALL", "notional"].sum()
put_notional = view_df.loc[view_df["side"] == "PUT", "notional"].sum()
ask_call_notional = view_df.loc[
    (view_df["side"] == "CALL") & (view_df["aggressor"] == "AT_OR_ABOVE_ASK"), "notional"
].sum()
ask_put_notional = view_df.loc[
    (view_df["side"] == "PUT") & (view_df["aggressor"] == "AT_OR_ABOVE_ASK"), "notional"
].sum()
pcr_notional = (put_notional / call_notional) if call_notional > 0 else np.nan
ask_hits = int((view_df["aggressor"] == "AT_OR_ABOVE_ASK").sum())

if call_notional > put_notional * 1.35 and ask_call_notional >= ask_put_notional:
    bias = "BULLISH LEAN"
elif put_notional > call_notional * 1.35 and ask_put_notional >= ask_call_notional:
    bias = "BEARISH LEAN"
else:
    bias = "MIXED / UNCLEAR"

conviction = compute_conviction_verdict(
    view_df,
    min_good_quote_share=min_good_quote_pct / 100.0,
    max_weighted_spread_pct=float(max_wtd_spread_pct),
    min_contracts=int(min_contracts_gate),
    high_conviction_score=int(high_conv_score),
    iv_flow=iv_flow,
    rvol=rvol_val,
    min_rvol_confirm=float(min_rvol_confirm),
)

inst_move = detect_institutional_move(
    view_df,
    min_contract_notional=float(min_inst_notional),
    yes_notional_floor=float(yes_notional_floor),
    maybe_notional_floor=float(maybe_notional_floor),
)

m1, m2, m3, m4, m5, m6, m7, m8, m9 = st.columns(9)
m1.metric("Flagged Contracts", f"{len(view_df)} / {len(raw_results)}")
m2.metric("Filtered Notional", f"${total_notional:,.0f}")
m3.metric("Call / Put Notional", f"${call_notional:,.0f} / ${put_notional:,.0f}")
m4.metric("Put/Call Notional", f"{pcr_notional:.2f}x" if pd.notna(pcr_notional) else "N/A")
m5.metric(
    "Equity RVOL",
    f"{rvol_str} • {rvol_label}" if pd.notna(rvol_val) else "N/A",
    delta=avg_vol_str if avg_vol_str else None,
)
m6.metric("Flow Bias (Ask Hits)", f"{bias} ({ask_hits})")
m7.metric("Conviction Verdict", f"{conviction['verdict']} ({conviction['score']})")
m8.metric(
    "IV / Call Flow",
    iv_flow["label"],
    delta=f"{iv_flow['tracked_share']:.0%} tracked $" if iv_flow["has_history"] else "Run 2nd scan",
)
m9.metric(
    "Institutional Move",
    f"{inst_move['flag']} ({inst_move['direction']})" if inst_move["contracts"] else inst_move["flag"],
)

med_iv_chg_str = (
    f"{iv_flow['median_iv_chg'] * 100:+.1f} pts"
    if pd.notna(iv_flow["median_iv_chg"])
    else "N/A"
)
st.caption(
    f"Verdict check: {conviction['reason']}  |  "
    f"IV/Call check: median ΔIV {med_iv_chg_str}, rising-IV call share {iv_flow['rising_call_share']:.0%}, "
    f"hist coverage {iv_flow['hist_coverage']:.0%}  |  "
    f"Institutional check: {inst_move['reason']} "
    f"(n={inst_move['contracts']}, ${inst_move['notional']:,.0f}, ask={inst_move['ask_share']:.0%})  |  "
    f"Ask-side notional: Calls ${ask_call_notional:,.0f} vs. Puts ${ask_put_notional:,.0f}."
)

with st.expander("Top 5 Institutional-Size Prints", expanded=inst_move["flag"] in ("YES", "MAYBE")):
    if inst_move["top"].empty:
        st.caption(inst_move["reason"])
    else:
        st.dataframe(
            inst_move["top"],
            use_container_width=True,
            hide_index=True,
            column_config={
                "strike": st.column_config.NumberColumn("Strike", format="$%.2f"),
                "vol_oi": st.column_config.NumberColumn("Vol/OI", format="%.2f"),
                "notional": st.column_config.NumberColumn("Est. Notional", format="$%.0f"),
                "iv_chg": st.column_config.NumberColumn("ΔIV", format="%+.2%"),
            },
        )

# Conditional Execution Desk (visible ONLY when all card conditions are optimal)
is_optimal, target_side, blocked_reasons = check_optimal_cards(
    view_df=view_df,
    conviction=conviction,
    inst_move=inst_move,
    iv_flow=iv_flow,
    rvol_val=rvol_val,
    min_rvol_confirm=float(min_rvol_confirm),
)

if is_optimal and target_side is not None and api_key and secret_key:
    st.divider()
    st.subheader(f"Execution Desk — Optimal {target_side} Setup Detected")
    try:
        trade_client = TradingClient(api_key=api_key, secret_key=secret_key, paper=paper)
        acct = trade_client.get_account()
        buying_power = float(acct.buying_power)
    except Exception as e:
        st.error(format_alpaca_error(e, "Execution Desk account check failed"))
        trade_client = None
        acct = None
        buying_power = 0.0

    if trade_client is not None and acct is not None:
        c_a, c_b, c_c = st.columns(3)
        c_a.metric("Mode", "PAPER" if paper else "LIVE ⚠️")
        c_b.metric("Buying Power", f"${buying_power:,.2f}")
        c_c.metric("Equity", f"${float(acct.equity):,.2f}")

        st.session_state.setdefault("recent_orders", {})
        st.session_state.setdefault("order_log", [])

        ex1, ex2, ex3, ex4 = st.columns(4)
        with ex1:
            kill_switch = st.toggle("Kill Switch (Block Orders)", value=False)
        with ex2:
            max_qty_cap = int(st.number_input("Max Contracts Cap", min_value=1, max_value=25, value=5, step=1))
        with ex3:
            max_dollars = float(st.number_input("Max Order Cost ($)", min_value=50.0, value=1000.0, step=50.0))
        with ex4:
            max_ord_spread = float(st.slider("Max Spread %", 1.0, 50.0, 15.0, step=0.5))

        eligible_df = view_df[
            (view_df["side"] == target_side)
            & (view_df["quote_quality"].isin(["TIGHT", "MODERATE"]))
        ].copy()

        selected_sym = st.selectbox(
            f"Candidate {target_side} Contract",
            options=eligible_df["symbol"].tolist(),
        )
        selected_row = eligible_df[eligible_df["symbol"] == selected_sym].iloc[0]

        use_limit = st.toggle("Use Limit Order (Mid / Ask)", value=True)
        raw_ref = float(
            selected_row["mid"] if selected_row["mid"] > 0 else selected_row["ask"]
        )
        auto_limit_price = round(max(0.01, raw_ref), 2)
        contract_cost = auto_limit_price * 100.0

        max_by_budget = int(max_dollars // contract_cost) if contract_cost > 0 else 0
        max_by_bp = int((buying_power * 0.95) // contract_cost) if contract_cost > 0 else 0
        auto_qty = min(max_qty_cap, max_by_budget, max_by_bp)

        auto_trade_value = auto_qty * contract_cost
        size_ok = auto_qty >= 1 and contract_cost <= min(max_dollars, buying_power * 0.95)

        s1, s2, s3 = st.columns(3)
        s1.metric("Auto Qty", f"{auto_qty}" if size_ok else "0 (Over Cap)")
        s2.metric("Auto Limit", f"${auto_limit_price:.2f}")
        s3.metric("Est. Trade Value", f"${auto_trade_value:,.2f}")

        limits = RiskLimits(
            max_contracts_per_order=max(1, auto_qty),
            max_order_dollars=max_dollars,
            max_spread_pct=max_ord_spread,
            require_high_conviction=True,
        )
        try:
            ok, gate_msg = check_trade_gates(
                trade_client,
                selected_row,
                conviction,
                limits,
                st.session_state["recent_orders"],
                ref_price_override=auto_limit_price,
            )
            gates_ok = ok and size_ok
            st.caption(
                f"Pre-trade gate status: {gate_msg if size_ok else '1 contract exceeds Max Order Cost or Buying Power'}"
            )
        except Exception as e:
            gates_ok = False
            st.error(format_alpaca_error(e, "Pre-trade gate check failed"))

        if st.button(
            f"BUY {max(1, auto_qty)}x {selected_sym} (~${auto_trade_value:,.0f})",
            type="primary",
            disabled=kill_switch or not gates_ok,
        ):
            try:
                order = submit_option_order(
                    trading_client=trade_client,
                    symbol=selected_sym,
                    qty=auto_qty,
                    side=OrderSide.BUY,
                    order_type="limit" if use_limit else "market",
                    limit_price=auto_limit_price if use_limit else None,
                )
                clean_sym = selected_sym.strip().upper()
                st.session_state["recent_orders"][clean_sym] = datetime.now(timezone.utc)
                st.session_state["order_log"].append(
                    {
                        "time": datetime.now(timezone.utc).isoformat(),
                        "symbol": clean_sym,
                        "qty": auto_qty,
                        "est_value": round(auto_trade_value, 2),
                        "id": str(order.id),
                        "status": str(order.status),
                    }
                )
                st.success(f"Submitted {auto_qty}x {clean_sym} @ ${auto_limit_price:.2f} (id={order.id})")
            except Exception as e:
                st.error(format_alpaca_error(e, "Order submission failed"))

        if st.session_state["order_log"]:
            st.dataframe(
                pd.DataFrame(st.session_state["order_log"]),
                use_container_width=True,
                hide_index=True,
            )

# Tabs
tab_table, tab_charts = st.tabs(["Flow Table", "Charts"])

with tab_table:
    st.dataframe(
        view_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "strike": st.column_config.NumberColumn("Strike", format="$%.2f"),
            "moneyness_pct": st.column_config.NumberColumn("Moneyness %", format="%.2f%%"),
            "last_price": st.column_config.NumberColumn("Last", format="$%.2f"),
            "bid": st.column_config.NumberColumn("Bid", format="$%.2f"),
            "ask": st.column_config.NumberColumn("Ask", format="$%.2f"),
            "mid": st.column_config.NumberColumn("Mid", format="$%.2f"),
            "spread_pct": st.column_config.NumberColumn("Spread %", format="%.1f%%"),
            "vol_oi": st.column_config.NumberColumn("Vol/OI", format="%.2f"),
            "notional": st.column_config.NumberColumn("Est. Notional (Mid)", format="$%.0f"),
            "notional_last": st.column_config.NumberColumn("Est. Notional (Last)", format="$%.0f"),
            "iv": st.column_config.NumberColumn("IV", format="%.2%"),
            "prev_iv": st.column_config.NumberColumn("Prev IV", format="%.2%"),
            "iv_chg": st.column_config.NumberColumn("ΔIV", format="%+.2%"),
            "delta": st.column_config.NumberColumn("Delta", format="%.3f"),
            "stock_rvol": st.column_config.NumberColumn("Equity RVOL", format="%.2f"),
            "rvol_interpretation": st.column_config.TextColumn("RVOL Interpretation"),
        },
    )
    csv = view_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Filtered CSV",
        data=csv,
        file_name=f"{meta['ticker']}_unusual_options_{date.today().isoformat()}.csv",
        mime="text/csv",
    )

with tab_charts:
    side_colors = alt.Scale(domain=["CALL", "PUT"], range=["#22c55e", "#ef4444"])

    c1, c2 = st.columns(2)
    with c1:
        st.caption("Est. Notional by Side")
        side_df = (
            view_df.groupby("side", as_index=False)["notional"]
            .sum()
            .sort_values("side")
        )
        side_chart = (
            alt.Chart(side_df)
            .mark_bar()
            .encode(
                x=alt.X("side:N", title="Side", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("notional:Q", title="Est. Notional ($)", axis=alt.Axis(format="$,.0f")),
                color=alt.Color("side:N", scale=side_colors, legend=None),
                tooltip=[
                    alt.Tooltip("side:N", title="Side"),
                    alt.Tooltip("notional:Q", title="Est. Notional", format="$,.0f"),
                ],
            )
            .properties(height=320)
        )
        st.altair_chart(side_chart, use_container_width=True)

    with c2:
        st.caption("Top 15 Strikes by Est. Notional")
        top_strikes = (
            view_df.groupby("strike")["notional"]
            .sum()
            .sort_values(ascending=False)
            .head(15)
            .index
        )
        strike_df = (
            view_df[view_df["strike"].isin(top_strikes)]
            .groupby(["strike", "side"], as_index=False)["notional"]
            .sum()
        )
        strike_chart = (
            alt.Chart(strike_df)
            .mark_bar()
            .encode(
                x=alt.X("strike:O", title="Strike ($)", sort=alt.Sort(order="ascending")),
                y=alt.Y("notional:Q", title="Est. Notional ($)", axis=alt.Axis(format="$,.0f")),
                color=alt.Color("side:N", scale=side_colors, legend=alt.Legend(title="Side", orient="bottom")),
                tooltip=[
                    alt.Tooltip("strike:O", title="Strike ($)"),
                    alt.Tooltip("side:N", title="Side"),
                    alt.Tooltip("notional:Q", title="Est. Notional", format="$,.0f"),
                ],
            )
            .properties(height=320)
        )
        st.altair_chart(strike_chart, use_container_width=True)

    st.caption("Notional vs. Moneyness % (Bubble Size = Vol/OI)")
    scatter_df = pd.DataFrame(
        {
            "moneyness_pct": pd.to_numeric(view_df["moneyness_pct"], errors="coerce").astype("float64"),
            "notional": pd.to_numeric(view_df["notional"], errors="coerce").astype("float64"),
            "vol_oi": pd.to_numeric(view_df["vol_oi"], errors="coerce").fillna(1.0).clip(lower=0.5).astype("float64"),
            "side": view_df["side"].astype(str),
            "symbol": view_df["symbol"].astype(str),
            "strike": pd.to_numeric(view_df["strike"], errors="coerce").astype("float64"),
            "iv_regime": view_df["iv_regime"].astype(str),
        }
    ).dropna(subset=["moneyness_pct", "notional"])

    if scatter_df.empty:
        st.info("No rows with valid moneyness and notional values to plot.")
    else:
        scatter_chart = (
            alt.Chart(scatter_df)
            .mark_circle(opacity=0.85)
            .encode(
                x=alt.X("moneyness_pct:Q", title="Moneyness vs. Spot (%)"),
                y=alt.Y("notional:Q", title="Est. Notional ($)"),
                size=alt.Size("vol_oi:Q", scale=alt.Scale(range=[100, 600]), legend=None),
                color=alt.Color(
                    "side:N",
                    scale=side_colors,
                    legend=alt.Legend(title="Side", orient="bottom"),
                ),
                tooltip=[
                    "symbol:N",
                    "side:N",
                    "iv_regime:N",
                    alt.Tooltip("strike:Q", format=".2f"),
                    alt.Tooltip("moneyness_pct:Q", format=".2f"),
                    alt.Tooltip("vol_oi:Q", format=".2f"),
                    alt.Tooltip("notional:Q", format="$,.0f"),
                ],
            )
            .properties(height=340)
        )
        st.altair_chart(scatter_chart, use_container_width=True)