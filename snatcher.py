import argparse
import json
import os
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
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

DEFAULT_FALLBACK_TICKERS = [
    "SPY", "QQQ", "IWM", "SMH", "XLF", "NVDA", "TSLA", "AMD",
    "AAPL", "MSFT", "META", "AMZN", "PLTR", "SOFI", "COIN", "MSTR",
]


def get_credentials(st_module=None) -> tuple[str, str]:
    api_key = os.getenv("ALPACA_API_KEY", "").strip()
    secret_key = os.getenv("ALPACA_SECRET_KEY", "").strip()

    if st_module is not None:
        try:
            if not api_key and "ALPACA_API_KEY" in st_module.secrets:
                api_key = str(st_module.secrets["ALPACA_API_KEY"]).strip()
            if not secret_key and "ALPACA_SECRET_KEY" in st_module.secrets:
                secret_key = str(st_module.secrets["ALPACA_SECRET_KEY"]).strip()
        except Exception:
            pass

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
    resp = screener.get_most_actives(MostActivesRequest(top=top))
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
) -> pd.DataFrame:
    if not symbols:
        return pd.DataFrame()
    end_dt = date.today()
    start_dt = end_dt - timedelta(days=max(lookback_days * 3, 60))
    bars_resp = stock_client.get_stock_bars(
        StockBarsRequest(
            symbol_or_symbols=symbols,
            timeframe=TimeFrame.Day,
            start=start_dt.isoformat(),
        )
    )
    data = getattr(bars_resp, "data", {}) or {}
    rows = []
    for sym in symbols:
        bars = data.get(sym, [])
        vols = [float(b.volume) for b in bars if getattr(b, "volume", None) and b.volume > 0]
        if len(vols) < 2:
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
    return pd.DataFrame(rows)


def score_ticker_options(
    trade_client: TradingClient,
    opt_client: OptionHistoricalDataClient,
    ticker: str,
    spot: float,
    rvol: float,
    args: argparse.Namespace,
) -> dict | None:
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
        return None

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
        return None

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
        return None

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
        return None

    total_notional = float(filtered["notional"].sum())
    if total_notional <= 0:
        return None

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

    if passes_gate and inst_yes and not affordable.empty:
        tier = "MATCH"
    elif passes_gate and not affordable.empty:
        tier = "NEAR_MATCH"
    else:
        tier = "SKIP"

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
    }


def run_snatcher(args: argparse.Namespace, log_fn=print, st_module=None) -> tuple[pd.DataFrame, dict]:
    api_key, secret_key = get_credentials(st_module=st_module)
    use_paper = not args.live

    screener = ScreenerClient(api_key=api_key, secret_key=secret_key)
    stock_client = StockHistoricalDataClient(api_key=api_key, secret_key=secret_key)
    opt_client = OptionHistoricalDataClient(api_key=api_key, secret_key=secret_key)
    trade_client = TradingClient(api_key=api_key, secret_key=secret_key, paper=use_paper)

    actives: list[str] = []
    source_used = "most_actives"
    diag: dict = {
        "source_used": source_used,
        "actives_count": 0,
        "rvol_fetched": 0,
        "rvol_survivors": [],
        "scored_count": 0,
        "picked": [],
        "errors": [],
        "status": "OK",
        "message": "",
    }

    try:
        actives = fetch_most_actives(screener, args.top)
    except Exception as exc:
        msg = f"MostActives request failed: {exc}"
        diag["errors"].append(msg)
        log_fn(f"[warn] {msg}")

    if not actives and args.fallback_watchlist:
        actives = list(DEFAULT_FALLBACK_TICKERS)
        source_used = "fallback_watchlist"
        diag["source_used"] = source_used
        log_fn(f"[info] Using fallback watchlist ({len(actives)} tickers).")

    diag["actives_count"] = len(actives)
    if not actives:
        diag["status"] = "EMPTY_UNIVERSE"
        diag["message"] = (
            "No candidate tickers found from Alpaca Most Actives and fallback watchlist is disabled."
        )
        return pd.DataFrame(), diag

    try:
        rvol_df = fetch_rvol_table(stock_client, actives, lookback_days=args.rvol_lookback)
    except Exception as exc:
        msg = f"Stock RVOL fetch failed: {exc}"
        diag["errors"].append(msg)
        diag["status"] = "ERROR"
        diag["message"] = msg
        log_fn(f"[error] {msg}")
        return pd.DataFrame(), diag

    if rvol_df.empty:
        diag["status"] = "EMPTY_RVOL"
        diag["message"] = (
            f"Fetched {len(actives)} candidates, but no equity bar data was returned to compute RVOL."
        )
        return pd.DataFrame(), diag

    diag["rvol_fetched"] = int(len(rvol_df))
    survivors = rvol_df[rvol_df["rvol"] >= args.min_rvol].sort_values("rvol", ascending=False)
    diag["rvol_survivors"] = survivors["ticker"].tolist()
    log_fn(f"Candidates ({source_used}): {len(actives)} | RVOL >= {args.min_rvol:.2f}x: {len(survivors)}")

    if survivors.empty:
        diag["status"] = "NO_RVOL_MATCH"
        diag["message"] = (
            f"Checked {len(rvol_df)} tickers, but none met RVOL >= {args.min_rvol:.2f}x."
        )
        return pd.DataFrame(), diag

    rows = []
    for _, row in survivors.iterrows():
        sym = row["ticker"]
        try:
            res = score_ticker_options(
                trade_client=trade_client,
                opt_client=opt_client,
                ticker=sym,
                spot=float(row["spot"]),
                rvol=float(row["rvol"]),
                args=args,
            )
            if res:
                rows.append(res)
        except Exception as exc:
            msg = f"{sym}: {exc}"
            diag["errors"].append(msg)
            log_fn(f"[skip] {msg}")

    diag["scored_count"] = len(rows)
    if not rows:
        diag["status"] = "NO_OPTIONS_MATCH"
        diag["message"] = (
            f"{len(survivors)} tickers passed RVOL, but none passed the options volume/Vol-OI/delta filters."
            + (f" ({len(diag['errors'])} ticker errors encountered)" if diag["errors"] else "")
        )
        return pd.DataFrame(), diag

    df = pd.DataFrame(rows).sort_values(
        ["tier", "score", "inst_notional"], ascending=[True, False, False]
    ).reset_index(drop=True)

    allowed_tiers = {"MATCH", "NEAR_MATCH"} if args.include_near else {"MATCH"}
    picked = df[df["tier"].isin(allowed_tiers)]["ticker"].tolist()
    diag["picked"] = picked

    if not picked:
        diag["status"] = "NO_TIER_MATCH"
        diag["message"] = (
            f"Scored {len(df)} tickers, but 0 reached {'MATCH/NEAR_MATCH' if args.include_near else 'MATCH'}."
        )
    else:
        diag["message"] = f"Found {len(picked)} matching ticker(s): {', '.join(picked)}"

    return df, diag


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Display most-active Alpaca tickers matching the options scanner.")
    p.add_argument("--top", type=int, default=30)
    p.add_argument("--live", action="store_true", help="Use live trading endpoint instead of paper")
    p.add_argument("--no-fallback", dest="fallback_watchlist", action="store_false", default=True)
    p.add_argument("--min-rvol", type=float, default=1.25)
    p.add_argument("--rvol-lookback", type=int, default=20)
    p.add_argument("--dte-max", type=int, default=45)
    p.add_argument("--min-volume", type=int, default=100)
    p.add_argument("--min-vol-oi", type=float, default=1.5)
    p.add_argument("--max-delta-abs", type=float, default=0.80)
    p.add_argument("--max-spread-pct", type=float, default=15.0)
    p.add_argument("--max-wtd-spread-pct", type=float, default=35.0)
    p.add_argument("--min-good-quote-share", type=float, default=0.50)
    p.add_argument("--min-contracts", type=int, default=5)
    p.add_argument("--min-inst-notional", type=float, default=50_000.0)
    p.add_argument("--yes-notional-floor", type=float, default=250_000.0)
    p.add_argument("--max-order-dollars", type=float, default=1_000.0)
    p.add_argument("--include-near", action="store_true")
    args, _ = p.parse_known_args()
    return args


def main() -> None:
    args = parse_args()
    try:
        df, diag = run_snatcher(args, log_fn=print, st_module=None)
    except Exception as exc:
        print(f"ERROR: Snatcher failed: {exc}")
        return

    if diag.get("errors"):
        print(f"\nWarnings/Errors ({len(diag['errors'])}):")
        for err in diag["errors"]:
            print(f"  - {err}")

    if df.empty:
        print(f"\nNothing found [{diag.get('status')}]: {diag.get('message')}")
        print(json.dumps(diag, indent=2))
        return

    print(f"\n{diag.get('message')}")
    print(df.to_string(index=False))


def run_streamlit_app() -> None:
    import streamlit as st

    st.set_page_config(page_title="Ticker Snatcher", page_icon="🎯", layout="wide")
    st.title("🎯 Ticker Snatcher")

    with st.sidebar:
        top = st.number_input("Top Most Actives", min_value=5, max_value=100, value=30, step=5)
        min_rvol = st.number_input("Min RVOL", min_value=0.1, max_value=10.0, value=1.25, step=0.05)
        min_volume = st.number_input("Min Option Volume", min_value=1, value=100, step=25)
        min_vol_oi = st.number_input("Min Vol/OI", min_value=0.1, value=1.5, step=0.25)
        dte_max = st.slider("Max DTE", 7, 180, 45)
        live = st.toggle("Use Live Endpoint", value=False)
        fallback = st.toggle("Fallback Watchlist if Empty", value=True)
        include_near = st.checkbox("Include NEAR_MATCH", value=True)
        run_clicked = st.button("Run Snatcher", type="primary", use_container_width=True)

    if not run_clicked:
        st.info("Configure settings in the sidebar and click **Run Snatcher**.")
        return

    args = argparse.Namespace(
        top=int(top),
        live=bool(live),
        fallback_watchlist=bool(fallback),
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

    logs: list[str] = []
    with st.spinner("Scanning Alpaca most actives, RVOL, and options chains..."):
        try:
            df, diag = run_snatcher(args, log_fn=logs.append, st_module=st)
        except Exception as exc:
            st.error(f"Snatcher error: {exc}")
            return

    if logs:
        st.code("\n".join(logs), language="text")

    if diag.get("errors"):
        st.error(
            f"Encountered {len(diag['errors'])} error(s) during scan:\n- "
            + "\n- ".join(diag["errors"][:10])
        )

    if df.empty:
        st.warning(f"Nothing found ({diag.get('status', 'EMPTY')}): {diag.get('message', 'No matching tickers.')}")
        with st.expander("Scan Diagnostics", expanded=True):
            st.json(diag)
        return

    picked = diag.get("picked", [])
    if picked:
        st.success(f"Matched tickers: {', '.join(picked)}")
    else:
        st.info(diag.get("message", "Scored tickers are shown below, but none met the target tier."))

    st.dataframe(df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
elif "streamlit" in sys.modules:
    run_streamlit_app()