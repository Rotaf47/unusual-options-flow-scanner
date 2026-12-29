import argparse
import json
import os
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


def get_credentials() -> tuple[str, str]:
    api_key = os.getenv("ALPACA_API_KEY", "").strip()
    secret_key = os.getenv("ALPACA_SECRET_KEY", "").strip()
    if not api_key or not secret_key:
        raise RuntimeError("Missing ALPACA_API_KEY or ALPACA_SECRET_KEY in environment/.env.")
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
    resp = screener.get_most_actives(MostActivesRequest(top=top)) #
    items = getattr(resp, "most_actives", None) or (resp.get("most_actives", []) if isinstance(resp, dict) else [])
    symbols = []
    for item in items:
        sym = (item.get("symbol") if isinstance(item, dict) else getattr(item, "symbol", "")).upper().strip()
        if sym and all(ch.isalpha() or ch in ".-" for ch in sym):
            symbols.append(sym)
    return list(dict.fromkeys(symbols))


def fetch_rvol_table(stock_client: StockHistoricalDataClient, symbols: list[str], lookback_days: int = 20) -> pd.DataFrame:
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Snatch most-active Alpaca tickers matching the options scanner.")
    p.add_argument("--top", type=int, default=30, help="Number of Alpaca most-active tickers to fetch")
    p.add_argument("--paper", action="store_true", default=True, help="Use paper trading endpoint")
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
    p.add_argument("--include-near", action="store_true", help="Also write NEAR_MATCH tickers to output")
    p.add_argument("--out-txt", type=Path, default=Path("matching_tickers.txt"))
    p.add_argument("--out-json", type=Path, default=Path("snatched_tickers.json"))
    p.add_argument("--out-csv", type=Path, default=Path("snatched_tickers.csv"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    api_key, secret_key = get_credentials()

    screener = ScreenerClient(api_key=api_key, secret_key=secret_key)
    stock_client = StockHistoricalDataClient(api_key=api_key, secret_key=secret_key)
    opt_client = OptionHistoricalDataClient(api_key=api_key, secret_key=secret_key)
    trade_client = TradingClient(api_key=api_key, secret_key=secret_key, paper=args.paper)

    actives = fetch_most_actives(screener, args.top)
    if not actives:
        print("No most-active tickers returned by Alpaca.")
        return

    rvol_df = fetch_rvol_table(stock_client, actives, lookback_days=args.rvol_lookback)
    if rvol_df.empty:
        print("No equity bar data available for RVOL filtering.")
        return

    survivors = rvol_df[rvol_df["rvol"] >= args.min_rvol].sort_values("rvol", ascending=False)
    print(f"Most actives: {len(actives)} | RVOL >= {args.min_rvol:.2f}x: {len(survivors)}")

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
            print(f"[skip] {sym}: {exc}")

    if not rows:
        print("No tickers passed the options scanner gates.")
        return

    df = pd.DataFrame(rows).sort_values(["tier", "score", "inst_notional"], ascending=[True, False, False])
    print(df.to_string(index=False))

    allowed_tiers = {"MATCH", "NEAR_MATCH"} if args.include_near else {"MATCH"}
    picked = df[df["tier"].isin(allowed_tiers)]["ticker"].tolist()

    args.out_txt.write_text("\n".join(picked) + ("\n" if picked else ""), encoding="utf-8")
    args.out_json.write_text(json.dumps(df.to_dict(orient="records"), indent=2), encoding="utf-8")
    df.to_csv(args.out_csv, index=False)
    print(f"\nSaved {len(picked)} tickers -> {args.out_txt}")


if __name__ == "__main__":
    main()
