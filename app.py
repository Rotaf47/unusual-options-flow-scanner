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