import os
from datetime import date, timedelta

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from alpaca.data.historical.option import OptionHistoricalDataClient
from alpaca.data.historical.stock import StockHistoricalDataClient, StockLatestTradeRequest
from alpaca.data.requests import OptionBarsRequest, OptionChainRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import AssetStatus
from alpaca.trading.requests import GetOptionContractsRequest

load_dotenv()

st.set_page_config(
    page_title="Alpaca Unusual Options Scanner",
    page_icon="📊",
    layout="wide",
)


def get_credentials() -> tuple[str, str]:
    """Load Alpaca keys from environment/.env first, falling back to st.secrets."""
    api_key = os.getenv("ALPACA_API_KEY", "")
    secret_key = os.getenv("ALPACA_SECRET_KEY", "")
    if not api_key and "ALPACA_API_KEY" in st.secrets:
        api_key = st.secrets["ALPACA_API_KEY"]
    if not secret_key and "ALPACA_SECRET_KEY" in st.secrets:
        secret_key = st.secrets["ALPACA_SECRET_KEY"]
    return api_key, secret_key


@st.cache_data(ttl=60, show_spinner=False)
def scan_unusual_options_alpaca(
    api_key: str,
    secret_key: str,
    paper: bool,
    underlying: str,
    days_to_expiry_max: int,
    min_volume: int,
    min_vol_oi: float,
) -> tuple[pd.DataFrame, float]:
    underlying = underlying.upper().strip()
    trade_client = TradingClient(api_key=api_key, secret_key=secret_key, paper=paper)
    opt_data_client = OptionHistoricalDataClient(api_key=api_key, secret_key=secret_key)
    stock_data_client = StockHistoricalDataClient(api_key=api_key, secret_key=secret_key)

    # 1. Latest underlying spot price
    spot_resp = stock_data_client.get_stock_latest_trade(
        StockLatestTradeRequest(symbol_or_symbols=underlying)
    )
    spot = float(spot_resp[underlying].price)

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
        return pd.DataFrame(), spot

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
    df["mid"] = (df["bid"] + df["ask"]) / 2
    df["price_ref"] = df["mid"].where(df["mid"] > 0, df["last_price"])
    df["vol_oi"] = df["day_volume"] / df["open_interest"].replace(0, pd.NA)
    df["notional"] = df["day_volume"] * df["price_ref"] * 100
    df["moneyness_pct"] = (df["strike"] - spot) / spot * 100

    filtered = df[
        (df["day_volume"] >= min_volume) & (df["vol_oi"] >= min_vol_oi)
    ].copy()

    cols = [
        "symbol",
        "expiry",
        "side",
        "strike",
        "moneyness_pct",
        "last_price",
        "bid",
        "ask",
        "day_volume",
        "open_interest",
        "vol_oi",
        "notional",
        "iv",
        "delta",
        "aggressor",
        "last_size",
    ]
    return filtered.sort_values("notional", ascending=False)[cols].reset_index(drop=True), spot


# --- UI Layout ---
st.title("📊 Alpaca Unusual Options Scanner")

env_key, env_secret = get_credentials()

with st.sidebar:
    st.header("Scanner Settings")
    ticker = st.text_input("Underlying Ticker", value="PEP").upper().strip()
    days_to_expiry_max = st.slider("Max Days to Expiry", min_value=7, max_value=180, value=45)
    min_volume = st.number_input("Min Daily Volume", min_value=1, value=100, step=50)
    min_vol_oi = st.number_input("Min Vol / OI Ratio", min_value=0.1, value=1.5, step=0.25)
    paper = st.toggle("Use Paper Trading Endpoint", value=True)

    with st.expander("API Credentials", expanded=not (env_key and env_secret)):
        api_key = st.text_input("Alpaca API Key", value=env_key, type="password")
        secret_key = st.text_input("Alpaca Secret Key", value=env_secret, type="password")

    run_btn = st.button("Run Scan", type="primary", use_container_width=True)
    if st.button("Clear Cache / Reset", use_container_width=True):
        st.cache_data.clear()
        st.session_state.pop("scan_results", None)
        st.session_state.pop("scan_meta", None)
        st.rerun()

if run_btn:
    if not api_key or not secret_key:
        st.error("Please provide your Alpaca API Key and Secret Key in the sidebar or `.env` file.")
    elif not ticker:
        st.error("Please enter a valid underlying ticker.")
    else:
        with st.spinner(f"Scanning {ticker} options chain on Alpaca..."):
            try:
                results, spot = scan_unusual_options_alpaca(
                    api_key=api_key,
                    secret_key=secret_key,
                    paper=paper,
                    underlying=ticker,
                    days_to_expiry_max=days_to_expiry_max,
                    min_volume=int(min_volume),
                    min_vol_oi=float(min_vol_oi),
                )
                st.session_state["scan_results"] = results
                st.session_state["scan_meta"] = {"ticker": ticker, "spot": spot}
            except Exception as e:
                st.error(f"Scan failed: {e}")

if "scan_results" not in st.session_state:
    st.info("Configure your filters in the sidebar and click **Run Scan** to pull unusual options activity.")
    st.stop()

results: pd.DataFrame = st.session_state["scan_results"]
meta = st.session_state["scan_meta"]

st.subheader(f"{meta['ticker']}  •  Spot: ${meta['spot']:,.2f}")

if results.empty:
    st.warning("No contracts matched your filter criteria. Try lowering Min Volume or Min Vol/OI.")
    st.stop()

# Summary Metrics
total_notional = results["notional"].sum()
call_notional = results.loc[results["side"] == "CALL", "notional"].sum()
put_notional = results.loc[results["side"] == "PUT", "notional"].sum()
ask_hits = int((results["aggressor"] == "AT_OR_ABOVE_ASK").sum())

m1, m2, m3, m4 = st.columns(4)
m1.metric("Flagged Contracts", len(results))
m2.metric("Total Est. Notional", f"${total_notional:,.0f}")
m3.metric("Call / Put Notional", f"${call_notional:,.0f} / ${put_notional:,.0f}")
m4.metric("Ask-Side Prints", ask_hits)

# Tabs
tab_table, tab_charts = st.tabs(["Flow Table", "Charts"])

with tab_table:
    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True,
        column_config={
            "strike": st.column_config.NumberColumn("Strike", format="$%.2f"),
            "moneyness_pct": st.column_config.NumberColumn("Moneyness %", format="%.2f%%"),
            "last_price": st.column_config.NumberColumn("Last", format="$%.2f"),
            "bid": st.column_config.NumberColumn("Bid", format="$%.2f"),
            "ask": st.column_config.NumberColumn("Ask", format="$%.2f"),
            "vol_oi": st.column_config.NumberColumn("Vol/OI", format="%.2f"),
            "notional": st.column_config.NumberColumn("Est. Notional", format="$%.0f"),
            "iv": st.column_config.NumberColumn("IV", format="%.2%"),
            "delta": st.column_config.NumberColumn("Delta", format="%.3f"),
        },
    )
    csv = results.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download CSV",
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
            results.groupby("side", as_index=False)["notional"]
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
            results.groupby("strike")["notional"]
            .sum()
            .sort_values(ascending=False)
            .head(15)
            .index
        )
        strike_df = (
            results[results["strike"].isin(top_strikes)]
            .groupby(["strike", "side"], as_index=False)["notional"]
            .sum()
        )
        strike_chart = (
            alt.Chart(strike_df)
            .mark_bar()
            .encode(
                x=alt.X("strike:O", title="Strike ($)", sort=alt.Sort(order="ascending")),
                y=alt.Y("notional:Q", title="Est. Notional ($)", axis=alt.Axis(format="$,.0f")),
                color=alt.Color("side:N", scale=side_colors, title="Side"),
                tooltip=[
                    alt.Tooltip("strike:O", title="Strike ($)"),
                    alt.Tooltip("side:N", title="Side"),
                    alt.Tooltip("notional:Q", title="Est. Notional", format="$,.0f"),
                ],
            )
            .properties(height=320)
        )
        st.altair_chart(strike_chart, use_container_width=True)
