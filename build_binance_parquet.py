"""
Public Binance Archive Downloader -> Aligned 8h Parquet Builder
---------------------------------------------------------------
Fetches FREE, API-KEY-FREE public historical ZIPs from data.binance.vision:
  - Spot monthly klines (1h)
  - USD-M Futures monthly klines (1h)
  - USD-M Futures monthly funding rates (8h UTC settlements)

Aligns all three series strictly onto exact 8h UTC funding settlement
timestamps and saves per-symbol Parquet files directly readable by
`e0_harness.py`.

Usage (run locally on your machine with internet access):
  pip install pandas pyarrow requests
  python3 build_binance_parquet.py --symbol BTCUSDT --start 2023-01 --end 2026-11
  python3 build_binance_parquet.py --symbol ETHUSDT --start 2023-01 --end 2026-11
"""

from __future__ import annotations

import argparse
import io
import time
import zipfile
from pathlib import Path
from typing import List

import pandas as pd
import requests

BASE_URL = "https://data.binance.vision/data"


def month_range(start_ym: str, end_ym: str) -> List[str]:
    periods = pd.period_range(start=start_ym, end=end_ym, freq="M")
    return [p.strftime("%Y-%m") for p in periods]


def fetch_zip_csv(url: str, retries: int = 3, pause: float = 0.5) -> pd.DataFrame:
    for attempt in range(1, retries + 1):
        resp = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"})
        if resp.status_code == 404:
            print(f"  [skip 404] {url}")
            return pd.DataFrame()
        if resp.status_code == 200:
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                name = zf.namelist()[0]
                with zf.open(name) as f:
                    # Peek first line to detect header presence
                    first = f.readline().decode("utf-8")
                    f.seek(0)
                    has_header = any(ch.isalpha() for ch in first.split(",")[0])
                    return pd.read_csv(f, header=0 if has_header else None)
        time.sleep(pause * attempt)
    raise RuntimeError(f"Failed after {retries} retries: {url}")


def load_klines(kind: str, symbol: str, months: List[str]) -> pd.DataFrame:
    """kind: 'spot' or 'futures/um'."""
    frames = []
    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_vol", "trades", "taker_buy_base",
        "taker_buy_quote", "ignore",
    ]
    for ym in months:
        url = f"{BASE_URL}/{kind}/monthly/klines/{symbol}/1h/{symbol}-1h-{ym}.zip"
        df = fetch_zip_csv(url)
        if df.empty:
            continue
        df.columns = cols[: len(df.columns)]
        # Binance spot switched to microseconds in 2025; normalize cleanly
        raw_ts = pd.to_numeric(df["open_time"], errors="coerce")
        unit = "us" if raw_ts.median() > 1e14 else "ms"
        df["timestamp_utc"] = pd.to_datetime(raw_ts, unit=unit, utc=True)
        for c in ("open", "high", "low", "close"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        frames.append(df[["timestamp_utc", "open", "high", "low", "close"]])
    if not frames:
        raise RuntimeError(f"No kline data downloaded for {kind} {symbol}")
    out = pd.concat(frames, ignore_index=True).drop_duplicates("timestamp_utc")
    return out.sort_values("timestamp_utc").reset_index(drop=True)


def load_funding(symbol: str, months: List[str]) -> pd.DataFrame:
    frames = []
    for ym in months:
        url = f"{BASE_URL}/futures/um/monthly/fundingRate/{symbol}/{symbol}-fundingRate-{ym}.zip"
        df = fetch_zip_csv(url)
        if df.empty:
            continue
        df.columns = ["calc_time", "funding_interval_hours", "last_funding_rate"][: len(df.columns)]
        raw_ts = pd.to_numeric(df["calc_time"], errors="coerce")
        unit = "us" if raw_ts.median() > 1e14 else "ms"
        # Round to nearest minute to avoid 1ms Binance timestamp jitter (e.g. 00:00:00.001)
        df["timestamp_utc"] = pd.to_datetime(raw_ts, unit=unit, utc=True).dt.round("min")
        rate_col = "last_funding_rate" if "last_funding_rate" in df.columns else df.columns[-1]
        df["funding_rate"] = pd.to_numeric(df[rate_col], errors="coerce")
        frames.append(df[["timestamp_utc", "funding_rate"]])
    if not frames:
        raise RuntimeError(f"No funding data downloaded for {symbol}")
    out = pd.concat(frames, ignore_index=True).drop_duplicates("timestamp_utc")
    return out.sort_values("timestamp_utc").reset_index(drop=True)


def align_to_8h_settlements(
    spot_1h: pd.DataFrame, perp_1h: pd.DataFrame, funding: pd.DataFrame
) -> pd.DataFrame:
    """
    Aggregates intra-8h perp HIGH over each [t-8h, t) window so the harness
    catches intra-period short-leg margin stress, then aligns close prices
    strictly to each UTC funding settlement timestamp.
    """
    perp = perp_1h.copy().set_index("timestamp_utc")
    perp_high_8h = perp["high"].rolling("8h", closed="left").max().rename("perp_high")
    perp_close = perp["close"].rename("perp_close")
    perp_aligned = pd.concat([perp_close, perp_high_8h], axis=1).reset_index()

    spot_aligned = spot_1h[["timestamp_utc", "close"]].rename(columns={"close": "spot_close"})

    merged = (
        funding.merge(spot_aligned, on="timestamp_utc", how="inner")
        .merge(perp_aligned, on="timestamp_utc", how="inner")
        .dropna()
        .sort_values("timestamp_utc")
        .reset_index(drop=True)
    )
    # Audit timestamp spacing
    diffs = merged["timestamp_utc"].diff().dropna()
    bad_gaps = (diffs != pd.Timedelta(hours=8)).sum()
    if bad_gaps:
        print(f"  [audit warn] {bad_gaps} non-8h gaps detected in aligned series.")
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Build aligned 8h Parquet from data.binance.vision")
    parser.add_argument("--symbol", type=str, default="BTCUSDT")
    parser.add_argument("--start", type=str, default="2023-01", help="YYYY-MM")
    parser.add_argument("--end", type=str, default="2026-11", help="YYYY-MM")
    parser.add_argument("--out-dir", type=str, default="data")
    args = parser.parse_args()

    months = month_range(args.start, args.end)
    print(f"Downloading {args.symbol} ({args.start} -> {args.end}, {len(months)} months)...")
    spot = load_klines("spot", args.symbol, months)
    perp = load_klines("futures/um", args.symbol, months)
    funding = load_funding(args.symbol, months)

    aligned = align_to_8h_settlements(spot, perp, funding)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.symbol}_8h.parquet"
    aligned.to_parquet(out_path, index=False)
    print(f"Saved {len(aligned)} aligned 8h bars -> {out_path}")


if __name__ == "__main__":
    main()
