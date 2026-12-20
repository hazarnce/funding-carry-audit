# funding-carry-audit

**A minimal, zero-magic falsification harness for crypto delta-neutral cash-and-carry strategies (long spot + short perpetual futures).**

Most public funding-rate arbitrage tutorials show "10–15% risk-free APY" using headline average rates—quietly ignoring **perp margin buffers**, **notional drift during rallies**, **intra-period liquidation spikes**, **negative-funding regimes**, **trading fees/slippage**, and **lookahead bias**.

This repository exists to **falsify** strategies cleanly before risking real capital.

## What It Tests
- **E0.1 Canary Leak Detection:** Mutates strictly future rows (`t+1:`) and asserts that a deliberately planted lookahead signal is caught while clean baselines pass.
- **E0.2 Event-Replay Equivalence:** Replays history strictly one bar at a time (truncated prefixes only) and asserts 100% identical signals and PnL within `$1e-10`.
- **Constant-Notional Rebalancing:** Supports `none`, `threshold` (e.g., 10% drift), and `monthly` rebalancing so multi-year bull runs do not silently inflate notional size or hide short-leg liquidations.
- **Intra-8h Margin Stress:** Checks worst-case short-perp collateral ratio using intra-period `perp_high`.
- **Cost-Aware DP Oracle Upper Bound:** Computes the exact theoretical ceiling for *any* causal regime filter (HMM, EMA, LightGBM) paying entry/exit costs via 2-state dynamic programming.

## Real Binance Data Result (Jan 2023 – Nov 2026)
Run on **4,289 aligned 8-hour UTC settlements** per asset downloaded directly from `data.binance.vision` (`build_binance_parquet.py`).

### Classic Backtest Bug Caught Live
On raw `BTCUSDT` without constant-notional rebalancing (`--rebalance-mode none`), fixed units entered at `$16,513` in Jan 2023 drifted to **~7.6× initial notional** at the `$126,209` peak—inflating apparent annualized return to **11.91%** while triggering **3,402 short-leg margin breaches** out of 4,289 bars.

### Honest Constant-Notional Gross Funding (Pre-Fee)
Total capital denominator assumes `1.0x spot + 1.0x perp collateral buffer = 2.0x notional`.

| Year | BTCUSDT Gross (Notional) | BTCUSDT Gross (**2x Total Cap**) | BTC Neg % | ETHUSDT Gross (Notional) | ETHUSDT Gross (**2x Total Cap**) | ETH Neg % |
|---|---:|---:|---:|---:|---:|---:|
| 2023 | 7.86% | **3.93%** | 10.15% | 8.26% | **4.13%** | 9.14% |
| 2024 | 11.92% | **5.96%** | 8.38% | 12.96% | **6.48%** | 4.19% |
| 2025 | 5.13% | **2.56%** | 12.88% | 4.93% | **2.46%** | 16.16% |
| 2026 (Jan–Nov) | 3.39% | **1.69%** | 23.45% | 2.19% | **1.09%** | 28.84% |
| **2023–2026 Total** | **7.16%** | **3.58%** | **13.5%** | **7.19%** | **3.60%** | **14.3%** |

**Takeaway:** Against a **~4.40% risk-free US 3-month Treasury bill** hurdle (Dec 2026), plain BTC/ETH cash-and-carry with a 1× margin buffer **lost to risk-free T-bills even before fees and slippage**, and dropped to **1.09%–1.69% gross** in 2026.

### Net Rebalanced Results (`--rebalance-mode threshold`, 10% drift, 1× buffer)
- **BTCUSDT (2023–2026):** **3.22% net** (1× costs, 61 rebalances, `$57.74` costs, `0` margin breaches) / **3.03% net** (2× costs). Cost-aware DP Oracle: **3.22%** (**+0.00 pp** headroom).
- **ETHUSDT (2023–2026):** **3.10% net** (1× costs, 107 rebalances, `$100.88` costs, `0` margin breaches) / **2.76% net** (2× costs). Cost-aware DP Oracle: **3.15%** (**+0.05 pp** headroom).

Even with **perfect foresight** of every funding rate over nearly four years, regime-switching models add **0.00–0.05 pp** on BTC/ETH carry after realistic switching costs.

## Quickstart
```bash
pip install -r requirements.txt

# 1. Run unit tests
pytest -v

# 2. Run on built-in synthetic demo data
python3 e0_harness.py --demo

# 3. Download real public Binance archives (no API key required)
python3 build_binance_parquet.py --symbol BTCUSDT --start 2023-01 --end 2026-11
python3 build_binance_parquet.py --symbol ETHUSDT --start 2023-01 --end 2026-11

# 4. Audit with constant-notional rebalancing
python3 e0_harness.py --input-file data/BTCUSDT_8h.parquet --symbol BTCUSDT --rebalance-mode threshold

# 5. Reproduce the fixed-unit notional-drift bug
python3 e0_harness.py --input-file data/BTCUSDT_8h.parquet --symbol BTCUSDT --rebalance-mode none
```

## Files
- `e0_harness.py` — Audit harness, simulator, DP oracle bound, and yearly reporting.
- `build_binance_parquet.py` — Public `data.binance.vision` downloader & 8h UTC aligner.
- `tests/test_e0_harness.py` — Unit tests for causality, replay parity, rebalancing, DP oracle, and schema checks.

## Disclaimer
Research and software engineering project only. Not investment, tax, or legal advice. Always verify current exchange fees, liquidation mechanics, and local regulations before deploying real capital.
