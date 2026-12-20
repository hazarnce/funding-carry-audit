# Case Study: Auditing Crypto Cash-and-Carry on Real Binance Data (2023–2026)

Most public crypto funding-rate arbitrage posts advertise "10–15% risk-free APY" based on headline 8-hour funding averages. Those numbers usually omit collateral buffers, notional drift during rallies, intra-period liquidation spikes, basis mark-to-market, trading costs, and lookahead checks.

This one-page case study documents a minimal, reproducible falsification audit built on **4,289 aligned 8-hour UTC settlements** per asset from Binance public archives (`data.binance.vision`, Jan 2023 – Nov 2026).

## 1. The Live Backtest Bug Caught Mid-Audit
An initial fixed-unit simulation (`--rebalance-mode none`) opened `$3,500` long spot / short perp in Jan 2023 when `BTCUSDT` traded at `$16,513`. As BTC rallied to a `$126,209` peak:
- Fixed units drifted to **~7.6× the intended notional** (`~$26,750`).
- Funding PnL looked inflated, producing a misleading **11.91% annualized** headline return.
- Beneath that number, the short perp leg triggered **3,402 margin breach events** out of 4,289 bars. In live trading, the short leg would have been liquidated long before the headline return existed.

Adding explicit constant-notional rebalancing (`--rebalance-mode threshold`, 10% drift) and checking worst-case intra-8h `perp_high` immediately eliminated both illusions.

## 2. Verified Rebalanced Results (Total Deployed Capital = 2× Notional)
Capital denominator assumes `1.0× spot + 1.0× perp margin buffer = $7,000` for `$3,500` notional per leg.

| Metric | BTCUSDT (2023–2026) | ETHUSDT (2023–2026) |
|---|---:|---:|
| Gross funding on notional (pre-fee) | 7.16% | 7.19% |
| **Gross funding on 2× total cap (pre-fee)** | **3.58%** | **3.60%** |
| 2026 Jan–Nov gross on 2× total cap | 1.69% (23.45% neg bars) | 1.09% (28.84% neg bars) |
| **Net rebalanced return (1× costs)** | **3.22%** (61 reb, `$57.74`) | **3.10%** (107 reb, `$100.88`) |
| Net rebalanced return (2× costs) | 3.03% | 2.76% |
| Margin breach events (intra-8h `perp_high`) | 0 | 0 |
| **Cost-aware DP Oracle headroom (1×)** | **+0.00 pp** | **+0.05 pp** |

## 3. Conclusion
- Against a **~4.40% risk-free US 3-month Treasury bill** hurdle (Dec 2026), plain BTC/ETH cash-and-carry with a 1× margin buffer **underperformed risk-free T-bills even before fees and slippage**.
- Even with **perfect future knowledge** of every funding rate (exact 2-state DP oracle paying realistic switching costs), a regime-switching filter adds only **0.00–0.05 percentage points**—meaning building EMA, HMM, or ML regime classifiers on top of this trade is not worth the engineering or overfitting risk.

## 4. What This Audit Does *Not* Claim
- Does not cover other venues, unified/portfolio margin accounts, earlier bull cycles, or mid-cap altcoin perpetuals.
- Uses 8-hour settlement closes plus intra-8h `perp_high` rather than full L2 tick-level order-book replay.
- Research and software-engineering demonstration only; not investment, tax, or legal advice.

## 5. Reproduce Everything
```bash
pytest -v
python3 build_binance_parquet.py --symbol BTCUSDT --start 2023-01 --end 2026-11
python3 e0_harness.py --input-file data/BTCUSDT_8h.parquet --symbol BTCUSDT --rebalance-mode threshold
```
