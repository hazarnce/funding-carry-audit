"""
Funding-Carry Audit Harness (E0) & Headroom / Oracle Bound Evaluator (E1)
-------------------------------------------------------------------------
Transparent, zero-magic simulator and falsification harness for delta-neutral
crypto cash-and-carry (long spot + short perpetual futures).

Key checks built in:
  1. Canary leak detection (planted t+1 future feature MUST be caught).
  2. Event-replay equivalence (truncated bar-by-bar replay MUST match batch
     signals 100% and PnL within 1e-10).
  3. Total-capital accounting (spot leg + explicit perp margin buffer).
  4. Constant-notional rebalancing ('none' | 'threshold' | 'monthly') so
     multi-year rallies do not silently inflate notional or hide liquidations.
  5. Intra-8h short-perp margin stress checks using `perp_high`.
  6. Cost-aware 2-state DP Oracle Upper Bound (theoretical ceiling for ANY
     causal regime filter paying entry/exit costs).
  7. Year-by-year constant-notional funding breakdown vs. US 3M T-bill hurdle.

Usage:
  python3 e0_harness.py --demo
  python3 e0_harness.py --input-file data/BTCUSDT_8h.parquet --symbol BTCUSDT
  python3 e0_harness.py --input-file data/BTCUSDT_8h.parquet --symbol BTCUSDT --rebalance-mode none
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
import pandas as pd

PERIODS_PER_YEAR = 365 * 3  # 8-hour UTC funding settlements

USD_TBILL_3M_HURDLE = 0.0440          # 4.40% annualized USD risk-free (Dec 2026)
CARRY_ALWAYS_ON_1X_MIN = 0.0550       # E1 starting bar (1x costs)
CARRY_ORACLE_2X_MIN = USD_TBILL_3M_HURDLE + 0.0300  # ~7.40% annualized USD
TR_PPF_USD_CONTEXT_HURDLE = 0.1430    # Retrospective Dec 2025 -> Dec 2026


@dataclass(frozen=True)
class CostConfig:
    """All trading & capital costs kept explicit."""
    spot_fee_rate: float = 0.0010      # 10 bps taker
    perp_fee_rate: float = 0.0005      # 5 bps taker
    slippage_bps_per_leg: float = 3.0  # Conservative walk-the-book estimate
    transfer_cost_usd: float = 0.0     # One-time/rebalance network cost per cycle
    notional_usd: float = 3500.0       # Target notional per leg
    perp_margin_buffer_mult: float = 1.0  # 1.0 => 1x spot + 1x perp collateral = 2x total cap
    maint_margin_ratio: float = 0.05   # Simplified liquidation alert threshold
    cost_multiplier: float = 1.0       # Use 2.0 for 2x cost stress test
    rebalance_mode: str = "threshold"  # 'none' | 'threshold' | 'monthly'
    rebalance_drift_pct: float = 0.10  # Trigger rebalance when perp notional drifts >= 10%

    @property
    def total_capital_usd(self) -> float:
        return self.notional_usd * (1.0 + self.perp_margin_buffer_mult)

    @property
    def leg_cost_rate(self) -> float:
        leg_slip = self.slippage_bps_per_leg / 10_000.0
        return (self.spot_fee_rate + leg_slip) + (self.perp_fee_rate + leg_slip)

    @property
    def one_way_entry_or_exit_cost_usd(self) -> float:
        return (self.notional_usd * self.leg_cost_rate + self.transfer_cost_usd) * self.cost_multiplier


@dataclass
class BacktestSummary:
    label: str
    rebalance_mode: str
    cost_multiplier: float
    total_capital_usd: float
    notional_usd: float
    n_bars: int
    years: float
    total_pnl_usd: float
    funding_pnl_usd: float
    basis_mtm_pnl_usd: float
    trading_costs_usd: float
    ann_return_on_total_cap: float
    max_drawdown_pct: float
    pct_positive_90d_windows: float
    negative_funding_pct: float
    n_switches: int
    n_rebalances: int
    max_perp_notional_usd: float
    margin_breach_events: int
    min_margin_ratio: float


# ---------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------

def signal_always_on(_df_prefix: pd.DataFrame) -> int:
    return 1


def signal_canary_future_leak(df_prefix: pd.DataFrame, full_df: pd.DataFrame) -> int:
    """INTENTIONALLY LEAKY signal used ONLY to verify canary detection."""
    idx = len(df_prefix) - 1
    if idx + 1 >= len(full_df):
        return 0
    return 1 if float(full_df["funding_rate"].iloc[idx + 1]) > 0.0 else 0


def signal_oracle_cost_aware(full_df: pd.DataFrame, cfg: CostConfig) -> np.ndarray:
    """
    Exact cost-aware 2-state DP oracle upper bound (non-causal, E1 ONLY).
    Maximizes sum(funding_rate * target_notional) minus exact one-way switch costs.
    """
    n = len(full_df)
    funding = full_df["funding_rate"].to_numpy(dtype=float)
    bar_reward = funding * cfg.notional_usd
    sw_cost = cfg.one_way_entry_or_exit_cost_usd

    dp = np.zeros((n, 2), dtype=float)
    back = np.zeros((n, 2), dtype=int)
    dp[0, 0] = 0.0
    dp[0, 1] = -sw_cost

    for t in range(1, n):
        stay_0 = dp[t - 1, 0]
        exit_1 = dp[t - 1, 1] + bar_reward[t] - sw_cost
        if stay_0 >= exit_1:
            dp[t, 0], back[t, 0] = stay_0, 0
        else:
            dp[t, 0], back[t, 0] = exit_1, 1

        enter_0 = dp[t - 1, 0] - sw_cost
        stay_1 = dp[t - 1, 1] + bar_reward[t]
        if stay_1 >= enter_0:
            dp[t, 1], back[t, 1] = stay_1, 1
        else:
            dp[t, 1], back[t, 1] = enter_0, 0

    path = np.zeros(n, dtype=int)
    path[-1] = int(np.argmax(dp[-1]))
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


# ---------------------------------------------------------------------------
# E0 Audit Checks
# ---------------------------------------------------------------------------

def check_data_schema(df: pd.DataFrame) -> None:
    required = {"timestamp_utc", "spot_close", "perp_close", "funding_rate"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if not df["timestamp_utc"].is_monotonic_increasing:
        raise ValueError("timestamp_utc must be strictly increasing.")
    if df["timestamp_utc"].duplicated().any():
        raise ValueError("Duplicate timestamps detected in timestamp_utc.")
    if df[list(required - {"timestamp_utc"})].isna().any().any():
        raise ValueError("NaN values found in core price/funding columns.")


def run_causality_canary_test(
    df: pd.DataFrame,
    signal_fn_full: Callable[[pd.DataFrame], np.ndarray],
    test_indices: Optional[List[int]] = None,
    seed_perturbation: float = 0.05,
) -> Tuple[bool, Optional[int]]:
    """Mutates strictly future rows (t+1:) and checks whether signal(t) changes."""
    n = len(df)
    if test_indices is None:
        step = max(1, (n - 2) // 50)
        test_indices = list(range(10, n - 1, step))

    base_signals = signal_fn_full(df)
    for t in test_indices:
        mutated = df.copy()
        mutated.iloc[t + 1 :, mutated.columns.get_loc("funding_rate")] = (
            -mutated.iloc[t + 1 :, mutated.columns.get_loc("funding_rate")] - seed_perturbation
        )
        mutated.iloc[t + 1 :, mutated.columns.get_loc("perp_close")] *= 1.25
        mutated.iloc[t + 1 :, mutated.columns.get_loc("spot_close")] *= 0.80

        mutated_signals = signal_fn_full(mutated)
        if int(mutated_signals[t]) != int(base_signals[t]):
            return True, t
    return False, None


def compute_vectorized_signals(
    df: pd.DataFrame, step_signal_fn: Callable[[pd.DataFrame], int]
) -> np.ndarray:
    return np.array([step_signal_fn(df.iloc[: i + 1]) for i in range(len(df))], dtype=int)


# ---------------------------------------------------------------------------
# Core Simulator with Constant-Notional Rebalancing
# ---------------------------------------------------------------------------

def simulate_carry(
    df: pd.DataFrame,
    signals: np.ndarray,
    cfg: CostConfig,
    label: str,
) -> Tuple[BacktestSummary, pd.DataFrame]:
    """
    Bar-by-bar auditable simulator for long-spot / short-perp carry.

    Rebalance modes:
      - 'none': fixed units entered on day 1 (reproduces classic notional-drift
        and short-leg liquidation trap during multi-year rallies).
      - 'threshold': resets units back to `cfg.notional_usd` (and tops up/resets
        perp collateral from realized delta-neutral leg gains) whenever perp
        notional drifts >= `cfg.rebalance_drift_pct` from target. Charges fee +
        slippage strictly on the delta USD rebalanced.
      - 'monthly': same reset at every UTC calendar month boundary.
    """
    check_data_schema(df)
    n = len(df)
    if len(signals) != n:
        raise ValueError(f"signals length ({len(signals)}) != dataframe length ({n})")
    if cfg.rebalance_mode not in {"none", "threshold", "monthly"}:
        raise ValueError(f"Invalid rebalance_mode: {cfg.rebalance_mode}")

    ts = pd.to_datetime(df["timestamp_utc"], utc=True)
    months = ts.dt.tz_localize(None).dt.to_period("M").to_numpy()
    spot = df["spot_close"].to_numpy(dtype=float)
    perp = df["perp_close"].to_numpy(dtype=float)
    perp_high = df["perp_high"].to_numpy(dtype=float) if "perp_high" in df.columns else perp
    funding = df["funding_rate"].to_numpy(dtype=float)

    prev_pos = 0
    units = 0.0
    perp_entry_price = 0.0
    base_perp_collateral = cfg.notional_usd * cfg.perp_margin_buffer_mult
    cum_funding_in_trade = 0.0

    equity = np.zeros(n, dtype=float)
    funding_pnl_arr = np.zeros(n, dtype=float)
    basis_pnl_arr = np.zeros(n, dtype=float)
    cost_arr = np.zeros(n, dtype=float)
    margin_ratio_arr = np.full(n, np.nan, dtype=float)

    cum_equity = cfg.total_capital_usd
    total_funding = 0.0
    total_basis = 0.0
    total_costs = 0.0
    n_switches = 0
    n_rebalances = 0
    max_perp_notional = 0.0
    margin_breaches = 0
    min_margin_ratio = float("inf")

    one_way_cost = cfg.one_way_entry_or_exit_cost_usd

    for t in range(n):
        bar_funding = 0.0
        bar_basis = 0.0
        bar_cost = 0.0

        # 1. Realize PnL for position held into settlement t
        if prev_pos == 1 and t > 0:
            bar_basis = units * ((spot[t] - spot[t - 1]) - (perp[t] - perp[t - 1]))
            perp_notional_now = units * perp[t]
            max_perp_notional = max(max_perp_notional, perp_notional_now)
            bar_funding = funding[t] * perp_notional_now
            cum_funding_in_trade += bar_funding

            worst_perp_notional = units * max(perp[t], perp_high[t])
            unrealized_short_loss = units * (max(perp[t], perp_high[t]) - perp_entry_price)
            avail_collateral = base_perp_collateral + cum_funding_in_trade - unrealized_short_loss
            m_ratio = avail_collateral / max(worst_perp_notional, 1e-9)
            margin_ratio_arr[t] = m_ratio
            min_margin_ratio = min(min_margin_ratio, m_ratio)
            if m_ratio < cfg.maint_margin_ratio:
                margin_breaches += 1

        # 2. Switch or rebalance at bar t close
        target_pos = int(signals[t])
        if target_pos != prev_pos:
            bar_cost = one_way_cost
            n_switches += 1
            if target_pos == 1:
                units = cfg.notional_usd / spot[t]
                perp_entry_price = perp[t]
                cum_funding_in_trade = 0.0
                max_perp_notional = max(max_perp_notional, units * perp[t])
            else:
                units = 0.0
                perp_entry_price = 0.0
                cum_funding_in_trade = 0.0
            prev_pos = target_pos
        elif prev_pos == 1 and t > 0 and cfg.rebalance_mode != "none":
            perp_notional_now = units * perp[t]
            drift = abs(perp_notional_now - cfg.notional_usd) / cfg.notional_usd
            do_rebal = (
                (cfg.rebalance_mode == "threshold" and drift >= cfg.rebalance_drift_pct)
                or (cfg.rebalance_mode == "monthly" and months[t] != months[t - 1])
            )
            if do_rebal:
                delta_usd = abs(perp_notional_now - cfg.notional_usd)
                bar_cost = delta_usd * cfg.leg_cost_rate * cfg.cost_multiplier
                units = cfg.notional_usd / spot[t]
                perp_entry_price = perp[t]
                cum_funding_in_trade = 0.0
                n_rebalances += 1

        total_funding += bar_funding
        total_basis += bar_basis
        total_costs += bar_cost
        cum_equity += bar_funding + bar_basis - bar_cost

        funding_pnl_arr[t] = bar_funding
        basis_pnl_arr[t] = bar_basis
        cost_arr[t] = bar_cost
        equity[t] = cum_equity

    years = max(n / PERIODS_PER_YEAR, 1e-9)
    total_pnl = cum_equity - cfg.total_capital_usd
    ann_ret = (cum_equity / cfg.total_capital_usd) ** (1.0 / years) - 1.0 if cum_equity > 0 else -1.0

    running_max = np.maximum.accumulate(equity)
    dd = (equity - running_max) / np.maximum(running_max, 1e-9)
    max_dd_pct = float(abs(dd.min()))

    win = 90 * 3
    if n > win:
        pct_pos_90d = float(((equity[win:] - equity[:-win]) > 0).mean())
    else:
        pct_pos_90d = float(total_pnl > 0)

    summary = BacktestSummary(
        label=label,
        rebalance_mode=cfg.rebalance_mode,
        cost_multiplier=cfg.cost_multiplier,
        total_capital_usd=cfg.total_capital_usd,
        notional_usd=cfg.notional_usd,
        n_bars=n,
        years=years,
        total_pnl_usd=total_pnl,
        funding_pnl_usd=total_funding,
        basis_mtm_pnl_usd=total_basis,
        trading_costs_usd=total_costs,
        ann_return_on_total_cap=ann_ret,
        max_drawdown_pct=max_dd_pct,
        pct_positive_90d_windows=pct_pos_90d,
        negative_funding_pct=float((funding < 0).mean()),
        n_switches=n_switches,
        n_rebalances=n_rebalances,
        max_perp_notional_usd=max_perp_notional,
        margin_breach_events=margin_breaches,
        min_margin_ratio=min_margin_ratio if min_margin_ratio != float("inf") else 1.0,
    )

    detail = pd.DataFrame({
        "timestamp_utc": df["timestamp_utc"],
        "signal": signals,
        "funding_pnl_usd": funding_pnl_arr,
        "basis_pnl_usd": basis_pnl_arr,
        "cost_usd": cost_arr,
        "equity_usd": equity,
        "margin_ratio": margin_ratio_arr,
    })
    return summary, detail


def run_event_replay_equivalence(
    df: pd.DataFrame,
    step_signal_fn: Callable[[pd.DataFrame], int],
    cfg: CostConfig,
) -> Tuple[bool, float]:
    batch_signals = compute_vectorized_signals(df, step_signal_fn)
    replay_signals = np.zeros(len(df), dtype=int)
    for t in range(len(df)):
        replay_signals[t] = int(step_signal_fn(df.iloc[: t + 1].copy()))

    signals_match = bool(np.array_equal(batch_signals, replay_signals))
    sum_batch, _ = simulate_carry(df, batch_signals, cfg, label="batch")
    sum_replay, _ = simulate_carry(df, replay_signals, cfg, label="replay")
    pnl_diff = abs(sum_batch.total_pnl_usd - sum_replay.total_pnl_usd)
    return bool(signals_match and pnl_diff < 1e-10), float(pnl_diff)


def compute_yearly_funding_table(df: pd.DataFrame, buffer_mult: float = 1.0) -> pd.DataFrame:
    """Constant-notional gross funding summary per calendar year (pre-fee)."""
    tmp = df.copy()
    tmp["year"] = pd.to_datetime(tmp["timestamp_utc"], utc=True).dt.year
    grp = tmp.groupby("year").agg(
        bars=("funding_rate", "count"),
        mean_8h_bps=("funding_rate", lambda s: s.mean() * 10_000.0),
        neg_pct=("funding_rate", lambda s: (s < 0).mean() * 100.0),
        ann_gross_notional_pct=("funding_rate", lambda s: s.mean() * PERIODS_PER_YEAR * 100.0),
    )
    grp["ann_gross_total_cap_pct"] = grp["ann_gross_notional_pct"] / (1.0 + buffer_mult)
    return grp.round(2)


def make_synthetic_demo_data(n_bars: int = 3285, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2023-12-20 00:00:00+00:00", periods=n_bars, freq="8h")
    regime = np.zeros(n_bars, dtype=int)
    for t in range(1, n_bars):
        p_stay = 0.96 if regime[t - 1] == 0 else 0.89
        regime[t] = regime[t - 1] if rng.random() < p_stay else (1 - regime[t - 1])

    funding = np.clip(
        np.where(regime == 0, rng.normal(0.00010, 0.00007, n_bars), rng.normal(-0.00006, 0.00006, n_bars)),
        -0.0010,
        0.0012,
    )
    spot = 42_000.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.015, n_bars)))
    basis_bps = np.zeros(n_bars)
    for t in range(1, n_bars):
        target = 8.0 if regime[t] == 0 else -6.0
        basis_bps[t] = 0.85 * basis_bps[t - 1] + 0.15 * target + rng.normal(0, 6.0)
    perp = spot * (1.0 + basis_bps / 10_000.0)
    perp_high = perp * (1.0 + np.abs(rng.normal(0.010, 0.012, n_bars)))

    return pd.DataFrame({
        "timestamp_utc": ts,
        "spot_close": spot,
        "perp_close": perp,
        "perp_high": perp_high,
        "funding_rate": funding,
    })


def load_input_file(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    return df.sort_values("timestamp_utc").reset_index(drop=True)


def print_summary_table(summaries: List[BacktestSummary]) -> None:
    header = (
        f"{'Run':<24} {'Reb':<9} {'Cost':>4} {'AnnRet(Tot)':>11} {'Funding$':>9} "
        f"{'Basis$':>8} {'Costs$':>8} {'MaxNot$':>9} {'MaxDD':>7} {'Sw':>3} {'Reb#':>4} {'Brch':>4}"
    )
    print(header)
    print("-" * len(header))
    for s in summaries:
        print(
            f"{s.label:<24} {s.rebalance_mode:<9} {s.cost_multiplier:>3.0f}x "
            f"{s.ann_return_on_total_cap*100:>10.2f}% {s.funding_pnl_usd:>9.2f} "
            f"{s.basis_mtm_pnl_usd:>8.2f} {s.trading_costs_usd:>8.2f} "
            f"{s.max_perp_notional_usd:>9.0f} {s.max_drawdown_pct*100:>6.2f}% "
            f"{s.n_switches:>3d} {s.n_rebalances:>4d} {s.margin_breach_events:>4d}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="E0 Funding-Carry Audit Harness & E1 Evaluator")
    parser.add_argument("--demo", action="store_true", help="Run on synthetic 3-year BTC-like demo data")
    parser.add_argument("--input-file", type=str, default=None, help="Path to aligned 8h Parquet or CSV")
    parser.add_argument("--symbol", type=str, default="BTCUSDT")
    parser.add_argument("--notional", type=float, default=3500.0)
    parser.add_argument("--margin-buffer", type=float, default=1.0)
    parser.add_argument("--rebalance-mode", choices=["none", "threshold", "monthly"], default="threshold")
    parser.add_argument("--rebalance-drift", type=float, default=0.10)
    args = parser.parse_args()

    if args.input_file:
        df = load_input_file(Path(args.input_file))
        data_source = f"{args.symbol} ({args.input_file})"
    else:
        df = make_synthetic_demo_data()
        data_source = f"SYNTHETIC DEMO ({len(df)} x 8h bars, ~3.0y)"

    check_data_schema(df)
    cfg_1x = CostConfig(
        notional_usd=args.notional,
        perp_margin_buffer_mult=args.margin_buffer,
        cost_multiplier=1.0,
        rebalance_mode=args.rebalance_mode,
        rebalance_drift_pct=args.rebalance_drift,
    )
    cfg_2x = CostConfig(
        notional_usd=args.notional,
        perp_margin_buffer_mult=args.margin_buffer,
        cost_multiplier=2.0,
        rebalance_mode=args.rebalance_mode,
        rebalance_drift_pct=args.rebalance_drift,
    )

    print(f"=== E0 AUDIT HARNESS: {data_source} ===")
    print(f"Total deployed capital: ${cfg_1x.total_capital_usd:,.2f} "
          f"(target notional=${cfg_1x.notional_usd:,.2f}, buffer={cfg_1x.perp_margin_buffer_mult:.1f}x, "
          f"rebalance={cfg_1x.rebalance_mode})")
    print(f"Negative funding bars:  {(df['funding_rate'] < 0).mean()*100:.1f}%")
    print(f"One-way switch cost:    ${cfg_1x.one_way_entry_or_exit_cost_usd:.2f} (1x) | "
          f"${cfg_2x.one_way_entry_or_exit_cost_usd:.2f} (2x)\n")

    canary_caught, leak_idx = run_causality_canary_test(
        df,
        signal_fn_full=lambda d: np.array(
            [signal_canary_future_leak(d.iloc[: i + 1], d) for i in range(len(d))], dtype=int
        ),
    )
    clean_leaked, clean_idx = run_causality_canary_test(
        df, signal_fn_full=lambda d: np.ones(len(d), dtype=int)
    )
    replay_ok, pnl_diff = run_event_replay_equivalence(df, signal_always_on, cfg_1x)

    print(f"[E0.1] Canary leak test (planted t+1): {'PASS (CAUGHT)' if canary_caught else 'FAIL'} (bar {leak_idx})")
    print(f"[E0.1] Clean baseline leak test:       {'PASS (CLEAN)' if not clean_leaked else f'FAIL ({clean_idx})'}")
    print(f"[E0.2] Event-replay equivalence:       {'PASS' if replay_ok else 'FAIL'} (max |PnL diff|=${pnl_diff:.2e})\n")

    if not (canary_caught and not clean_leaked and replay_ok):
        raise SystemExit("E0 FAILED. Fix harness before trusting any E1+ result.")

    print("=== CONSTANT-NOTIONAL GROSS FUNDING BY YEAR (PRE-FEE) ===")
    print(compute_yearly_funding_table(df, args.margin_buffer).to_string())
    print()

    sig_always = np.ones(len(df), dtype=int)
    sig_oracle_1x = signal_oracle_cost_aware(df, cfg_1x)
    sig_oracle_2x = signal_oracle_cost_aware(df, cfg_2x)

    s_a1, _ = simulate_carry(df, sig_always, cfg_1x, "Always-on carry")
    s_a2, _ = simulate_carry(df, sig_always, cfg_2x, "Always-on carry")
    s_o1, _ = simulate_carry(df, sig_oracle_1x, cfg_1x, "Oracle DP (cost-aware)")
    s_o2, _ = simulate_carry(df, sig_oracle_2x, cfg_2x, "Oracle DP (cost-aware)")

    print("=== E1 HEADROOM & ORACLE BOUND (ON TOTAL DEPLOYED CAPITAL) ===")
    print_summary_table([s_a1, s_a2, s_o1, s_o2])

    print("\n=== DUAL HURDLE VERDICT ===")
    headroom_pp = (s_o1.ann_return_on_total_cap - s_a1.ann_return_on_total_cap) * 100
    print(f"Oracle headroom vs always-on (1x):  {headroom_pp:+.2f} pp")
    print(f"Hurdle 1A (Always-on 1x >= 5.50%):  {'PASS' if s_a1.ann_return_on_total_cap >= CARRY_ALWAYS_ON_1X_MIN else 'FAIL'} "
          f"({s_a1.ann_return_on_total_cap*100:.2f}%)")
    print(f"Hurdle 1B (Oracle 2x    >= 7.40%):  {'PASS' if s_o2.ann_return_on_total_cap >= CARRY_ORACLE_2X_MIN else 'FAIL'} "
          f"({s_o2.ann_return_on_total_cap*100:.2f}% vs US 3M T-bill 4.40% + 3 pp)")
    print(f"Hurdle 2  (TR PPF USD ~14.30% ctx): "
          f"{'BEAT' if s_a1.ann_return_on_total_cap >= TR_PPF_USD_CONTEXT_HURDLE else 'BELOW (diversification only)'} "
          f"({s_a1.ann_return_on_total_cap*100:.2f}%)")


if __name__ == "__main__":
    main()
