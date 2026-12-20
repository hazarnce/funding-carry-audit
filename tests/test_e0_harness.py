"""Unit tests for the E0 Funding-Carry Audit Harness."""

import numpy as np
import pandas as pd
import pytest

import e0_harness as h


def _make_rally_df(n_bars: int = 120) -> pd.DataFrame:
    """Synthetic 4x rally with constant positive funding to expose notional drift."""
    ts = pd.date_range("2024-01-01 00:00:00+00:00", periods=n_bars, freq="8h")
    spot = np.linspace(20_000.0, 80_000.0, n_bars)
    perp = spot * 1.0005
    perp_high = perp * 1.02
    funding = np.full(n_bars, 0.0001)
    return pd.DataFrame({
        "timestamp_utc": ts,
        "spot_close": spot,
        "perp_close": perp,
        "perp_high": perp_high,
        "funding_rate": funding,
    })


def test_canary_catches_future_leak():
    df = h.make_synthetic_demo_data(n_bars=200, seed=7)
    caught, idx = h.run_causality_canary_test(
        df,
        signal_fn_full=lambda d: np.array(
            [h.signal_canary_future_leak(d.iloc[: i + 1], d) for i in range(len(d))], dtype=int
        ),
    )
    assert caught is True
    assert idx is not None


def test_clean_baseline_passes_canary():
    df = h.make_synthetic_demo_data(n_bars=200, seed=7)
    leaked, _ = h.run_causality_canary_test(df, signal_fn_full=lambda d: np.ones(len(d), dtype=int))
    assert leaked is False


def test_event_replay_equivalence():
    df = h.make_synthetic_demo_data(n_bars=200, seed=7)
    cfg = h.CostConfig(rebalance_mode="threshold")
    ok, pnl_diff = h.run_event_replay_equivalence(df, h.signal_always_on, cfg)
    assert ok is True
    assert pnl_diff < 1e-10


def test_rebalancing_prevents_runaway_notional_and_margin_breaches():
    df = _make_rally_df(n_bars=120)
    sig = np.ones(len(df), dtype=int)

    cfg_none = h.CostConfig(notional_usd=3500.0, perp_margin_buffer_mult=1.0, rebalance_mode="none")
    cfg_reb = h.CostConfig(
        notional_usd=3500.0, perp_margin_buffer_mult=1.0, rebalance_mode="threshold", rebalance_drift_pct=0.10
    )
    s_none, _ = h.simulate_carry(df, sig, cfg_none, "no-rebalance")
    s_reb, _ = simulate_carry_res = h.simulate_carry(df, sig, cfg_reb, "threshold-rebalance")

    assert s_none.max_perp_notional_usd > 3.5 * cfg_none.notional_usd
    assert s_none.margin_breach_events > 0

    assert s_reb.n_rebalances > 0
    assert s_reb.trading_costs_usd > s_none.trading_costs_usd
    assert s_reb.max_perp_notional_usd < 1.2 * cfg_reb.notional_usd
    assert s_reb.margin_breach_events == 0


def test_oracle_dp_beats_or_equals_always_on_on_constant_notional_funding():
    df = h.make_synthetic_demo_data(n_bars=400, seed=123)
    cfg = h.CostConfig(rebalance_mode="none")
    sig_always = np.ones(len(df), dtype=int)
    sig_oracle = h.signal_oracle_cost_aware(df, cfg)

    # Objective maximized by DP: sum(funding_rate * notional) - switch_costs
    f = df["funding_rate"].to_numpy(dtype=float) * cfg.notional_usd
    sw = cfg.one_way_entry_or_exit_cost_usd

    def dp_obj(sig: np.ndarray) -> float:
        pnl = -sw if sig[0] == 1 else 0.0
        for t in range(1, len(sig)):
            if sig[t - 1] == 1:
                pnl += f[t]
            if sig[t] != sig[t - 1]:
                pnl -= sw
        return pnl

    assert dp_obj(sig_oracle) >= dp_obj(sig_always) - 1e-9


def test_schema_validation_rejects_bad_inputs():
    df = _make_rally_df(n_bars=20)
    # Duplicate timestamp
    dup = pd.concat([df.iloc[:1], df], ignore_index=True)
    with pytest.raises(ValueError):
        h.check_data_schema(dup)
    # NaN funding
    bad_nan = df.copy()
    bad_nan.loc[3, "funding_rate"] = np.nan
    with pytest.raises(ValueError):
        h.check_data_schema(bad_nan)
    # Missing column
    with pytest.raises(ValueError):
        h.check_data_schema(df.drop(columns=["perp_close"]))
