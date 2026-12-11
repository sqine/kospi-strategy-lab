"""Statistical checks for src/entities/scenario/simulate.py."""
import numpy as np
import pandas as pd
import pytest

from src.entities.scenario.simulate import (
    PRICE_LIMIT, SimulationSpec, daily_components, simulate_paths, summarize_distribution,
    unavailable_columns,
)


@pytest.fixture(scope="module")
def hist():
    """750 days with volatility clustering and fat tails (a GARCH-t process), plus OHLCV."""
    rng = np.random.default_rng(3)
    n, var, eps = 750, 4.0, 0.0
    r = np.empty(n)
    for t in range(n):
        var = 0.08 + 0.08 * eps ** 2 + 0.9 * var
        eps = np.sqrt(var) * rng.standard_t(5) * np.sqrt(3 / 5)
        r[t] = (0.05 + eps) / 100
    idx = pd.bdate_range("2023-01-02", periods=n)
    close = 60_000 * np.exp(np.cumsum(r))
    prev = np.concatenate([[60_000], close[:-1]])
    open_ = prev * np.exp(0.3 * r + rng.normal(0, 0.003, n))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.006, n)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.006, n)))
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close,
                         "Volume": rng.integers(1e6, 5e6, n)}, index=idx)


def _ret(paths):
    return np.concatenate([np.diff(np.log(p["Close"].to_numpy())) for p in paths])


def _final(paths, hist):
    return np.array([p["Close"].iloc[-1] / hist["Close"].iloc[-1] - 1 for p in paths])


@pytest.mark.parametrize("method", ["bootstrap", "garch"])
def test_paths_are_valid_ohlcv(hist, method):
    paths, _ = simulate_paths(hist, SimulationSpec(method=method, n_paths=50, n_days=120, vol_scale=3.0))
    for p in paths:
        assert p.index[0] > hist.index[-1] and len(p) == 120
        assert (p["Low"] > 0).all()
        assert (p["High"] >= p[["Open", "Close"]].max(axis=1) - 1e-6).all()
        assert (p["Low"] <= p[["Open", "Close"]].min(axis=1) + 1e-6).all()
        prev = np.concatenate([[hist["Close"].iloc[-1]], p["Close"].to_numpy()[:-1]])
        assert (np.abs(p["Close"] / prev - 1) <= PRICE_LIMIT + 1e-9).all()       # KRX ±30% limit
        assert np.isfinite(p.to_numpy()).all()


@pytest.mark.parametrize("method", ["bootstrap", "garch"])
def test_volatility_matches_history_and_scales_linearly(hist, method):
    real = daily_components(hist)["r"].std()
    v1 = _ret(simulate_paths(hist, SimulationSpec(method=method, n_paths=300, n_days=250))[0]).std()
    v2 = _ret(simulate_paths(hist, SimulationSpec(method=method, n_paths=300, n_days=250, vol_scale=2.0))[0]).std()
    assert v1 == pytest.approx(real, rel=0.15)
    assert v2 / v1 == pytest.approx(2.0, rel=0.1)       # stable multiplier, no explosion


@pytest.mark.parametrize("method", ["bootstrap", "garch"])
@pytest.mark.parametrize("drift", [0.0, -0.10, 0.15])
def test_median_annual_return_hits_target(hist, method, drift):
    paths, _ = simulate_paths(hist, SimulationSpec(method=method, n_paths=400, n_days=252, annual_drift=drift))
    assert np.median(_final(paths, hist)) == pytest.approx(drift, abs=0.01)


def test_historical_drift_option_uses_fit_window_mean(hist):
    mean_log = daily_components(hist)["r"].mean()
    paths, info = simulate_paths(hist, SimulationSpec(n_paths=300, n_days=252, annual_drift=None))
    assert info["daily_drift_applied"] == pytest.approx(mean_log)


def test_bootstrap_keeps_fat_tails(hist):
    real_k = pd.Series(daily_components(hist)["r"]).kurt()
    sim_k = pd.Series(_ret(simulate_paths(hist, SimulationSpec(n_paths=300, n_days=250))[0])).kurt()
    assert sim_k == pytest.approx(real_k, rel=0.35)
    assert sim_k > 1.0


def test_garch_persistence_is_capped_and_long_run_start(hist):
    paths, info = simulate_paths(hist, SimulationSpec(method="garch", n_paths=5, max_persistence=0.95))
    g = info["garch"]
    assert g["alpha"] + g["beta"] <= 0.95 + 1e-9
    assert g["omega"] == pytest.approx(g["sample_var"] * (1 - (g["alpha"] + g["beta"])))


def test_seed_reproducibility(hist):
    a, _ = simulate_paths(hist, SimulationSpec(n_paths=3, seed=5))
    b, _ = simulate_paths(hist, SimulationSpec(n_paths=3, seed=5))
    c, _ = simulate_paths(hist, SimulationSpec(n_paths=3, seed=6))
    assert all(x.equals(y) for x, y in zip(a, b))
    assert not a[0].equals(c[0])


def test_flow_columns_reported_unavailable():
    s = {"buy_signal": {"conditions": [{"type": "compare", "col_a": "inv_qty_외인", "op": ">", "constant_value": 0,
                                        "gate_rules": [{"type": "compare", "col_a": "rsi14", "op": "<", "col_b": "buy_qty_기관_mean"}]}]}}
    assert unavailable_columns(s) == ["buy_qty_기관_mean", "inv_qty_외인"]


def test_summarize_distribution():
    d = summarize_distribution([-10, 0, 5, 10, 20], bench=[0, 0, 10, 0, 30])
    assert d["median"] == 5 and d["p_positive"] == 0.6 and d["p_beat_bench"] == 0.2
