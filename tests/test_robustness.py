"""Robustness checks: benchmark, bootstrap intervals, sensitivity, walk-forward, regimes."""
import numpy as np
import pandas as pd
import pytest

from src.entities.robustness import (
    bootstrap_ci, classify_regimes, performance_by_regime, same_exposure_benchmark,
    sensitivity, tunable_parameters, walk_forward,
)
from src.entities.strategy.engine import backtest

IDX = pd.bdate_range("2019-01-01", periods=900)


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(1)
    close = pd.Series(50_000 * np.exp(np.cumsum(rng.normal(0.0003, 0.018, len(IDX)))), index=IDX)
    df = pd.DataFrame({"Open": close.shift(1).fillna(close.iloc[0]), "High": close * 1.01, "Low": close * 0.99,
                       "Close": close, "Volume": 1000})
    df["High"] = df[["High", "Open"]].max(axis=1)
    df["Low"] = df[["Low", "Open"]].min(axis=1)
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    df["rsi14"] = 100 - 100 / (1 + gain / loss)
    df["ma20"] = close.rolling(20).mean()
    df["avg_cost_basis"] = 0.0
    return df


STRAT = {
    "buy_signal": {"logic": "AND", "conditions": [
        {"type": "compare", "col_a": "rsi14", "op": "<=", "use_constant": True, "constant_value": 35, "min_consec": 2}]},
    "sell_signal": {"logic": "OR", "conditions": [
        {"type": "compare", "col_a": "Close", "op": ">=", "col_b": "ma20"},
        {"type": "holding_days", "threshold_days": 20}]},
}
KW = dict(initial_cash=10_000_000, signal_buy_qty=50, sell_mode="pct", sell_pct=1.0)


def test_same_exposure_benchmark():
    close = pd.Series([100.0, 110.0, 99.0], index=IDX[:3])
    eq = same_exposure_benchmark(close, 0.5, 1000)
    assert list(np.round(eq, 6)) == [1000, 1050, pytest.approx(1050 * (1 + 0.5 * (99 / 110 - 1)))]
    assert same_exposure_benchmark(close, 0.0, 1000, cash_rate=0.03).iloc[-1] > 1000


def test_bootstrap_ci_contains_estimate_and_widens_with_level(frame):
    eq = frame["Close"] / frame["Close"].iloc[0] * 1e7
    bench = same_exposure_benchmark(frame["Close"], 0.5, 1e7)
    t90 = bootstrap_ci(eq, bench, n_boot=400, level=0.90).set_index("metric")
    t50 = bootstrap_ci(eq, bench, n_boot=400, level=0.50).set_index("metric")
    for m in ["annual_return", "sharpe", "max_drawdown", "excess_annual_return"]:
        assert t90.loc[m, "low"] <= t90.loc[m, "estimate"] <= t90.loc[m, "high"]
        assert t90.loc[m, "high"] - t90.loc[m, "low"] > t50.loc[m, "high"] - t50.loc[m, "low"]
    assert t90.loc["max_drawdown", "high"] <= 0


def test_tunable_parameters_found():
    labels = [p["label"] for p in tunable_parameters(STRAT)]
    assert labels == ["매수: rsi14 <= 상수", "매수: rsi14 연속 일수", "매도: 보유 일수"]


def test_sensitivity_includes_base_and_neighbours(frame):
    t = sensitivity(frame, STRAT, KW)
    base = t[t["is_base"]]
    assert set(base["parameter"]) == {"매수: rsi14 <= 상수", "매수: rsi14 연속 일수", "매도: 보유 일수"}
    # base rows all reproduce the unmodified strategy
    m = backtest(frame, STRAT["buy_signal"], STRAT["sell_signal"], **KW)["metrics"]
    assert np.allclose(base["total_return"], m["total_return"])
    assert sorted(t[t["parameter"] == "매도: 보유 일수"]["value"]) == [16, 18, 20, 22, 24]


def test_walk_forward_folds_and_no_lookahead(frame):
    out = walk_forward(frame, STRAT, KW, train_days=300, test_days=150)
    f = out["folds"]
    assert len(f) == (len(frame) - 300) // 150
    assert all(pd.Timestamp(a) < pd.Timestamp(b) for a, b in zip(f["train_end"], f["test_start"]))
    assert out["summary"]["grid_size"] == 27
    # out-of-sample equity covers exactly the test windows
    assert len(out["oos_equity"]) == sum(150 - 1 for _ in range(len(f)))


def test_regimes_are_causal():
    rng = np.random.default_rng(2)
    c = pd.Series(1000 * np.exp(np.cumsum(rng.normal(0, 0.01, 1200))), index=pd.bdate_range("2015-01-01", periods=1200))
    a = classify_regimes(c)
    shocked = c.copy()
    shocked.iloc[800:] *= np.exp(np.cumsum(rng.normal(0, 0.05, 400)))
    b = classify_regimes(shocked)
    pd.testing.assert_series_equal(a.iloc[:800], b.iloc[:800])
    assert a.iloc[:249].isna().all() and a.iloc[300:].notna().all()
    assert set(a.dropna()) <= {"상승·저변동", "상승·고변동", "하락·저변동", "하락·고변동"}


def test_performance_by_regime_partitions_days(frame):
    eq = frame["Close"] / frame["Close"].iloc[0] * 1e7
    reg = pd.Series(np.where(np.arange(len(IDX)) % 2, "상승·저변동", "하락·고변동"), index=IDX)
    t = performance_by_regime(eq, eq, reg)
    assert t["days"].sum() == len(IDX) - 1
    assert np.allclose(t["difference"], 0)


def test_full_report_and_markdown(frame):
    from src.entities.robustness.report import run_report, to_markdown
    idx_close = pd.Series(1000 * np.exp(np.cumsum(np.random.default_rng(5).normal(0, 0.01, len(IDX)))), index=IDX)
    rep = run_report(frame, {**STRAT, "name": "테스트"}, KW, stock_label="TEST", index_close=idx_close,
                     train_days=300, test_days=150, n_boot=200)
    keys = [s["key"] for s in rep["sections"]]
    assert keys == ["summary", "ci", "regime", "sensitivity", "walk_forward"]
    assert all("table" in s for s in rep["sections"])
    md = to_markdown(rep)
    assert md.startswith("# 강건성 보고서: 테스트 · TEST") and "## 5. 워크포워드 검증" in md
    assert not any(ch in md for ch in "📊🏆⚠️✅🟢🔴")          # report style: no icons

    from src.entities.robustness.charts import equity_chart, report_html, section_chart
    assert len(equity_chart(rep["equity"]).data) == 5          # 3 growth lines + 2 drawdowns
    figs = {s["key"]: section_chart(s) for s in rep["sections"][1:]}
    assert all(f is not None for f in figs.values())
    assert len(figs["ci"].data[0].x) == 200                     # one value per resample
    assert [t.name for t in figs["regime"].data] == ["전략", "같은 비중 보유"]
    html = report_html(rep)
    assert html.count("plotly-") >= 5 and html.count("cdn.jsdelivr.net/npm/plotly.js-dist-min@") == 1 and "cdn.plot.ly" not in html
    assert not any(ch in html for ch in "📊🏆⚠️✅🟢🔴")


def test_benchmark_includes_dividends():
    close = pd.Series([100.0, 100.0, 100.0], index=IDX[:3])
    divs = pd.Series([0.0, 0.0, 10.0], index=IDX[:3])
    eq = same_exposure_benchmark(close, 1.0, 1000, dividends=divs, dividend_tax_rate=0.0)
    assert eq.iloc[-1] == pytest.approx(1100)
