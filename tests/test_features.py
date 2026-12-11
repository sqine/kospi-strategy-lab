"""Feature preparation: indicator warm-up and no look-ahead."""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A temporary project dir with one random-walk ticker and the real indicator config."""
    (tmp_path / "data/ohlcv").mkdir(parents=True)
    (tmp_path / "data/config").mkdir(parents=True)
    shutil.copy(ROOT / "data/config/indicators.json", tmp_path / "data/config/indicators.json")
    idx = pd.bdate_range("2018-01-01", "2024-12-31")
    rng = np.random.default_rng(0)
    close = 50_000 * np.exp(np.cumsum(rng.normal(0, 0.02, len(idx))))
    df = pd.DataFrame({"Open": close * (1 + rng.normal(0, 0.005, len(idx))), "Close": close,
                       "Volume": rng.integers(1e5, 1e6, len(idx))}, index=idx)
    df["High"] = df[["Open", "Close"]].max(axis=1) * 1.01
    df["Low"] = df[["Open", "Close"]].min(axis=1) * 0.99
    df.to_parquet(tmp_path / "data/ohlcv/TEST.parquet")
    monkeypatch.chdir(tmp_path)
    return df


def test_first_day_values_match_full_history(project):
    from src.analysis.indicators import calculate_indicators
    from src.entities.strategy.engine import add_derived_columns, prepare_strategy_data

    df, _ = prepare_strategy_data("TEST", "2022-01-03", "2022-06-30")
    cfg = json.load(open("data/config/indicators.json"))
    full = add_derived_columns(calculate_indicators(project, cfg)).loc["2022-01-03":"2022-06-30"]
    assert df.index[0] == pd.Timestamp("2022-01-03")
    for col in ["ma120", "ma20", "bollinger20_lower", "atr14", "rsi14", "macd_20_macd_macd",
                "ema26", "Close_q3", "ma120_mean"]:
        assert df[col].notna().all(), col
        np.testing.assert_allclose(df[col], full[col], rtol=1e-4, atol=1e-2, err_msg=col)  # EWM keeps a tiny residual


def test_no_values_without_enough_history(project):
    from src.entities.strategy.engine import prepare_strategy_data

    df, _ = prepare_strategy_data("TEST", "2018-01-01", "2018-12-31")   # data starts on day one
    assert df["ma120"].iloc[:119].isna().all() and df["ma120"].iloc[119:].notna().all()
    assert df["Close_q3"].iloc[:99].isna().all()


def test_features_do_not_use_future_rows(project):
    """Changing prices after a date must not change any feature on or before it."""
    from src.entities.strategy.engine import build_feature_frame

    cut = pd.Timestamp("2022-03-15")
    a, _ = build_feature_frame(project, "2022-01-03", "2022-06-30")
    shocked = project.copy()
    shocked.loc[shocked.index > cut, ["Open", "High", "Low", "Close"]] *= 3
    b, _ = build_feature_frame(shocked, "2022-01-03", "2022-06-30")
    cols = [c for c in a.columns if c not in ("Volume",)]
    pd.testing.assert_frame_equal(a.loc[:cut, cols], b.loc[:cut, cols])


def test_synthetic_path_gets_real_history_as_warmup(project):
    from src.entities.scenario.garch_generator import prepare_synthetic_data

    path_idx = pd.bdate_range("2025-01-01", periods=60)
    path = pd.DataFrame({c: 60_000.0 for c in ("Open", "High", "Low", "Close")}, index=path_idx)
    path["Volume"] = 0
    with_hist = prepare_synthetic_data(path, history=project)
    without = prepare_synthetic_data(path)
    assert with_hist.index[0] == path_idx[0] and len(with_hist) == 60
    assert with_hist["ma120"].notna().all()
    assert without["ma120"].isna().all()
