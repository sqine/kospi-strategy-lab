from __future__ import annotations

import copy
import itertools
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.entities.strategy.engine import backtest

TRADING_DAYS = 252


# ─── helpers ─────────────────────────────────────────────────────────────────

def _daily_returns(equity: pd.Series) -> pd.Series:
    return equity.pct_change().dropna()


def _ann_return(r: np.ndarray) -> float:
    """Geometric annualised return of daily simple returns."""
    if len(r) == 0:
        return 0.0
    growth = np.prod(1 + r)
    return float(growth ** (TRADING_DAYS / len(r)) - 1) if growth > 0 else -1.0


def _sharpe(r: np.ndarray) -> float:
    sd = r.std()
    return float(r.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else 0.0


def _mdd(r: np.ndarray) -> float:
    eq = np.cumprod(1 + r)
    return float((eq / np.maximum.accumulate(eq) - 1).min()) if len(eq) else 0.0


# ─── benchmark ───────────────────────────────────────────────────────────────

def same_exposure_benchmark(close: pd.Series, exposure: float, initial_cash: float,
                            cash_rate: float = 0.0, dividends: Optional[pd.Series] = None,
                            dividend_tax_rate: float = 0.154) -> pd.Series:
    """
    Equity of a portfolio that always holds `exposure` (0–1) of its value in the stock
    and the rest in cash, rebalanced daily, with no trading costs; dividends (after tax)
    are reinvested when given. Comparing a strategy
    with this separates timing skill from simply being more or less invested.
    """
    r_stock = close.pct_change().fillna(0.0)
    if dividends is not None:
        d = dividends.reindex(close.index).fillna(0.0) * (1 - dividend_tax_rate)
        r_stock = r_stock + (d / close.shift(1)).fillna(0.0)
    r_cash = (1 + cash_rate) ** (1 / TRADING_DAYS) - 1
    r = exposure * r_stock + (1 - exposure) * r_cash
    r.iloc[0] = 0.0
    return initial_cash * (1 + r).cumprod()


# ─── bootstrap intervals ─────────────────────────────────────────────────────

def _stationary_indices(n: int, n_boot: int, block: int, rng: np.random.Generator) -> np.ndarray:
    p = 1.0 / block
    idx = np.empty((n_boot, n), dtype=np.int64)
    idx[:, 0] = rng.integers(n, size=n_boot)
    jumps = rng.random((n_boot, n)) < p
    starts = rng.integers(n, size=(n_boot, n))
    for t in range(1, n):
        idx[:, t] = np.where(jumps[:, t], starts[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def bootstrap_ci(strategy_equity: pd.Series, bench_equity: Optional[pd.Series] = None,
                 n_boot: int = 1000, block: int = 20, level: float = 0.90, seed: int = 0) -> pd.DataFrame:
    """
    Stationary block bootstrap of daily returns (blocks keep volatility clustering).
    Returns a table with the point estimate and the `level` interval for annualised
    return, Sharpe, max drawdown and, if a benchmark is given, annualised excess return
    (strategy and benchmark resampled on the same days).
    """
    rs = _daily_returns(strategy_equity)
    data = {"strategy": rs.to_numpy()}
    if bench_equity is not None:
        rb = _daily_returns(bench_equity).reindex(rs.index).fillna(0.0)
        data["bench"] = rb.to_numpy()
    n = len(rs)
    if n < 2 * block:
        raise ValueError("구간이 너무 짧아 신뢰구간을 계산할 수 없습니다")
    rng = np.random.default_rng(seed)
    idx = _stationary_indices(n, n_boot, block, rng)
    lo_q, hi_q = (1 - level) / 2 * 100, (1 + level) / 2 * 100

    rows, kept = [], {}

    def add(name, point, samples):
        lo, hi = np.percentile(samples, [lo_q, hi_q])
        rows.append({"metric": name, "estimate": point, "low": float(lo), "high": float(hi)})
        kept[name] = np.asarray(samples, dtype=float)

    def ann(m):    # rows = resamples
        growth = np.prod(1 + m, axis=1)
        return np.where(growth > 0, np.abs(growth) ** (TRADING_DAYS / m.shape[1]) - 1, -1.0)

    def sharpe(m):
        sd = m.std(axis=1)
        return np.where(sd > 0, m.mean(axis=1) / np.where(sd > 0, sd, 1) * np.sqrt(TRADING_DAYS), 0.0)

    def mdd(m):
        eq = np.cumprod(1 + m, axis=1)
        return (eq / np.maximum.accumulate(eq, axis=1) - 1).min(axis=1)

    s = data["strategy"]
    sb = s[idx]
    add("annual_return", _ann_return(s), ann(sb))
    add("sharpe", _sharpe(s), sharpe(sb))
    add("max_drawdown", _mdd(s), mdd(sb))
    if "bench" in data:
        b = data["bench"]
        add("excess_annual_return", _ann_return(s) - _ann_return(b), ann(sb) - ann(b[idx]))
    out = pd.DataFrame(rows)
    out.attrs.update({"level": level, "n_boot": n_boot, "block": block, "days": n, "samples": kept})
    return out


# ─── parameters ──────────────────────────────────────────────────────────────

def tunable_parameters(strategy: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Numeric thresholds inside a strategy definition, with a JSON-like path to each:
    compare constants, holding_days thresholds, min_consec / consecutive counts.
    """
    found: List[Dict[str, Any]] = []

    def walk(node, path, scope):
        if isinstance(node, dict):
            if node.get("type") == "compare" and node.get("use_constant"):
                found.append({"path": path + ["constant_value"], "value": float(node["constant_value"]),
                              "integer": False, "label": f"{scope}: {node.get('col_a')} {node.get('op')} 상수"})
            if node.get("type") == "holding_days":
                found.append({"path": path + ["threshold_days"], "value": int(node["threshold_days"]),
                              "integer": True, "label": f"{scope}: 보유 일수"})
            if int(node.get("min_consec", 1) or 1) > 1:
                found.append({"path": path + ["min_consec"], "value": int(node["min_consec"]),
                              "integer": True, "label": f"{scope}: {node.get('col_a', '조건')} 연속 일수"})
            for k, v in node.items():
                if isinstance(v, (dict, list)):
                    walk(v, path + [k], scope)
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, path + [i], scope)

    for key, scope in (("buy_signal", "매수"), ("sell_signal", "매도")):
        if strategy.get(key):
            walk(strategy[key], [key], scope)
    return found


def _set_path(obj, path, value):
    for p in path[:-1]:
        obj = obj[p]
    obj[path[-1]] = value


def _variant(strategy: Dict[str, Any], changes: Dict[tuple, Any]) -> Dict[str, Any]:
    s = copy.deepcopy(strategy)
    for path, value in changes.items():
        _set_path(s, list(path), value)
    return s


def _scaled(param: Dict[str, Any], factor: float):
    v = param["value"] * factor
    if param["integer"]:
        return max(1, int(round(v)))
    return round(v, 4)


def _candidates(param: Dict[str, Any], factors: Sequence[float]) -> List[Any]:
    """Values to try for a parameter: scaled by `factors`; small integers step by ±1, ±2 instead."""
    v = param["value"]
    if param["integer"] and v <= 5:
        k = len(factors) // 2
        return sorted({max(1, int(v) + d) for d in range(-k, k + 1)})
    return sorted({_scaled(param, f) for f in factors})


def _run(df, strategy, kwargs) -> Dict[str, Any]:
    return backtest(df, strategy.get("buy_signal"), strategy.get("sell_signal"), **kwargs)


def sensitivity(df: pd.DataFrame, strategy: Dict[str, Any], kwargs: Dict[str, Any],
                factors: Sequence[float] = (0.8, 0.9, 1.0, 1.1, 1.2)) -> pd.DataFrame:
    """Change one threshold at a time by the given factors and record the main metrics."""
    rows = []
    for p in tunable_parameters(strategy):
        for v in _candidates(p, factors):
            m = _run(df, _variant(strategy, {tuple(p["path"]): v}), kwargs)["metrics"]
            rows.append({"parameter": p["label"], "value": v, "base_value": p["value"], "is_base": v == p["value"],
                         "total_return": m.get("total_return", 0.0), "sharpe": m.get("sharpe", 0.0),
                         "max_drawdown": m.get("max_drawdown", 0.0), "n_exits": m.get("n_exits", 0),
                         "exposure_pct": m.get("exposure_pct", 0.0)})
    return pd.DataFrame(rows)


# ─── walk-forward ────────────────────────────────────────────────────────────

def walk_forward(df: pd.DataFrame, strategy: Dict[str, Any], kwargs: Dict[str, Any],
                 train_days: int = 504, test_days: int = 126,
                 factors: Sequence[float] = (0.8, 1.0, 1.2), objective: str = "sharpe",
                 max_params: int = 4) -> Dict[str, Any]:
    """
    Rolling walk-forward. For each fold, every combination of the strategy's thresholds
    (each scaled by `factors`) is backtested on the training window; the best by
    `objective` is then run on the following test window. Positions are closed at the
    end of every window, so folds are independent.

    Returns {"folds": DataFrame, "oos_equity": Series, "summary": dict}.
    The summary compares the chosen parameters' in-sample score with their
    out-of-sample score (the gap measures overfitting) and the out-of-sample result
    with the strategy as originally defined.
    """
    params = tunable_parameters(strategy)[:max_params]
    grid = [dict(zip([tuple(p["path"]) for p in params], combo))
            for combo in itertools.product(*[_candidates(p, factors) for p in params])] or [{}]
    initial_cash = kwargs.get("initial_cash", 10_000_000)

    n = len(df)
    if n < train_days + test_days:
        raise ValueError(f"walk-forward에는 최소 {train_days + test_days}거래일이 필요합니다 (현재 {n})")

    folds, oos_returns, base_returns = [], [], []
    start = 0
    while start + train_days + test_days <= n:
        train = df.iloc[start:start + train_days]
        test = df.iloc[start + train_days:start + train_days + test_days]
        scored = []
        for changes in grid:
            m = _run(train, _variant(strategy, changes), kwargs)["metrics"]
            scored.append((m.get(objective, 0.0), m, changes))
        best_score, best_is, best_changes = max(scored, key=lambda x: x[0])
        chosen = _variant(strategy, best_changes)
        res = _run(test, chosen, kwargs)
        base_res = _run(test, strategy, kwargs)
        folds.append({
            "train_start": train.index[0].date(), "train_end": train.index[-1].date(),
            "test_start": test.index[0].date(), "test_end": test.index[-1].date(),
            "chosen": ", ".join(f"{p['label']}={best_changes.get(tuple(p['path']), p['value']):g}" for p in params) or "-",
            "is_" + objective: round(best_score, 3),
            "oos_" + objective: res["metrics"].get(objective, 0.0),
            "oos_return": res["metrics"].get("total_return", 0.0),
            "base_oos_return": base_res["metrics"].get("total_return", 0.0),
        })
        oos_returns.append(_daily_returns(res["portfolio_value"]["portfolio_value"]))
        base_returns.append(_daily_returns(base_res["portfolio_value"]["portfolio_value"]))
        start += test_days

    folds_df = pd.DataFrame(folds)
    r_oos = pd.concat(oos_returns)
    r_base = pd.concat(base_returns)
    eq = initial_cash * (1 + r_oos).cumprod()
    summary = {
        "n_folds": len(folds_df), "grid_size": len(grid), "parameters": [p["label"] for p in params],
        "mean_is_" + objective: float(folds_df["is_" + objective].mean()),
        "mean_oos_" + objective: float(folds_df["oos_" + objective].mean()),
        "oos_annual_return": _ann_return(r_oos.to_numpy()),
        "oos_sharpe": _sharpe(r_oos.to_numpy()),
        "base_oos_annual_return": _ann_return(r_base.to_numpy()),
        "base_oos_sharpe": _sharpe(r_base.to_numpy()),
    }
    return {"folds": folds_df, "oos_equity": eq, "summary": summary}


# ─── regimes ─────────────────────────────────────────────────────────────────

def classify_regimes(index_close: pd.Series, trend_window: int = 120, vol_window: int = 20,
                     min_history: int = 250) -> pd.Series:
    """
    Label each day using only data up to that day:
      trend       up if the index is above its `trend_window`-day moving average, else down
      volatility  high if `vol_window`-day realised volatility is above the median of all
                  earlier realised volatility (expanding, so no future data), else low
    Labels: "상승·저변동", "상승·고변동", "하락·저변동", "하락·고변동". Days without enough
    history are NaN.
    """
    c = index_close.astype(float).sort_index()
    ma = c.rolling(trend_window, min_periods=trend_window).mean()
    vol = np.log(c).diff().rolling(vol_window, min_periods=vol_window).std()
    vol_median = vol.expanding(min_periods=min_history).median().shift(1)
    trend = np.where(c > ma, "상승", "하락")
    level = np.where(vol > vol_median, "고변동", "저변동")
    labels = pd.Series([f"{t}·{v}" for t, v in zip(trend, level)], index=c.index)
    labels[ma.isna() | vol_median.isna() | vol.isna()] = np.nan
    return labels


def performance_by_regime(strategy_equity: pd.Series, bench_equity: pd.Series,
                          regimes: pd.Series) -> pd.DataFrame:
    """
    Annualised return of the strategy and the benchmark on the days of each regime.
    A day's return is attributed to the regime known at the previous close (the
    information the strategy had when it held the position).
    """
    rs = _daily_returns(strategy_equity)
    rb = _daily_returns(bench_equity).reindex(rs.index)
    reg = regimes.reindex(strategy_equity.index, method="ffill").shift(1).reindex(rs.index)
    rows = []
    for name in ["상승·저변동", "상승·고변동", "하락·저변동", "하락·고변동"]:
        mask = reg == name
        if mask.sum() == 0:
            continue
        s, b = rs[mask].to_numpy(), rb[mask].fillna(0).to_numpy()
        episodes = int((mask & ~mask.shift(1, fill_value=False)).sum())
        rows.append({"regime": name, "days": int(mask.sum()), "share": float(mask.mean()), "episodes": episodes,
                     "strategy_ann_return": _ann_return(s), "bench_ann_return": _ann_return(b),
                     "difference": _ann_return(s) - _ann_return(b), "strategy_vol": float(s.std() * np.sqrt(TRADING_DAYS))})
    return pd.DataFrame(rows)
