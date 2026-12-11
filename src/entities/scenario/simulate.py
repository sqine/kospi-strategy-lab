"""
Synthetic price paths for strategy stress tests.

Two methods, both producing daily OHLCV that continues from the last real day:

bootstrap (default)
    Stationary block bootstrap of real days. Each simulated day copies a real day's
    close-to-close return, overnight gap, intraday high/low excursions and volume,
    taken in blocks (mean length `block_len`) so volatility clustering and short-range
    dependence survive. Fat tails are kept because the returns are real.

garch
    GARCH(1,1) with Student-t innovations, fitted to the history. Persistence is capped
    (default 0.99) so volatility reverts to its long-run level, and the intercept is set
    by variance targeting so the long-run level equals the sample variance. The
    intraday shape (gap, high/low excursions) and volume are drawn from real days.

Common controls
    vol_scale    multiplies every day's deviation from the mean log return (and the
                 gap/high/low excursions), i.e. a stable volatility multiplier.
    annual_drift target *median* annual return across the path set, e.g. -0.10 means the
                 median path ends 10% lower after a year (scaled to the path length).
                 None keeps the history's own mean log return, which extrapolates
                 whatever trend the fit window had.
    Daily moves are clipped to the KRX ±30% price limit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

TRADING_DAYS = 252
PRICE_LIMIT = 0.30
_LIM_UP, _LIM_DN = np.log(1 + PRICE_LIMIT), np.log(1 - PRICE_LIMIT)


@dataclass
class SimulationSpec:
    method: str = "bootstrap"            # "bootstrap" | "garch"
    n_paths: int = 200
    n_days: int = 250
    vol_scale: float = 1.0
    annual_drift: Optional[float] = 0.0  # median annual return; None = historical mean
    block_len: int = 20                  # bootstrap: mean block length (days)
    max_persistence: float = 0.99        # garch: cap on alpha + beta
    garch_start: str = "long_run"        # garch: start at "long_run" or "current" volatility
    seed: int = 42

    def label(self) -> str:
        m = "부트스트랩" if self.method == "bootstrap" else "GARCH-t"
        d = "과거 평균" if self.annual_drift is None else f"중앙값 {self.annual_drift * 100:+.0f}%/년"
        return f"[SIM] {m} · 변동성 {self.vol_scale:.1f}× · {d}"


# ─── history → daily components ─────────────────────────────────────────────

def daily_components(hist: pd.DataFrame) -> pd.DataFrame:
    """
    Per-day pieces of a real OHLCV history, all relative to the previous close:
      r   log(C_t / C_{t-1})                       close-to-close return
      g   log(O_t / C_{t-1})                       overnight gap
      hi  log(H_t / max(O_t, C_t))  ≥ 0            excursion above the body
      lo  log(min(O_t, C_t) / L_t)  ≥ 0            excursion below the body
      vol Volume_t
    Days with missing or non-positive prices are dropped.
    """
    h = hist[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    prev = h["Close"].shift(1)
    ok = (h[["Open", "High", "Low", "Close"]] > 0).all(axis=1) & (prev > 0)
    h, prev = h[ok], prev[ok]
    body_hi = np.maximum(h["Open"], h["Close"])
    body_lo = np.minimum(h["Open"], h["Close"])
    comp = pd.DataFrame({
        "r": np.log(h["Close"] / prev),
        "g": np.log(h["Open"] / prev),
        "hi": np.log(np.maximum(h["High"], body_hi) / body_hi),
        "lo": np.log(body_lo / np.minimum(h["Low"], body_lo)),
        "vol": h["Volume"],
    })
    return comp.replace([np.inf, -np.inf], np.nan).dropna()


def _stationary_bootstrap_index(n_src: int, n_days: int, block_len: int, rng: np.random.Generator) -> np.ndarray:
    """Politis–Romano stationary bootstrap: blocks with geometric lengths, circular wrap."""
    p = 1.0 / max(block_len, 1)
    idx = np.empty(n_days, dtype=int)
    idx[0] = rng.integers(n_src)
    jumps = rng.random(n_days) < p
    starts = rng.integers(n_src, size=n_days)
    for t in range(1, n_days):
        idx[t] = starts[t] if jumps[t] else (idx[t - 1] + 1) % n_src
    return idx


# ─── GARCH(1,1)-t ────────────────────────────────────────────────────────────

def fit_garch_t(r: pd.Series, max_persistence: float = 0.99) -> Dict[str, float]:
    """
    Fit GARCH(1,1) with Student-t errors to demeaned log returns (in %).
    Returns alpha, beta (persistence capped), nu, omega from variance targeting,
    the last conditional variance and the sample variance (all in %²).
    """
    from arch import arch_model

    x = (r - r.mean()) * 100
    res = arch_model(x, mean="Zero", vol="GARCH", p=1, q=1, dist="t").fit(disp="off", show_warning=False)
    alpha, beta, nu = float(res.params["alpha[1]"]), float(res.params["beta[1]"]), float(res.params["nu"])
    pers = alpha + beta
    capped = pers > max_persistence
    if capped:
        alpha, beta = alpha * max_persistence / pers, beta * max_persistence / pers
        pers = max_persistence
    sample_var = float(x.var())
    return {
        "alpha": alpha, "beta": beta, "nu": max(nu, 2.5),
        "omega": sample_var * (1 - pers),           # variance targeting: long-run var = sample var
        "last_var": float(res.conditional_volatility.iloc[-1] ** 2),
        "sample_var": sample_var, "fitted_persistence": float(res.params["alpha[1]"] + res.params["beta[1]"]),
        "persistence_capped": capped,
    }


def _garch_returns(params: Dict[str, float], n_days: int, rng: np.random.Generator,
                   start: str = "long_run") -> np.ndarray:
    """Zero-mean daily log returns (fractions) from the fitted GARCH-t."""
    nu = params["nu"]
    z = rng.standard_t(nu, size=n_days) * np.sqrt((nu - 2) / nu)   # unit-variance t
    var = params["last_var"] if start == "current" else params["sample_var"]
    eps_prev = 0.0
    out = np.empty(n_days)
    for t in range(n_days):
        var = params["omega"] + params["alpha"] * eps_prev ** 2 + params["beta"] * var if t else var
        eps_prev = np.sqrt(var) * z[t]
        out[t] = eps_prev / 100
    return out


# ─── path assembly ───────────────────────────────────────────────────────────

def _assemble(last_close: float, dates: pd.DatetimeIndex, r: np.ndarray, g: np.ndarray,
              hi: np.ndarray, lo: np.ndarray, vol: np.ndarray) -> pd.DataFrame:
    r = np.clip(r, _LIM_DN, _LIM_UP)
    close = last_close * np.exp(np.cumsum(r))
    prev = np.concatenate([[last_close], close[:-1]])
    open_ = prev * np.exp(np.clip(g, _LIM_DN, _LIM_UP))
    body_hi, body_lo = np.maximum(open_, close), np.minimum(open_, close)
    high = np.minimum(body_hi * np.exp(hi), prev * (1 + PRICE_LIMIT))
    low = np.maximum(body_lo * np.exp(-lo), prev * (1 - PRICE_LIMIT))
    high, low = np.maximum(high, body_hi), np.minimum(low, body_lo)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}, index=dates)


def simulate_paths(hist: pd.DataFrame, spec: SimulationSpec) -> tuple[List[pd.DataFrame], Dict]:
    """
    Simulate `spec.n_paths` OHLCV paths of `spec.n_days` business days after the last
    day of `hist`. Returns (paths, info) where info describes the fit.
    """
    comp = daily_components(hist)
    if len(comp) < 100:
        raise ValueError("시뮬레이션에는 최소 100거래일의 과거 데이터가 필요합니다")
    rng = np.random.default_rng(spec.seed)
    last_close = float(hist["Close"].dropna().iloc[-1])
    dates = pd.bdate_range(hist.index[-1] + pd.Timedelta(days=1), periods=spec.n_days)

    mean_r = float(comp["r"].mean())
    mean_g = float(comp["g"].mean())
    target = mean_r if spec.annual_drift is None else np.log1p(spec.annual_drift) / TRADING_DAYS
    # gap share of the daily move, for GARCH days (estimated from history by regression)
    gap_beta = float(np.polyfit(comp["r"], comp["g"], 1)[0])
    gap_resid = (comp["g"] - gap_beta * comp["r"]).to_numpy()
    info = {"method": spec.method, "hist_days": len(comp), "hist_ann_vol": float(comp["r"].std() * np.sqrt(TRADING_DAYS)),
            "hist_ann_mean_log": mean_r * TRADING_DAYS, "target_daily_log_drift": target}

    garch = fit_garch_t(comp["r"], spec.max_persistence) if spec.method == "garch" else None
    if garch:
        info["garch"] = garch

    src = comp.to_numpy()   # columns r, g, hi, lo, vol
    draws = []
    for _ in range(spec.n_paths):
        if spec.method == "bootstrap":
            rows = src[_stationary_bootstrap_index(len(src), spec.n_days, spec.block_len, rng)]
            dev = rows[:, 0] - mean_r
            g = mean_g + spec.vol_scale * (rows[:, 1] - mean_g)
        elif spec.method == "garch":
            dev = _garch_returns(garch, spec.n_days, rng, spec.garch_start)
            rows = src[rng.integers(len(src), size=spec.n_days)]   # intraday shape + volume from real days
            g = spec.vol_scale * (gap_beta * dev + gap_resid[rng.integers(len(gap_resid), size=spec.n_days)])
        else:
            raise ValueError(f"unknown method {spec.method!r}")
        draws.append((spec.vol_scale * dev, g, rows))

    # Calibrate the drift so the *median* path return hits the target exactly
    # (volatility clustering skews multi-month sums, so mean ≠ median).
    sums = np.array([d.sum() for d, _, _ in draws])
    if spec.annual_drift is not None and len(draws) > 1:
        target_total = np.log1p(spec.annual_drift) * spec.n_days / TRADING_DAYS
        shift = (target_total - np.median(sums)) / spec.n_days
    else:
        shift = target
    info["daily_drift_applied"] = float(shift)

    paths = []
    for dev, g, rows in draws:
        paths.append(_assemble(last_close, dates, shift + dev, g, rows[:, 2] * spec.vol_scale,
                               rows[:, 3] * spec.vol_scale, rows[:, 4]))
    return paths, info


# ─── backtest features for a simulated path ──────────────────────────────────

def prepare_synthetic_data(synthetic_df: pd.DataFrame, history: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """
    Add indicators and derived columns to a synthetic OHLCV path for backtesting.

    If `history` (real OHLCV up to the day before the path starts) is given, it is put
    in front of the path as warm-up so indicators are fully formed on the first
    simulated day; it is trimmed off again afterwards. Without it, long-window
    columns stay empty for the first part of the path.
    """
    from src.entities.strategy.engine import build_feature_frame

    path = synthetic_df.copy()
    if history is not None and not history.empty:
        cols = ["Open", "High", "Low", "Close", "Volume"]
        hist = history[[c for c in cols if c in history.columns]]
        hist = hist[hist.index < path.index[0]]
        frame = pd.concat([hist, path[cols]])
    else:
        frame = path
    df, _ = build_feature_frame(frame, start=path.index[0], end=path.index[-1])
    df["avg_cost_basis"] = 0.0
    return df


# ─── what a strategy can use on synthetic data ───────────────────────────────

_FLOW_PREFIXES = ("inv_", "buy_qty_", "sell_qty_")


def unavailable_columns(strategy_def: dict) -> List[str]:
    """Investor-flow columns referenced by a strategy; they do not exist on synthetic paths."""
    found = set()

    def walk(obj):
        if isinstance(obj, dict):
            for k in ("col_a", "col_b"):
                v = obj.get(k)
                if isinstance(v, str) and v.startswith(_FLOW_PREFIXES):
                    found.add(v)
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for v in obj:
                walk(v)

    walk(strategy_def.get("buy_signal"))
    walk(strategy_def.get("sell_signal"))
    return sorted(found)


def summarize_distribution(values, bench=None) -> Dict[str, float]:
    """Median and 5–95% range of per-path results, plus win probabilities."""
    v = np.asarray(values, dtype=float)
    out = {"n": int(len(v)), "median": float(np.median(v)), "p05": float(np.percentile(v, 5)),
           "p95": float(np.percentile(v, 95)), "p_positive": float((v > 0).mean())}
    if bench is not None:
        b = np.asarray(bench, dtype=float)
        out["p_beat_bench"] = float((v > b).mean())
    return out
