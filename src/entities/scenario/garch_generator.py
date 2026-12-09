"""
GARCH(1,1) 기반 가상 시나리오 생성기.
과거 Close 수익률로 GARCH를 피팅하고, 변동성 배수·추세를 조절한 합성 가격 경로를 생성한다.
"""

import numpy as np
import pandas as pd
from typing import List, Optional, Tuple
from arch import arch_model


# ── 전략 조건에서 Close 외 변수 참조 여부 스캔 ──────────────────────

_NON_CLOSE_PREFIXES = ("Open", "High", "Low", "Volume", "inv_", "buy_qty_", "sell_qty_")


def _is_non_close_col(col_name: str) -> bool:
    """Close 기반이 아닌 컬럼인지 판별."""
    if col_name in ("Open", "High", "Low", "Volume"):
        return True
    for prefix in ("inv_", "buy_qty_", "sell_qty_", "inv_vol_", "inv_amt_", "inv_qty_"):
        if col_name.startswith(prefix):
            return True
    return False


def _scan_conditions(conditions: list, found: set):
    """조건 리스트에서 col_a/col_b를 재귀적으로 스캔."""
    for cond in conditions:
        for key in ("col_a", "col_b"):
            val = cond.get(key)
            if val and isinstance(val, str) and _is_non_close_col(val):
                found.add(val)
        # gate_rules 재귀
        gate_rules = cond.get("gate_rules")
        if gate_rules and isinstance(gate_rules, list):
            _scan_conditions(gate_rules, found)


def _scan_rule_group(rule_group: Optional[dict], found: set):
    """rule_group (buy_signal/sell_signal) 내부를 재귀 스캔."""
    if not rule_group or not isinstance(rule_group, dict):
        return
    conditions = rule_group.get("conditions", [])
    _scan_conditions(conditions, found)
    # nested gate
    gate = rule_group.get("gate")
    if gate and isinstance(gate, dict):
        _scan_rule_group(gate, found)


def scan_strategy_non_close_refs(strategy_def: dict) -> List[str]:
    """전략 정의에서 Close 외 변수(Open/High/Low/Volume/투자자) 참조를 찾아 반환."""
    found = set()
    _scan_rule_group(strategy_def.get("buy_signal"), found)
    _scan_rule_group(strategy_def.get("sell_signal"), found)
    return sorted(found)


# ── GARCH 피팅 & 경로 생성 ──────────────────────────────────────────

def fit_garch(close_series: pd.Series) -> dict:
    """
    Close 시계열에 GARCH(1,1)을 피팅하고 파라미터를 반환한다.

    Returns:
        dict with keys: mu, omega, alpha, beta, last_close, last_resid, last_var
    """
    returns = np.log(close_series / close_series.shift(1)).dropna() * 100  # % 단위

    model = arch_model(returns, vol="Garch", p=1, q=1, mean="Constant", dist="normal")
    result = model.fit(disp="off", show_warning=False)

    params = result.params
    cond_var = result.conditional_volatility ** 2
    resid = result.resid

    return {
        "mu": params.get("mu", 0.0),
        "omega": params.get("omega", 0.0),
        "alpha[1]": params.get("alpha[1]", 0.0),
        "beta[1]": params.get("beta[1]", 0.0),
        "last_close": float(close_series.iloc[-1]),
        "last_resid": float(resid.iloc[-1]),
        "last_var": float(cond_var.iloc[-1]),
        "last_date": close_series.index[-1],
    }


def generate_paths(
    garch_params: dict,
    n_paths: int = 3,
    n_days: int = 250,
    vol_multiplier: float = 1.0,
    annual_drift_pct: Optional[float] = None,
    seed: Optional[int] = None,
) -> List[pd.DataFrame]:
    """
    GARCH 파라미터로 합성 가격 경로를 생성한다.

    Args:
        garch_params: fit_garch() 결과
        n_paths: 생성할 경로 수
        n_days: 시뮬레이션 거래일 수
        vol_multiplier: 변동성 배수 (1.0=보통, 1.5=스트레스, 2.0=고스트레스)
        annual_drift_pct: 연간 수익률(%). None이면 피팅된 μ 사용
        seed: 난수 시드 (재현성)

    Returns:
        DataFrames 리스트. 각 DF는 Open/High/Low/Close/Volume 컬럼.
    """
    omega = garch_params["omega"]
    alpha = garch_params["alpha[1]"]
    beta = garch_params["beta[1]"]
    last_close = garch_params["last_close"]
    last_resid = garch_params["last_resid"]
    last_var = garch_params["last_var"]
    last_date = garch_params["last_date"]

    # 일일 드리프트 결정 (% 단위 → 일일 log return)
    if annual_drift_pct is not None:
        daily_drift = np.log(1 + annual_drift_pct / 100) / 252 * 100  # % 단위
    else:
        daily_drift = garch_params["mu"]  # 피팅된 μ (이미 % 단위)

    rng = np.random.default_rng(seed)

    # 날짜 인덱스 (영업일 기준)
    dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=n_days)

    paths = []
    for _ in range(n_paths):
        z = rng.standard_normal(n_days)

        sigma2 = np.empty(n_days)
        eps = np.empty(n_days)
        returns = np.empty(n_days)

        # 초기 조건
        prev_var = last_var
        prev_resid = last_resid

        for t in range(n_days):
            # GARCH(1,1) 변동성 업데이트
            sigma2[t] = omega + alpha * prev_resid ** 2 + beta * prev_var
            # 변동성 배수 적용
            scaled_sigma = np.sqrt(sigma2[t] * vol_multiplier ** 2)

            eps[t] = scaled_sigma * z[t]
            returns[t] = daily_drift + eps[t]

            prev_var = sigma2[t] * vol_multiplier ** 2
            prev_resid = eps[t]

        # % → 실수 log return 변환 → 가격 복원
        log_returns = returns / 100
        close_prices = last_close * np.exp(np.cumsum(log_returns))

        df = pd.DataFrame({
            "Open": close_prices,
            "High": close_prices,
            "Low": close_prices,
            "Close": close_prices,
            "Volume": 0,
        }, index=dates)

        paths.append(df)

    return paths


def fit_and_generate_paths(
    close_series: pd.Series,
    n_paths: int = 3,
    n_days: int = 250,
    vol_multiplier: float = 1.0,
    annual_drift_pct: Optional[float] = None,
    seed: Optional[int] = None,
) -> Tuple[List[pd.DataFrame], dict]:
    """
    편의 함수: 피팅 + 생성을 한 번에 수행.

    Returns:
        (paths, garch_params) 튜플
    """
    garch_params = fit_garch(close_series)
    paths = generate_paths(
        garch_params,
        n_paths=n_paths,
        n_days=n_days,
        vol_multiplier=vol_multiplier,
        annual_drift_pct=annual_drift_pct,
        seed=seed,
    )
    return paths, garch_params


# ── 합성 데이터 → 백테스트용 데이터 준비 ──────────────────────────────

def prepare_synthetic_data(synthetic_df: pd.DataFrame) -> pd.DataFrame:
    """
    합성 OHLCV DataFrame에 지표·파생 컬럼을 추가하여 백테스트 가능한 형태로 변환.
    engine.py의 prepare_strategy_data() 로직을 복제하되 투자자 데이터 없이 동작.
    """
    from src.data_pipeline.loader import load_indicator_config
    from src.analysis.indicators import calculate_indicators

    df = synthetic_df.copy()
    config = load_indicator_config()
    df = calculate_indicators(df, config)

    # 파생 컬럼 추가 (engine.py:490-509 동일 로직)
    base_cols = [c for c in df.columns if c not in ("Open", "High", "Low", "Volume")]
    base_cols = [c for c in base_cols if pd.api.types.is_numeric_dtype(df[c])]

    for col in base_cols:
        df[f"{col}_pct_chg"] = df[col].pct_change() * 100
        df[f"{col}_log_chg"] = np.log(df[col] / df[col].shift(1).replace(0, np.nan))

        rolling = df[col].rolling(100, min_periods=1)
        df[f"{col}_max"] = rolling.max()
        df[f"{col}_min"] = rolling.min()
        df[f"{col}_q1"] = rolling.quantile(0.25)
        df[f"{col}_median"] = rolling.quantile(0.50)
        df[f"{col}_q3"] = rolling.quantile(0.75)
        df[f"{col}_mean"] = rolling.mean()

    if "Close" in df.columns:
        for alias, src in [("max_20w", "Close_max"), ("q1_20w", "Close_q1"),
                           ("q2_20w", "Close_median"), ("q3_20w", "Close_q3")]:
            if src in df.columns:
                df[alias] = df[src]

    if "avg_cost_basis" not in df.columns:
        df["avg_cost_basis"] = 0.0

    return df
