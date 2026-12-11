"""
Robustness report for one strategy on one stock: runs every check and writes the
findings as plain sentences and tables (no scores, no icons). `to_markdown` gives the
same report as a file.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from src.entities.strategy.describe import describe_strategy
from src.entities.strategy.engine import backtest

from .core import (
    bootstrap_ci, classify_regimes, performance_by_regime, same_exposure_benchmark,
    sensitivity, walk_forward,
)

TRADING_DAYS = 252


def _ann(eq: pd.Series) -> float:
    years = len(eq) / TRADING_DAYS
    return float((eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1) if years > 0 and eq.iloc[-1] > 0 else -1.0


def _mdd(eq: pd.Series) -> float:
    return float((eq / eq.cummax() - 1).min())


def _sharpe(eq: pd.Series) -> float:
    r = eq.pct_change().dropna()
    return float(r.mean() / r.std() * np.sqrt(TRADING_DAYS)) if r.std() > 0 else 0.0


def _pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:+.{digits}f}%"


def run_report(df: pd.DataFrame, strategy: Dict[str, Any], kwargs: Dict[str, Any], *,
               stock_label: str, index_close: Optional[pd.Series] = None,
               train_days: int = 504, test_days: int = 126, ci_level: float = 0.90,
               n_boot: int = 1000, cash_rate: float = 0.0) -> Dict[str, Any]:
    initial_cash = kwargs.get("initial_cash", 10_000_000)
    kwargs = {**kwargs, "cash_rate": cash_rate}
    res = backtest(df, strategy.get("buy_signal"), strategy.get("sell_signal"), **kwargs)
    m = res["metrics"]
    eq = res["portfolio_value"]["portfolio_value"]
    exposure = m.get("exposure_pct", 0.0) / 100
    divs = df["Dividend"] if "Dividend" in df.columns and df["Dividend"].any() else None
    bench_same = same_exposure_benchmark(df["Close"], exposure, initial_cash, cash_rate, dividends=divs)
    bench_full = same_exposure_benchmark(df["Close"], 1.0, initial_cash, dividends=divs)

    report: Dict[str, Any] = {
        "title": f"강건성 보고서: {strategy.get('name', '전략')} · {stock_label}",
        "period": (df.index[0].date(), df.index[-1].date()),
        "days": len(df),
        "rules": describe_strategy(strategy),
        "settings": {
            "초기 자금": f"{initial_cash:,.0f}원",
            "체결": "다음 날 시가" if kwargs.get("execution", "next_open") == "next_open" else "신호 당일 종가",
            "수수료": f"{kwargs.get('commission_rate', 0) * 100:.3f}%",
            "매도세": f"{kwargs.get('sell_tax_rate', 0) * 100:.2f}%",
            "현금 이자": f"연 {cash_rate * 100:.2f}%",
            "배당": "포함 (세후, 배당락일 기준)" if divs is not None else "미포함 (배당 데이터 없음)",
        },
        "sections": [],
    }

    # 1. Summary against two benchmarks
    summary = pd.DataFrame([
        {"구분": "전략", "총수익률": eq.iloc[-1] / initial_cash - 1, "연수익률": _ann(eq), "최대낙폭": _mdd(eq),
         "샤프": _sharpe(eq), "평균 투자 비중": exposure},
        {"구분": f"같은 비중 보유 ({exposure * 100:.0f}%)", "총수익률": bench_same.iloc[-1] / initial_cash - 1,
         "연수익률": _ann(bench_same), "최대낙폭": _mdd(bench_same), "샤프": _sharpe(bench_same), "평균 투자 비중": exposure},
        {"구분": "전액 보유", "총수익률": bench_full.iloc[-1] / initial_cash - 1, "연수익률": _ann(bench_full),
         "최대낙폭": _mdd(bench_full), "샤프": _sharpe(bench_full), "평균 투자 비중": 1.0},
    ])
    diff = _ann(eq) - _ann(bench_same)
    text = (f"전략의 연수익률은 {_pct(_ann(eq))}, 같은 비중을 계속 보유한 경우는 {_pct(_ann(bench_same))}로 "
            f"차이는 {_pct(diff)}p입니다. 평균 투자 비중이 {exposure * 100:.0f}%이므로, 전액 보유와의 차이 대부분은 "
            f"신호가 아니라 투자 비중에서 나옵니다. 매수·매도 판단의 가치는 같은 비중 보유와의 차이로 봐야 합니다. "
            f"청산 {m.get('n_exits', 0)}회, 거래 비용 {m.get('total_fees', 0) + m.get('total_taxes', 0):,.0f}원.")
    report["sections"].append({"key": "summary", "title": "1. 요약", "text": text, "table": summary,
                               "formats": {"총수익률": "pct", "연수익률": "pct", "최대낙폭": "pct", "샤프": "num",
                                           "평균 투자 비중": "pct0"}})
    report["equity"] = pd.DataFrame({"전략": eq, f"같은 비중 보유 ({exposure * 100:.0f}%)": bench_same,
                                     "전액 보유": bench_full})

    # 2. Confidence intervals
    try:
        ci = bootstrap_ci(eq, bench_same, n_boot=n_boot, level=ci_level)
        names = {"annual_return": "연수익률", "sharpe": "샤프", "max_drawdown": "최대낙폭",
                 "excess_annual_return": "같은 비중 대비 초과 연수익률"}
        ci_t = pd.DataFrame({"지표": ci["metric"].map(names), "추정치": ci["estimate"], "하한": ci["low"], "상한": ci["high"]})
        ex = ci.set_index("metric").loc["excess_annual_return"]
        if ex["low"] > 0:
            verdict = "구간 전체가 0보다 커서, 이 기간에는 같은 비중 보유보다 나았다고 볼 근거가 있습니다."
        elif ex["high"] < 0:
            verdict = "구간 전체가 0보다 작아서, 같은 비중 보유보다 못했다고 볼 근거가 있습니다."
        else:
            verdict = "구간이 0을 포함하므로, 같은 비중 보유와 다르다고 말할 수 없습니다."
        text = (f"일별 수익률을 20일 안팎의 블록으로 {n_boot}번 다시 뽑아 만든 {ci_level * 100:.0f}% 구간입니다. "
                f"초과 연수익률은 {_pct(ex['low'])} ~ {_pct(ex['high'])}입니다. {verdict}")
        report["sections"].append({"key": "ci", "title": "2. 신뢰구간", "text": text, "table": ci_t,
                                   "formats": {"추정치": "metric", "하한": "metric", "상한": "metric"},
                                   "data": {"samples": ci.attrs["samples"].get("excess_annual_return"),
                                            "estimate": float(ex["estimate"]), "low": float(ex["low"]),
                                            "high": float(ex["high"]), "level": ci_level}})
    except ValueError as e:
        report["sections"].append({"key": "ci", "title": "2. 신뢰구간", "text": str(e)})

    # 3. Regimes
    if index_close is not None and len(index_close) > 300:
        regimes = classify_regimes(index_close)
        reg = performance_by_regime(eq, bench_same, regimes)
        if not reg.empty:
            reg_t = pd.DataFrame({"국면": reg["regime"], "거래일": reg["days"], "비중": reg["share"],
                                  "평균 지속일": (reg["days"] / reg["episodes"]).round(1),
                                  "전략 연수익률": reg["strategy_ann_return"], "같은 비중 연수익률": reg["bench_ann_return"],
                                  "차이": reg["difference"]})
            best, worst = reg.loc[reg["difference"].idxmax()], reg.loc[reg["difference"].idxmin()]
            text = ("KOSPI 지수로 매일의 국면을 나눴습니다. 추세는 지수가 120일 이동평균 위인지, 변동성은 20일 변동성이 "
                    "그날까지의 중앙값보다 높은지로 판단하며, 그날 이후 데이터는 쓰지 않습니다. "
                    f"같은 비중 보유 대비 가장 나은 국면은 '{best['regime']}'({_pct(best['difference'])}p), "
                    f"가장 나쁜 국면은 '{worst['regime']}'({_pct(worst['difference'])}p)입니다. "
                    "한 국면에서만 성과가 나면 그 국면이 다시 올 때만 유효한 전략입니다.")
            report["sections"].append({"key": "regime", "title": "3. 시장 국면별 성과", "text": text, "table": reg_t,
                                       "formats": {"비중": "pct0", "전략 연수익률": "pct", "같은 비중 연수익률": "pct",
                                                   "차이": "pct"}, "data": reg})
    else:
        report["sections"].append({"key": "regime", "title": "3. 시장 국면별 성과",
                                   "text": "KOSPI 지수 데이터(data/macro/KOSPI.parquet)가 없어 생략했습니다."})

    # 4. Sensitivity
    sens = sensitivity(df, strategy, kwargs)
    if not sens.empty:
        rows = []
        for name, g in sens.groupby("parameter", sort=False):
            base = g[g["is_base"]].iloc[0]
            rows.append({"파라미터": name, "현재 값": base["value"],
                         "시험한 값": ", ".join(f"{v:g}" for v in g["value"]),
                         "총수익률 범위": f"{g['total_return'].min():+.1f}% ~ {g['total_return'].max():+.1f}%",
                         "현재 값 수익률": f"{base['total_return']:+.1f}%",
                         "샤프 범위": f"{g['sharpe'].min():.2f} ~ {g['sharpe'].max():.2f}"})
        spread = sens.groupby("parameter")["total_return"].agg(lambda x: x.max() - x.min())
        widest = spread.idxmax()
        text = (f"임계값을 하나씩 ±10~20%(작은 정수는 ±1~2) 바꿔 다시 돌렸습니다. 결과가 가장 크게 흔들린 것은 "
                f"'{widest}'로, 총수익률이 {spread.max():.1f}%p 범위에서 움직였습니다. 작은 변화에 결과가 크게 바뀌면 "
                "현재 값은 우연히 좋은 지점일 가능성이 큽니다.")
        report["sections"].append({"key": "sensitivity", "title": "4. 파라미터 민감도", "text": text,
                                   "table": pd.DataFrame(rows), "detail": sens})
    else:
        report["sections"].append({"key": "sensitivity", "title": "4. 파라미터 민감도",
                                   "text": "조정할 수 있는 숫자 임계값이 없는 전략입니다."})

    # 5. Walk-forward
    try:
        wf = walk_forward(df, strategy, kwargs, train_days=train_days, test_days=test_days)
        s = wf["summary"]
        f = wf["folds"]
        folds_t = pd.DataFrame({"학습 구간": f["train_start"].astype(str) + " ~ " + f["train_end"].astype(str),
                                "검증 구간": f["test_start"].astype(str) + " ~ " + f["test_end"].astype(str),
                                "선택한 값": f["chosen"], "학습 샤프": f["is_sharpe"], "검증 샤프": f["oos_sharpe"].round(2),
                                "검증 수익률": f["oos_return"].map(lambda x: f"{x:+.2f}%"),
                                "원래 값 검증 수익률": f["base_oos_return"].map(lambda x: f"{x:+.2f}%")})
        gap = s["mean_is_sharpe"] - s["mean_oos_sharpe"]
        text = (f"{train_days}거래일로 임계값 조합 {s['grid_size']}개 중 샤프가 가장 높은 것을 고르고, 이어지는 "
                f"{test_days}거래일에 적용하는 과정을 {s['n_folds']}번 반복했습니다. 학습 구간 평균 샤프 "
                f"{s['mean_is_sharpe']:.2f}가 검증 구간에서 {s['mean_oos_sharpe']:.2f}로 {gap:.2f} 낮아졌습니다"
                f"{' (과최적화 신호)' if gap > 0.3 else ''}. 검증 구간만 이어 붙인 연수익률은 {_pct(s['oos_annual_return'])}, "
                f"원래 값을 그대로 쓴 경우는 {_pct(s['base_oos_annual_return'])}입니다.")
        report["sections"].append({"key": "walk_forward", "title": "5. 워크포워드 검증", "text": text, "table": folds_t,
                                   "data": f})
    except ValueError as e:
        report["sections"].append({"key": "walk_forward", "title": "5. 워크포워드 검증", "text": str(e)})

    report["notes"] = [
        "한 종목, 한 기간의 결과입니다. 다른 종목과 가상 시나리오(전략 비교 페이지)에서도 확인하세요.",
        "같은 비중 보유는 매일 비중을 맞추는 비용 없는 기준선입니다.",
        "현재 종목 목록 기준이라 상장폐지 종목이 빠져 있습니다(생존 편향).",
    ]
    return report


def _fmt(v, kind):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    if kind == "pct":
        return f"{v * 100:+.1f}%"
    if kind == "pct0":
        return f"{v * 100:.0f}%"
    if kind == "num":
        return f"{v:.2f}"
    return v


def formatted_table(section: Dict[str, Any]) -> pd.DataFrame:
    """Table with numbers formatted for display (percentages etc.)."""
    t = section["table"].copy()
    for col, kind in (section.get("formats") or {}).items():
        if kind == "metric":    # CI table: Sharpe as number, others as percent
            t[col] = [f"{v:.2f}" if name == "샤프" else f"{v * 100:+.1f}%" for v, name in zip(t[col], t["지표"])]
        elif col in t:
            t[col] = t[col].map(lambda v: _fmt(v, kind))
    return t


def to_markdown(report: Dict[str, Any]) -> str:
    lines = [f"# {report['title']}", "",
             f"기간: {report['period'][0]} ~ {report['period'][1]} ({report['days']}거래일)", "",
             "## 전략", "", report["rules"], "", "## 설정", ""]
    lines += [f"- {k}: {v}" for k, v in report["settings"].items()]
    for s in report["sections"]:
        lines += ["", f"## {s['title']}", "", s["text"]]
        if "table" in s:
            lines += ["", formatted_table(s).to_markdown(index=False)]
    lines += ["", "## 참고", ""] + [f"- {n}" for n in report["notes"]]
    return "\n".join(lines) + "\n"
