"""
Strategy Comparison UI Page.
Migrated from src/ui/strategy_comparison.py with updated imports to FSD structure.
"""

import streamlit as st

from src.shared.palette import CATEGORICAL, DASHES, GRID, INK, REFERENCE, rgba
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta, date
from typing import List, Dict, Any, Optional

from src.entities.strategy.engine import (
    DEFAULT_COMMISSION_RATE,
    DEFAULT_SELL_TAX_RATE,
    backtest,
    backtest_kwargs_from_strategy,
    prepare_strategy_data,
)
from src.entities.strategy.viz import (
    build_strategy_chart,
    build_pnl_chart,
    build_trade_step_chart,
    build_return_dist_chart
)
from src.entities.strategy.repository import list_strategies_with_defs
from src.entities.scenario.simulate import (
    SimulationSpec,
    prepare_synthetic_data,
    simulate_paths,
    summarize_distribution,
    unavailable_columns,
)

from src.shared.constants.stocks import MAJOR_KOSPI_STOCKS
from src.shared.utils.formatting import format_number
from src.data_pipeline.loader import load_ohlcv
from src.widgets.ai_chat.content_blocks import ContentBlock, ContentPage
from src.widgets.ai_chat.section import render_chat_page
from src.widgets.ai_chat.data_interpreter import interpret_strategy_comparison


# "최근 N년"은 오늘이 아니라 데이터의 마지막 날 기준
PREDEFINED_SCENARIOS = {
    "최근 1년": lambda end: (end - timedelta(days=365), end),
    "최근 2년": lambda end: (end - timedelta(days=365*2), end),
    "최근 3년": lambda end: (end - timedelta(days=365*3), end),
    "2020 코로나 급락": lambda end: (date(2020, 1, 1), date(2020, 6, 30)),
    "2020 V자 반등": lambda end: (date(2020, 4, 1), date(2021, 1, 31)),
    "2021 상승장": lambda end: (date(2021, 1, 1), date(2021, 12, 31)),
    "2022 하락장": lambda end: (date(2022, 1, 1), date(2022, 12, 31)),
    "2023 반등장": lambda end: (date(2023, 1, 1), date(2023, 12, 31)),
    "커스텀": lambda end: (end - timedelta(days=365), end),
}


def _data_end(stocks: List[Dict]) -> date:
    """Last date with price data among the selected stocks (falls back to today)."""
    ends = []
    for s in stocks:
        df = load_ohlcv(s["Code"])
        if df is not None and not df.empty:
            ends.append(df.index.max().date())
    return min(ends) if ends else date.today()


def _count_total_runs(
    selected_strategies: List[Dict],
    selected_stocks: List[Dict],
    scenarios: List[Dict],
) -> int:
    """실제 실행할 조합 수 계산 (가상 시나리오는 기준 종목만)."""
    n_strats = len(selected_strategies)
    total = 0
    for scenario in scenarios:
        if scenario.get("synthetic"):
            total += n_strats * len(selected_stocks) * scenario["spec"].n_paths
        else:
            total += n_strats * len(selected_stocks)
    return total


def _simulated_features(stock: Dict, scenario: Dict) -> tuple:
    """Simulate paths for one stock and prepare backtest features (cached per settings)."""
    spec: SimulationSpec = scenario["spec"]
    key = (stock["Code"], str(scenario["fit_start"]), str(scenario["fit_end"]), repr(spec))
    cache = st.session_state.setdefault("_sim_cache", {})
    if key not in cache:
        full = load_ohlcv(stock["Code"])
        if full is None or full.empty:
            raise ValueError("가격 데이터가 없습니다")
        history = full.loc[:pd.Timestamp(scenario["fit_end"])]
        fit = history.loc[pd.Timestamp(scenario["fit_start"]):]
        paths, info = simulate_paths(fit, spec)
        prepared = [prepare_synthetic_data(p, history=history) for p in paths]
        cache.clear()                 # keep only the latest set (paths are large)
        cache[key] = (prepared, info)
    return cache[key]


def _run_synthetic(stock, scenario, strategies, kw_by_strat, bench_kw, progress) -> List[Dict]:
    """Backtest every strategy on every simulated path and summarise the distribution."""
    base = {"stock_name": stock["Name"], "stock_code": stock["Code"], "scenario_name": scenario["name"],
            "synthetic": True}
    try:
        prepared, info = _simulated_features(stock, scenario)
    except Exception as e:
        return [{**base, "id": f"{s['name']}_{stock['Code']}_{scenario['name']}", "strategy_name": s["name"],
                 "scenario_start": "-", "scenario_end": "-", "status": f"Error: {e}", "metrics": {}}
                for s in strategies]

    bench = [backtest(df, None, None, **bench_kw)["metrics"].get("total_return", 0.0) for df in prepared]
    out, done = [], 0
    for strat in strategies:
        s_def = strat["def"]
        per_path, curves = [], []
        for df in prepared:
            res = backtest(df, s_def.get("buy_signal"), s_def.get("sell_signal"), **kw_by_strat[strat["name"]])
            per_path.append(res["metrics"])
            curves.append(res["portfolio_value"]["portfolio_value"].to_numpy())
            done += 1
            if done % 20 == 0:
                progress(done, f"{strat['name']} | {stock['Name']} | {scenario['name']}")
        metric_names = ("total_return", "cagr", "max_drawdown", "sharpe", "win_rate", "exposure_pct",
                        "buy_count", "final_value", "n_exits")
        med = {k: float(np.median([m.get(k, 0) for m in per_path])) for k in metric_names}
        curves = np.vstack(curves)
        band = pd.DataFrame({"portfolio_value": np.median(curves, axis=0),
                             "p05": np.percentile(curves, 5, axis=0),
                             "p95": np.percentile(curves, 95, axis=0)}, index=prepared[0].index)
        out.append({**base,
                    "id": f"{strat['name']}_{stock['Code']}_{scenario['name']}",
                    "strategy_name": strat["name"],
                    "scenario_start": prepared[0].index[0].date(), "scenario_end": prepared[0].index[-1].date(),
                    "status": "Success", "metrics": med, "portfolio_value": band,
                    "dist": summarize_distribution([m["total_return"] for m in per_path], bench),
                    "mdd_dist": summarize_distribution([m["max_drawdown"] for m in per_path]),
                    "path_returns": [m["total_return"] for m in per_path],
                    "bench_median": float(np.median(bench)), "sim_info": info})
    return out


def run_multi_scenario_comparison(
    selected_strategies: List[Dict],
    selected_stocks: List[Dict],
    scenarios: List[Dict],
    initial_cash: float,
    signal_buy_qty: int,
    allow_short: bool,
    commission_rate: float = DEFAULT_COMMISSION_RATE,
    sell_tax_rate: float = DEFAULT_SELL_TAX_RATE,
    execution: str = "next_open",
    cash_rate: float = 0.0,
) -> List[Dict]:
    results = []
    total_runs = _count_total_runs(selected_strategies, selected_stocks, scenarios)

    if total_runs == 0:
        return []

    progress_bar = st.progress(0)
    status_text = st.empty()

    current_run = 0

    for stock in selected_stocks:
        for scenario in scenarios:
            is_synthetic = scenario.get("synthetic", False)
            stock_name, stock_code = stock["Name"], stock["Code"]

            if is_synthetic:
                kw_by_strat = {
                    strat["name"]: backtest_kwargs_from_strategy(
                        {"signal_buy_qty": signal_buy_qty, "allow_short": allow_short, **strat["def"]},
                        initial_cash=initial_cash, commission_rate=commission_rate,
                        sell_tax_rate=sell_tax_rate, execution=execution, cash_rate=cash_rate)
                    for strat in selected_strategies
                }
                bench_kw = dict(initial_cash=initial_cash, buy_mode="dca", dca_freq="monthly",
                                dca_use_amount=True, dca_qty_or_amount=initial_cash,
                                commission_rate=commission_rate, sell_tax_rate=sell_tax_rate, execution=execution,
                                cash_rate=cash_rate)

                def _progress(done, label):
                    status_text.text(f"시뮬레이션: {label} ({current_run + done}/{total_runs})")
                    progress_bar.progress(min((current_run + done) / total_runs, 1.0))

                results.extend(_run_synthetic(stock, scenario, selected_strategies, kw_by_strat, bench_kw, _progress))
                current_run += len(selected_strategies) * scenario["spec"].n_paths
                continue

            for strat in selected_strategies:
                current_run += 1
                label = f"{strat['name']} | {stock_name} | {scenario['name']}"
                status_text.text(f"분석 중: {label} ({current_run}/{total_runs})")

                s_def = strat['def']

                try:
                    df_prepared, _ = prepare_strategy_data(
                        stock_code,
                        scenario['start'],
                        scenario['end']
                    )

                    if df_prepared is None or df_prepared.empty:
                        results.append({
                            "id": f"{strat['name']}_{stock_code}_{scenario['name']}",
                            "strategy_name": strat['name'],
                            "stock_name": stock_name,
                            "stock_code": stock_code,
                            "scenario_name": scenario['name'],
                            "scenario_start": scenario['start'],
                            "scenario_end": scenario['end'],
                            "status": "No data",
                            "metrics": {},
                            "synthetic": is_synthetic,
                        })
                        progress_bar.progress(min(current_run / total_runs, 1.0))
                        continue

                    # 전략 파일 값 우선, 없으면 페이지 기본값. 비용·체결 방식은 페이지 설정으로 통일
                    # (공매도 허용 시 pct 매도 모드는 fixed로 자동 전환)
                    strat_def = {"signal_buy_qty": signal_buy_qty, "allow_short": allow_short, **s_def}
                    kw = backtest_kwargs_from_strategy(
                        strat_def,
                        initial_cash=initial_cash,
                        commission_rate=commission_rate,
                        sell_tax_rate=sell_tax_rate,
                        execution=execution,
                        cash_rate=cash_rate,
                    )
                    res = backtest(
                        df=df_prepared,
                        buy_rule_group=s_def.get("buy_signal"),
                        sell_rule_group=s_def.get("sell_signal"),
                        **kw,
                    )

                    metrics = res.get("metrics", {})
                    results.append({
                        "id": f"{strat['name']}_{stock_code}_{scenario['name']}",
                        "strategy_name": strat['name'],
                        "stock_name": stock_name,
                        "stock_code": stock_code,
                        "scenario_name": scenario['name'],
                        "scenario_start": scenario['start'],
                        "scenario_end": scenario['end'],
                        "status": "Success",
                        "metrics": metrics,
                        "portfolio_value": res.get("portfolio_value"),
                        "trades": res.get("trades"),
                        "full_res": res,
                        "df_plot": df_prepared,
                        "synthetic": is_synthetic,
                    })

                except Exception as e:
                    results.append({
                        "id": f"{strat['name']}_{stock_code}_{scenario['name']}",
                        "strategy_name": strat['name'],
                        "stock_name": stock_name,
                        "stock_code": stock_code,
                        "scenario_name": scenario['name'],
                        "scenario_start": scenario['start'],
                        "scenario_end": scenario['end'],
                        "status": f"Error: {str(e)}",
                        "metrics": {},
                        "synthetic": is_synthetic,
                    })

                progress_bar.progress(min(current_run / total_runs, 1.0))

    status_text.empty()
    progress_bar.empty()
    return results


def _build_heatmap(df_summary: pd.DataFrame, metric_col: str, row_col: str, col_col: str) -> go.Figure:
    pivot = df_summary.pivot_table(index=row_col, columns=col_col, values=metric_col, aggfunc="mean")
    fig = px.imshow(
        pivot,
        text_auto=".2f",
        color_continuous_scale="RdYlGn",
        aspect="auto",
    )
    fig.update_layout(height=max(200, 60 * len(pivot)), template="plotly_white", margin=dict(l=10, r=10, t=30, b=10))
    return fig



def _cumulative_facets(results, initial_cash, color_of, dash_of) -> go.Figure:
    """One panel per scenario, so real periods and simulated paths never share an axis."""
    from plotly.subplots import make_subplots
    ok = [r for r in results if r["status"] == "Success" and r.get("portfolio_value") is not None
          and not r["portfolio_value"].empty]
    scen = list(dict.fromkeys(r["scenario_name"] for r in ok))
    ncols = 2 if len(scen) > 1 else 1
    nrows = int(np.ceil(len(scen) / ncols)) or 1
    titles = [s if len(s) <= 40 else s[:38] + "…" for s in scen]
    fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=titles, horizontal_spacing=0.07,
                        vertical_spacing=0.16 / max(nrows - 1, 1) if nrows > 1 else 0.1)
    shown = set()
    for i, sc in enumerate(scen):
        row, col = i // ncols + 1, i % ncols + 1
        for r in [x for x in ok if x["scenario_name"] == sc]:
            pv = r["portfolio_value"]
            c, d = color_of[r["strategy_name"]], dash_of[r["stock_name"]]
            name = f"{r['strategy_name']} · {r['stock_name']}"
            if r.get("synthetic") and "p05" in pv.columns:
                x = np.arange(len(pv))
                fig.add_trace(go.Scatter(x=x, y=pv["p95"] / initial_cash * 100, line=dict(width=0),
                                         showlegend=False, hoverinfo="skip"), row, col)
                fig.add_trace(go.Scatter(x=x, y=pv["p05"] / initial_cash * 100, line=dict(width=0), fill="tonexty",
                                         fillcolor=rgba(c, 0.12), showlegend=False, hoverinfo="skip"), row, col)
                y = pv["portfolio_value"] / initial_cash * 100
                fig.add_trace(go.Scatter(x=x, y=y, name=name, legendgroup=name, showlegend=name not in shown,
                                         line=dict(color=c, width=2, dash=d),
                                         hovertemplate="%{x}일차 %{y:.1f}<extra>" + name + " 중앙값</extra>"), row, col)
                fig.update_xaxes(title_text="거래일", row=row, col=col)
            else:
                y = pv["portfolio_value"] / initial_cash * 100
                fig.add_trace(go.Scatter(x=y.index, y=y, name=name, legendgroup=name, showlegend=name not in shown,
                                         line=dict(color=c, width=2, dash=d),
                                         hovertemplate="%{x|%Y-%m-%d} %{y:.1f}<extra>" + name + "</extra>"), row, col)
            shown.add(name)
        fig.add_hline(y=100, line=dict(color=REFERENCE, width=1), row=row, col=col)
    n_leg = len({f"{r['strategy_name']} · {r['stock_name']}" for r in ok})
    leg_h = 24 * ((n_leg + 1) // 2) + 40
    fig.update_layout(template="plotly_white", height=300 * nrows + leg_h + 40,
                      margin=dict(l=10, r=10, t=40, b=leg_h),
                      legend=dict(orientation="h", y=-0.04 - leg_h / (300 * nrows + leg_h + 40), yanchor="top",
                                  x=0, xanchor="left"),
                      font=dict(size=12, color=INK), hovermode="closest")
    fig.update_annotations(font=dict(size=12, color=INK), yshift=4)
    fig.update_yaxes(gridcolor=GRID)
    fig.update_yaxes(title_text="시작 = 100", col=1)
    fig.update_xaxes(showgrid=False)
    return fig


def render_strategy_comparison():
    # 헤더는 채팅 안내 메시지로 이동

    with st.sidebar:
        st.markdown("### 비교 설정")

        all_strategies = list_strategies_with_defs()
        if not all_strategies:
            st.warning("저장된 전략이 없습니다. '전략 수립' 페이지에서 먼저 전략을 저장해 주세요.")
            return

        selected_strat_names = st.multiselect(
            "비교할 전략",
            options=[s["name"] for s in all_strategies],
            default=[all_strategies[0]["name"]] if all_strategies else []
        )
        selected_strats = [s for s in all_strategies if s["name"] in selected_strat_names]

        st.divider()

        all_stock_names = [s['Name'] for s in MAJOR_KOSPI_STOCKS]
        selected_stock_names = st.multiselect(
            "분석 대상 종목",
            options=all_stock_names,
            default=["삼성전자", "SK하이닉스"]
        )
        selected_stocks = [s for s in MAJOR_KOSPI_STOCKS if s['Name'] in selected_stock_names]

        st.divider()

        st.markdown("#### 시나리오 (기간) 선택")
        preset_options = list(PREDEFINED_SCENARIOS.keys())
        chosen_presets = st.multiselect(
            "프리셋 시나리오",
            preset_options,
            default=["최근 1년", "2022 하락장", "2021 상승장"]
        )

        data_end = _data_end(selected_stocks)
        st.caption(f"데이터 마지막 날: {data_end} ('최근 N년'은 이 날짜 기준)")

        if "커스텀" in chosen_presets:
            with st.expander("커스텀 기간 설정", expanded=True):
                custom_start = st.date_input("시작일", value=data_end - timedelta(days=365), key="cmp_custom_start")
                custom_end = st.date_input("종료일", value=data_end, key="cmp_custom_end")

        scenarios = []
        for preset in chosen_presets:
            if preset == "커스텀":
                scenarios.append({
                    "name": f"커스텀 ({st.session_state.get('cmp_custom_start')} ~ {st.session_state.get('cmp_custom_end')})",
                    "start": st.session_state.get("cmp_custom_start", data_end - timedelta(days=365)),
                    "end": st.session_state.get("cmp_custom_end", data_end),
                })
            else:
                s, e = PREDEFINED_SCENARIOS[preset](data_end)
                scenarios.append({"name": preset, "start": s, "end": e})

        st.divider()

        # ── 가상 시나리오 (시뮬레이션) ─────────────────────────
        st.markdown("#### 가상 시나리오 (시뮬레이션)")
        use_synthetic = st.toggle("가상 시나리오 추가", value=False, key="cmp_use_synth")

        if use_synthetic and selected_stocks:
            with st.expander("시뮬레이션 설정", expanded=True):
                method = st.radio(
                    "방법", ["bootstrap", "garch"], horizontal=True, key="synth_method",
                    format_func=lambda m: {"bootstrap": "블록 부트스트랩 (권장)", "garch": "GARCH-t"}[m],
                    help="부트스트랩: 실제 거래일(수익률·갭·고저가·거래량)을 20일 안팎의 블록으로 다시 섞습니다. "
                         "GARCH-t: 변동성 군집과 두꺼운 꼬리를 모형으로 만듭니다.",
                )
                c1, c2 = st.columns(2)
                synth_start = c1.date_input("과거 데이터 시작", value=data_end - timedelta(days=365 * 3), key="synth_fit_start")
                synth_end = c2.date_input("과거 데이터 끝", value=data_end, key="synth_fit_end")
                c3, c4 = st.columns(2)
                synth_days = c3.number_input("경로 길이(거래일)", value=250, min_value=40, max_value=1000, key="synth_days",
                                             help="250 ≈ 1년")
                n_paths = c4.number_input("경로 수", value=200, min_value=20, max_value=2000, step=20, key="synth_n_paths",
                                          help="많을수록 분포가 안정됩니다. 200개 × 전략 수만큼 백테스트합니다.")

                vol_presets = {"과거와 같음 (1.0×)": 1.0, "스트레스 (1.5×)": 1.5, "고스트레스 (2.0×)": 2.0, "극단 (3.0×)": 3.0}
                vol_label = st.selectbox("변동성", list(vol_presets) + ["커스텀"], key="synth_stress")
                vol_scale = (st.slider("변동성 배수", 0.5, 4.0, 1.5, 0.1, key="synth_vol_custom")
                             if vol_label == "커스텀" else vol_presets[vol_label])

                drift_presets = {"중립 (중앙값 0%/년)": 0.0, "하락 (중앙값 −15%/년)": -0.15,
                                 "상승 (중앙값 +10%/년)": 0.10, "과거 평균 그대로": None}
                drift_label = st.selectbox("추세", list(drift_presets) + ["커스텀"], key="synth_trend",
                                           help="경로들의 중앙값이 이 연수익률이 되도록 맞춥니다. "
                                                "'과거 평균 그대로'는 과거 데이터 기간의 추세를 미래로 연장하므로 주의하세요.")
                annual_drift = (st.slider("중앙값 연수익률(%)", -50.0, 50.0, 0.0, 1.0, key="synth_drift_custom") / 100
                                if drift_label == "커스텀" else drift_presets[drift_label])

                garch_start = "long_run"
                if method == "garch":
                    garch_start = st.radio("시작 변동성", ["long_run", "current"], horizontal=True, key="synth_garch_start",
                                           format_func=lambda x: {"long_run": "장기 평균", "current": "마지막 날 수준"}[x])
                seed = st.number_input("난수 시드", value=42, min_value=0, step=1, key="synth_seed",
                                       help="같은 시드면 같은 경로가 나옵니다.")

                spec = SimulationSpec(method=method, n_paths=int(n_paths), n_days=int(synth_days), vol_scale=float(vol_scale),
                                      annual_drift=annual_drift, garch_start=garch_start, seed=int(seed))
                scenarios.append({"name": spec.label(), "synthetic": True, "spec": spec,
                                  "fit_start": synth_start, "fit_end": synth_end,
                                  "start": "-", "end": "-"})
                st.caption(f"종목마다 자기 과거 데이터로 {int(n_paths)}개 경로를 만들고, 결과는 분포(중앙값, 5~95%)로 보여줍니다.")

                flow_cols = sorted({c for strat in selected_strats for c in unavailable_columns(strat["def"])})
                if flow_cols:
                    st.warning(f"수급 데이터는 가상 경로에 없어서 **{', '.join(flow_cols)}** 조건은 항상 거짓으로 처리됩니다.")

        elif use_synthetic and not selected_stocks:
            st.info("종목을 먼저 선택해 주세요.")
        st.divider()

        with st.expander("실행 파라미터", expanded=False):
            initial_cash = st.number_input("초기 자산 (원)", value=10_000_000, step=1_000_000)
            signal_buy_qty = st.number_input("기본 매수 수량 (주)", value=10, min_value=1)
            allow_short = st.toggle("공매도 허용", value=False)
            if allow_short:
                st.caption("공매도 허용 시 pct 매도 모드 전략은 fixed로 자동 전환됩니다.")
            st.caption("매수 수량·공매도는 전략 파일에 값이 없을 때만 쓰입니다.")
            execution = st.selectbox(
                "체결 시점", ["next_open", "close"],
                format_func=lambda e: {"next_open": "다음 날 시가 (권장)", "close": "신호 당일 종가 (낙관적)"}[e],
                key="cmp_execution",
            )
            c_fee, c_tax = st.columns(2)
            commission_rate = c_fee.number_input(
                "수수료(%)", min_value=0.0, max_value=1.0, step=0.005, format="%.3f",
                value=DEFAULT_COMMISSION_RATE * 100, key="cmp_commission") / 100
            sell_tax_rate = c_tax.number_input(
                "매도세(%)", min_value=0.0, max_value=1.0, step=0.01, format="%.2f",
                value=DEFAULT_SELL_TAX_RATE * 100, key="cmp_sell_tax") / 100
            cash_rate = st.number_input("현금 이자(연 %)", min_value=0.0, max_value=20.0, step=0.25, format="%.2f",
                                        value=0.0, key="cmp_cash_rate") / 100


    run_btn = st.session_state.pop("strat_comp_run_strat_comp", False)

    if run_btn and (not selected_strats or not selected_stocks or not scenarios):
        run_btn = False

    if run_btn:
        with st.spinner("백테스트 실행 중..."):
            results = run_multi_scenario_comparison(
                selected_strats, selected_stocks, scenarios, initial_cash, signal_buy_qty, allow_short,
                commission_rate=commission_rate, sell_tax_rate=sell_tax_rate, execution=execution,
                cash_rate=cash_rate,
            )
        st.session_state.cmp_results = results
        st.session_state.cmp_initial_cash = initial_cash

    if not st.session_state.get("cmp_results"):
        strat_names = ", ".join(s["name"] for s in selected_strats) if selected_strats else "없음"
        stock_names = ", ".join(s["Name"] for s in selected_stocks) if selected_stocks else "없음"
        scenario_names = ", ".join(s["name"] for s in scenarios) if scenarios else "없음"
        action_context = (
            f"**{strat_names}** 전략을 **{stock_names}** 종목에 대해 다중 시나리오 백테스트를 실행하려고 합니다.\n\n"
            f"시나리오: `{scenario_names}`"
        )
        render_chat_page(
            page_key="strat_comp",
            page_label="전략 비교",
            agent_name="StrategyCompAnalyst",
            agent_role="전략 비교 분석 및 포트폴리오 구성",
            build_context=lambda: f"전략 비교 분석 미실행 상태",
            page_content=ContentPage(),
            quick_prompts={},
            actions=[{"label": "분석 실행", "icon": "assessment", "key": "run_strat_comp", "type": "primary", "context": action_context}],
        )
        return

    results = st.session_state.cmp_results
    initial_cash = st.session_state.get("cmp_initial_cash", 10_000_000)

    summary_rows = []
    for r in results:
        m = r.get("metrics", {})
        d = r.get("dist")
        summary_rows.append({
            "유형": f"가상 ({d['n']}경로, 중앙값)" if d else "실제",
            "전략": r["strategy_name"],
            "종목": r["stock_name"],
            "시나리오": r["scenario_name"],
            "기간": f"{r['scenario_start']} ~ {r['scenario_end']}",
            "총 수익률(%)": round(m.get("total_return", 0), 2),
            "수익률 5~95%": f"{d['p05']:+.1f} ~ {d['p95']:+.1f}" if d else "-",
            "손실 확률(%)": f"{(1 - d['p_positive']) * 100:.1f}" if d else "-",
            "단순보유 초과 확률(%)": f"{d['p_beat_bench'] * 100:.1f}" if d and "p_beat_bench" in d else "-",
            "MDD(%)": round(m.get("max_drawdown", 0), 2),
            "승률(%)": round(m.get("win_rate", 0), 1),
            "샤프": round(m.get("sharpe", 0), 2),
            "투자 비중(%)": round(m.get("exposure_pct", 0), 1),
            "매수 횟수": int(m.get("buy_count", 0)),
            "최종 자산": int(m.get("final_value", 0)),
            "상태": r["status"],
            "_id": r["id"],
        })

    df_summary = pd.DataFrame(summary_rows)
    success_df = df_summary[df_summary["상태"] == "Success"]

    # ── 결과를 ContentBlock으로 변환 (채팅 안으로) ──
    content_blocks = []

    # 요약 테이블
    display_df = df_summary.drop(columns=["_id"], errors="ignore")
    if not display_df.empty:
        content_blocks.append(ContentBlock(
            kind="dataframe",
            data=display_df.to_dict("records"),
            title="전체 성과 요약",
            collapsible=True,
            expanded=True,
        ))

    # 최고/최저 조합
    if not success_df.empty:
        best_idx = success_df["총 수익률(%)"].idxmax()
        worst_idx = success_df["총 수익률(%)"].idxmin()
        best = success_df.loc[best_idx]
        worst = success_df.loc[worst_idx]

        content_blocks.append(ContentBlock(
            kind="markdown",
            data=(
                f"**최고 조합**: `{best['전략']}` × `{best['종목']}` × `{best['시나리오']}` "
                f"— 수익률 **{best['총 수익률(%)']:.2f}%** | MDD {best['MDD(%)']:.2f}%\n\n"
                f"**최저 조합**: `{worst['전략']}` × `{worst['종목']}` × `{worst['시나리오']}` "
                f"— 수익률 **{worst['총 수익률(%)']:.2f}%** | MDD {worst['MDD(%)']:.2f}%"
            ),
        ))

        # 히트맵 (전략 × 종목)
        fig_hm = _build_heatmap(success_df, "총 수익률(%)", row_col="전략", col_col="종목")
        content_blocks.append(ContentBlock(
            kind="plotly",
            data=fig_hm.to_dict(),
            title="전략 × 종목 히트맵",
            collapsible=True,
            expanded=False,
        ))

        strat_order = list(dict.fromkeys(r["strategy_name"] for r in results if r["status"] == "Success"))
        stock_order = list(dict.fromkeys(r["stock_name"] for r in results if r["status"] == "Success"))
        color_of = {n: CATEGORICAL[i % len(CATEGORICAL)] for i, n in enumerate(strat_order)}
        dash_of = {n: DASHES[i % len(DASHES)] for i, n in enumerate(stock_order)}

        # 가상 시나리오: 경로별 수익률 분포 (색 = 전략)
        sim_results = [r for r in results if r.get("dist") and r["status"] == "Success"]
        if sim_results:
            fig_box = go.Figure()
            for r in sim_results:
                c = color_of[r["strategy_name"]]
                fig_box.add_trace(go.Box(y=r["path_returns"], name=f"{r['strategy_name']}<br>{r['stock_name']}",
                                         boxpoints=False, marker_color=c, line=dict(color=c, width=1.5),
                                         fillcolor=rgba(c, 0.25)))
            fig_box.add_hline(y=0, line=dict(color=INK, width=1))
            fig_box.update_layout(template="plotly_white", height=420, yaxis_title="경로별 총 수익률 (%)",
                                  showlegend=False, margin=dict(l=10, r=10, t=30, b=10))
            fig_box.update_yaxes(gridcolor=GRID, ticksuffix="%")
            info = sim_results[0].get("sim_info", {})
            content_blocks.append(ContentBlock(
                kind="plotly",
                data=fig_box.to_dict(),
                title="가상 시나리오 수익률 분포",
                comment=(f"{sim_results[0]['scenario_name']} · 과거 {info.get('hist_days', '?')}거래일 기준 "
                         f"(연 변동성 {info.get('hist_ann_vol', 0) * 100:.0f}%). 상자 = 25~75%, 수염 = 1.5 IQR."),
                collapsible=True,
                expanded=True,
            ))

        # 누적 수익률: 시나리오마다 작은 차트 하나 (색 = 전략, 선 모양 = 종목)
        content_blocks.append(ContentBlock(
            kind="plotly",
            data=_cumulative_facets(results, initial_cash, color_of, dash_of).to_dict(),
            title="누적 수익률 비교",
            comment="시나리오별로 나눴습니다. 색은 전략, 선 모양은 종목입니다. 가상 시나리오는 경로 중앙값과 5~95% 범위입니다.",
            collapsible=True,
            expanded=True,
        ))

    # ── AI 분석 섹션 (탭 밖) ──────────────────────────────────
    if not success_df.empty:
        best = success_df.loc[success_df["총 수익률(%)"].idxmax()]
        worst = success_df.loc[success_df["총 수익률(%)"].idxmin()]
        n_strats = success_df["전략"].nunique()
        n_stocks = success_df["종목"].nunique()
        n_scenarios = success_df["시나리오"].nunique()
        avg_return = success_df["총 수익률(%)"].mean()
        avg_sharpe = success_df["샤프"].mean()

        initial_comment = interpret_strategy_comparison(
            success_df=success_df,
            n_strats=n_strats,
            n_stocks=n_stocks,
            n_scenarios=n_scenarios,
        )

        top5 = success_df.nlargest(5, "총 수익률(%)")[["전략", "종목", "시나리오", "총 수익률(%)", "MDD(%)", "샤프"]].to_string(index=False)

        def _build_strat_comp_context():
            return f"""
- 비교 조합 수: {len(success_df)}개 (전략 {n_strats} × 종목 {n_stocks} × 시나리오 {n_scenarios})
- 평균 수익률: {avg_return:.2f}%
- 평균 샤프: {avg_sharpe:.2f}
- 최고 조합: {best['전략']} × {best['종목']} × {best['시나리오']} (수익률 {best['총 수익률(%)']:.2f}%, 샤프 {best['샤프']:.2f})
- 최저 조합: {worst['전략']} × {worst['종목']} × {worst['시나리오']} (수익률 {worst['총 수익률(%)']:.2f}%)
- Top 5 조합:
{top5}
"""

        strat_comp_prompts = {
            "1. 비교 분석": [
                {"label": "최적 전략-종목 조합", "prompt": "비교 결과를 바탕으로, 리스크 대비 수익이 가장 좋은 전략-종목 조합 Top 3를 선정하고 그 이유를 설명해줘."},
                {"label": "시나리오 강건성 평가", "prompt": "각 전략이 다양한 시나리오(실제 데이터 vs 합성 시나리오)에서 얼마나 강건한 성과를 보이는지 분석하고, 가장 안정적인 전략을 추천해줘."},
                {"label": "리스크 대비 수익", "prompt": "샤프 지수와 MDD를 기준으로 리스크 대비 수익이 가장 효율적인 조합을 분석하고, 보수적/공격적 투자자에게 각각 추천할 조합을 알려줘."},
            ],
            "2. 포트폴리오 구성": [
                {"label": "전략 조합 시너지", "prompt": "서로 다른 전략을 조합했을 때 분산 효과를 극대화할 수 있는 포트폴리오 구성을 제안해줘."},
                {"label": "스트레스 테스트 해석", "prompt": "합성 시나리오(GARCH 기반) 결과를 해석하고, 극단적 시장 상황에서 각 전략의 예상 성과를 분석해줘."},
            ],
        }

        # ── 채팅 = 메인 UI (차트/테이블이 채팅 안으로) ──
        page_content = ContentPage(
            blocks=content_blocks,
            summary=initial_comment,
        )
        render_chat_page(
            page_key="strat_comp",
            page_label="전략 비교",
            agent_name="StrategyCompAnalyst",
            agent_role="전략 비교 분석 및 포트폴리오 구성",
            build_context=_build_strat_comp_context,
            page_content=page_content,
            quick_prompts=strat_comp_prompts,
            actions=[{"label": "분석 재실행", "icon": "refresh", "key": "run_strat_comp", "type": "secondary"}],
        )
