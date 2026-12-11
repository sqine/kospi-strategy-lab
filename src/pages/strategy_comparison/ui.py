"""
Strategy Comparison UI Page.
Migrated from src/ui/strategy_comparison.py with updated imports to FSD structure.
"""

import streamlit as st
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
from src.entities.scenario.garch_generator import (
    fit_and_generate_paths,
    prepare_synthetic_data,
    scan_strategy_non_close_refs,
)
from src.shared.constants.stocks import MAJOR_KOSPI_STOCKS
from src.shared.utils.formatting import format_number
from src.data_pipeline.loader import load_ohlcv
from src.widgets.ai_chat.content_blocks import ContentBlock, ContentPage
from src.widgets.ai_chat.section import render_chat_page
from src.widgets.ai_chat.data_interpreter import interpret_strategy_comparison


PREDEFINED_SCENARIOS = {
    "최근 1년": lambda: (date.today() - timedelta(days=365), date.today()),
    "최근 2년": lambda: (date.today() - timedelta(days=365*2), date.today()),
    "최근 3년": lambda: (date.today() - timedelta(days=365*3), date.today()),
    "2020 코로나 급락": lambda: (date(2020, 1, 1), date(2020, 6, 30)),
    "2020 V자 반등": lambda: (date(2020, 4, 1), date(2021, 1, 31)),
    "2021 상승장": lambda: (date(2021, 1, 1), date(2021, 12, 31)),
    "2022 하락장": lambda: (date(2022, 1, 1), date(2022, 12, 31)),
    "2023 반등장": lambda: (date(2023, 1, 1), date(2023, 12, 31)),
    "커스텀": lambda: (date.today() - timedelta(days=365), date.today()),
}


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
            total += n_strats  # 기준 종목 1개만
        else:
            total += n_strats * len(selected_stocks)
    return total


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
            # 가상 시나리오는 기준 종목만 실행
            is_synthetic = scenario.get("synthetic", False)
            if is_synthetic and stock["Code"] != scenario.get("base_stock_code"):
                continue

            stock_name = scenario.get("base_stock_name", stock["Name"]) if is_synthetic else stock["Name"]
            stock_code = scenario.get("base_stock_code", stock["Code"]) if is_synthetic else stock["Code"]

            for strat in selected_strategies:
                current_run += 1
                label = f"{strat['name']} | {stock_name} | {scenario['name']}"
                status_text.text(f"분석 중: {label} ({current_run}/{total_runs})")

                s_def = strat['def']

                try:
                    if is_synthetic:
                        df_prepared = scenario["synthetic_df"]
                    else:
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


def render_strategy_comparison():
    # 헤더는 채팅 안내 메시지로 이동

    with st.sidebar:
        st.markdown("### :material/settings: 비교 설정")

        all_strategies = list_strategies_with_defs()
        if not all_strategies:
            st.warning("저장된 전략이 없습니다. '전략 수립' 페이지에서 먼저 전략을 저장해 주세요.")
            return

        selected_strat_names = st.multiselect(
            ":material/auto_awesome_motion: 비교할 전략",
            options=[s["name"] for s in all_strategies],
            default=[all_strategies[0]["name"]] if all_strategies else []
        )
        selected_strats = [s for s in all_strategies if s["name"] in selected_strat_names]

        st.divider()

        all_stock_names = [s['Name'] for s in MAJOR_KOSPI_STOCKS]
        selected_stock_names = st.multiselect(
            ":material/candlestick_chart: 분석 대상 종목",
            options=all_stock_names,
            default=["삼성전자", "SK하이닉스"]
        )
        selected_stocks = [s for s in MAJOR_KOSPI_STOCKS if s['Name'] in selected_stock_names]

        st.divider()

        st.markdown("#### :material/schedule: 시나리오 (기간) 선택")
        preset_options = list(PREDEFINED_SCENARIOS.keys())
        chosen_presets = st.multiselect(
            "프리셋 시나리오",
            preset_options,
            default=["최근 1년", "2022 하락장", "2021 상승장"]
        )

        if "커스텀" in chosen_presets:
            with st.expander("커스텀 기간 설정", expanded=True):
                custom_start = st.date_input("시작일", value=date.today() - timedelta(days=365), key="cmp_custom_start")
                custom_end = st.date_input("종료일", value=date.today(), key="cmp_custom_end")

        scenarios = []
        for preset in chosen_presets:
            if preset == "커스텀":
                scenarios.append({
                    "name": f"커스텀 ({st.session_state.get('cmp_custom_start')} ~ {st.session_state.get('cmp_custom_end')})",
                    "start": st.session_state.get("cmp_custom_start", date.today() - timedelta(days=365)),
                    "end": st.session_state.get("cmp_custom_end", date.today()),
                })
            else:
                s, e = PREDEFINED_SCENARIOS[preset]()
                scenarios.append({"name": preset, "start": s, "end": e})

        st.divider()

        # ── 가상 시나리오 (GARCH) ──────────────────────────────
        st.markdown("#### :material/science: 가상 시나리오 (GARCH)")
        use_synthetic = st.toggle("가상 시나리오 추가", value=False, key="cmp_use_synth")

        if use_synthetic and selected_stocks:
            with st.expander("GARCH 시나리오 설정", expanded=True):
                synth_base_stock = st.selectbox(
                    "GARCH 기준 종목",
                    options=[s["Name"] for s in selected_stocks],
                    key="synth_base_stock",
                )
                synth_col1, synth_col2 = st.columns(2)
                synth_start = synth_col1.date_input(
                    "피팅 시작일",
                    value=date.today() - timedelta(days=365 * 3),
                    key="synth_fit_start",
                )
                synth_end = synth_col2.date_input(
                    "피팅 종료일",
                    value=date.today(),
                    key="synth_fit_end",
                )

                synth_days = st.number_input(
                    "시뮬레이션 거래일 수",
                    value=250, min_value=20, max_value=1000,
                    key="synth_days",
                    help="250 ≈ 1년",
                )

                _STRESS_PRESETS = {
                    "보통 (1.0×)": 1.0,
                    "스트레스 (1.5×)": 1.5,
                    "고스트레스 (2.0×)": 2.0,
                    "극단 (3.0×)": 3.0,
                }
                stress_col, trend_col = st.columns(2)

                stress_preset = stress_col.selectbox(
                    "변동성 수준",
                    list(_STRESS_PRESETS.keys()) + ["커스텀"],
                    key="synth_stress",
                )
                if stress_preset == "커스텀":
                    vol_multiplier = stress_col.slider("변동성 배수", 0.5, 5.0, 1.5, 0.1, key="synth_vol_custom")
                else:
                    vol_multiplier = _STRESS_PRESETS[stress_preset]

                _TREND_PRESETS = {
                    "현행 유지 (피팅 μ)": None,
                    "상승 (+5% 연간)": 5.0,
                    "하락 (−10% 연간)": -10.0,
                    "횡보 (0%)": 0.0,
                }
                trend_preset = trend_col.selectbox(
                    "추세 조정",
                    list(_TREND_PRESETS.keys()) + ["커스텀"],
                    key="synth_trend",
                )
                if trend_preset == "커스텀":
                    annual_drift = trend_col.slider("연간 수익률 (%)", -30.0, 30.0, 0.0, 1.0, key="synth_drift_custom")
                else:
                    annual_drift = _TREND_PRESETS[trend_preset]

                n_paths = st.slider("시뮬레이션 경로 수", 1, 10, 3, key="synth_n_paths")

        elif use_synthetic and not selected_stocks:
            st.info("종목을 먼저 선택해 주세요.")

        st.divider()

        with st.expander(":material/tune: 실행 파라미터", expanded=False):
            initial_cash = st.number_input("초기 자산 (원)", value=10_000_000, step=1_000_000)
            signal_buy_qty = st.number_input("기본 매수 수량 (주)", value=10, min_value=1)
            allow_short = st.toggle("공매도 허용", value=False)
            if allow_short:
                st.caption("⚠️ 공매도 허용 시 pct 매도 모드 전략은 fixed로 자동 전환됩니다.")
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

        # ── 가상 시나리오 생성 (실행 버튼 전) ──────────────────
        if use_synthetic and selected_stocks:
            base_stock_obj = next((s for s in selected_stocks if s["Name"] == synth_base_stock), None)
            if base_stock_obj:
                try:
                    hist_df = load_ohlcv(base_stock_obj["Code"], synth_start, synth_end)
                    if hist_df is not None and len(hist_df) >= 100:
                        paths, garch_params = fit_and_generate_paths(
                            hist_df["Close"],
                            n_paths=n_paths,
                            n_days=synth_days,
                            vol_multiplier=vol_multiplier,
                            annual_drift_pct=annual_drift,
                        )

                        stress_label = stress_preset.split("(")[0].strip() if stress_preset != "커스텀" else f"{vol_multiplier:.1f}×"
                        trend_label = trend_preset.split("(")[0].strip() if trend_preset != "커스텀" else f"{annual_drift:+.0f}%"

                        for i, path_df in enumerate(paths):
                            prepared = prepare_synthetic_data(path_df, history=hist_df)
                            scenarios.append({
                                "name": f"[SIM] {stress_label}·{trend_label} #{i+1}",
                                "start": path_df.index[0].date(),
                                "end": path_df.index[-1].date(),
                                "synthetic": True,
                                "synthetic_df": prepared,
                                "base_stock_code": base_stock_obj["Code"],
                                "base_stock_name": base_stock_obj["Name"],
                            })

                        # 경고: 전략이 Close 외 변수를 참조하는 경우
                        warned_cols = set()
                        for strat in selected_strats:
                            refs = scan_strategy_non_close_refs(strat["def"])
                            warned_cols.update(refs)
                        if warned_cols:
                            st.warning(
                                f"선택하신 전략의 **{', '.join(warned_cols)}** 조건은 "
                                f"가상 시나리오에서 종가(Close) 기준으로 대체됩니다."
                            )

                        st.caption(
                            f"✅ GARCH 피팅 완료 ({base_stock_obj['Name']}, "
                            f"{len(hist_df)}거래일) → {n_paths}개 경로 생성"
                        )
                    else:
                        st.error("GARCH 피팅을 위한 데이터가 부족합니다 (최소 100거래일 필요).")
                except Exception as e:
                    st.error(f"GARCH 피팅 오류: {e}")

    # 액션 바에서 트리거
    run_btn = st.session_state.pop("strat_comp_run_strat_comp", False)

    if run_btn and (not selected_strats or not selected_stocks or not scenarios):
        run_btn = False

    if run_btn:
        with st.spinner("백테스트 실행 중..."):
            results = run_multi_scenario_comparison(
                selected_strats, selected_stocks, scenarios, initial_cash, signal_buy_qty, allow_short,
                commission_rate=commission_rate, sell_tax_rate=sell_tax_rate, execution=execution,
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
        summary_rows.append({
            "유형": "가상" if r.get("synthetic") else "실제",
            "전략": r["strategy_name"],
            "종목": r["stock_name"],
            "시나리오": r["scenario_name"],
            "기간": f"{r['scenario_start']} ~ {r['scenario_end']}",
            "총 수익률(%)": round(m.get("total_return", 0), 2),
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
            title="📊 전체 성과 요약",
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
                f"🏆 **최고 조합**: `{best['전략']}` × `{best['종목']}` × `{best['시나리오']}` "
                f"— 수익률 **{best['총 수익률(%)']:.2f}%** | MDD {best['MDD(%)']:.2f}%\n\n"
                f"⚠️ **최저 조합**: `{worst['전략']}` × `{worst['종목']}` × `{worst['시나리오']}` "
                f"— 수익률 **{worst['총 수익률(%)']:.2f}%** | MDD {worst['MDD(%)']:.2f}%"
            ),
        ))

        # 히트맵 (전략 × 종목)
        fig_hm = _build_heatmap(success_df, "총 수익률(%)", row_col="전략", col_col="종목")
        content_blocks.append(ContentBlock(
            kind="plotly",
            data=fig_hm.to_dict(),
            title="🗺️ 전략 × 종목 히트맵",
            collapsible=True,
            expanded=False,
        ))

        # 누적 수익률 차트 (필터 없이 전체 표시)
        fig_cmp = go.Figure()
        colors = px.colors.qualitative.Plotly
        color_idx = 0
        for r in results:
            if r["status"] != "Success":
                continue
            pv = r["portfolio_value"]
            if pv is None or pv.empty:
                continue
            pv_series = pv["portfolio_value"]
            norm_pv = (pv_series / initial_cash) * 100
            is_sim = r.get("synthetic", False)
            fig_cmp.add_trace(go.Scatter(
                x=pv_series.index,
                y=norm_pv,
                name=f"{r['strategy_name']} | {r['stock_name']} | {r['scenario_name']}",
                line=dict(
                    color=colors[color_idx % len(colors)],
                    width=1.5,
                    dash="dash" if is_sim else "solid",
                ),
            ))
            color_idx += 1

        fig_cmp.update_layout(
            template="plotly_white",
            height=550,
            xaxis_title="날짜",
            yaxis_title="정규화된 성과 (Base=100)",
            hovermode="x unified",
            legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.01)
        )
        fig_cmp.add_hline(y=100, line_dash="dot", line_color="gray", annotation_text="기준선(100)")
        content_blocks.append(ContentBlock(
            kind="plotly",
            data=fig_cmp.to_dict(),
            title="📈 누적 수익률 비교",
            collapsible=True,
            expanded=False,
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
