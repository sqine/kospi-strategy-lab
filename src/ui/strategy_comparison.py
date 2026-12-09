import streamlit as st
import pandas as pd
import numpy as np
import os
import json
import glob
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta, date
from typing import List, Dict, Any, Optional

from src.analysis.strategy_engine import backtest, prepare_strategy_data
from src.analysis.strategy_viz import (
    build_strategy_chart,
    build_pnl_chart,
    build_trade_step_chart,
    build_return_dist_chart
)
from src.data_pipeline.loader import (
    MAJOR_KOSPI_STOCKS,
    format_number,
    format_ratio,
)

STRATEGY_DIR = "data/config/strategies"

# ─── Predefined Scenarios ─────────────────────────────────────────────────────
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


def list_strategies() -> List[Dict]:
    """List all saved strategies with their names and definitions."""
    strategies = []
    files = glob.glob(f"{STRATEGY_DIR}/*.json")
    for f in files:
        try:
            with open(f, "r", encoding="utf-8") as file:
                data = json.load(file)
                strategies.append({
                    "name": data.get("name", os.path.basename(f)),
                    "def": data,
                    "path": f
                })
        except Exception:
            continue
    return sorted(strategies, key=lambda x: x["name"])


def run_multi_scenario_comparison(
    selected_strategies: List[Dict],
    selected_stocks: List[Dict],
    scenarios: List[Dict],  # [{"name": str, "start": date, "end": date}]
    initial_cash: float,
    signal_buy_qty: int,
    allow_short: bool
) -> List[Dict]:
    """
    Runs backtests for all strategy × stock × scenario combinations.
    Returns a flat list of result dicts.
    """
    results = []
    total_runs = len(selected_strategies) * len(selected_stocks) * len(scenarios)

    if total_runs == 0:
        return []

    progress_bar = st.progress(0)
    status_text = st.empty()

    current_run = 0

    for stock in selected_stocks:
        for scenario in scenarios:
            for strat in selected_strategies:
                current_run += 1
                label = f"{strat['name']} | {stock['Name']} | {scenario['name']}"
                status_text.text(f"분석 중: {label} ({current_run}/{total_runs})")

                s_def = strat['def']

                try:
                    # prepare_strategy_data loads data internally with the given ticker and period
                    df_prepared, _ = prepare_strategy_data(
                        stock['Code'],
                        scenario['start'],
                        scenario['end']
                    )

                    if df_prepared is None or df_prepared.empty:
                        results.append({
                            "id": f"{strat['name']}_{stock['Code']}_{scenario['name']}",
                            "strategy_name": strat['name'],
                            "stock_name": stock['Name'],
                            "stock_code": stock['Code'],
                            "scenario_name": scenario['name'],
                            "scenario_start": scenario['start'],
                            "scenario_end": scenario['end'],
                            "status": "No data",
                            "metrics": {}
                        })
                        progress_bar.progress(min(current_run / total_runs, 1.0))
                        continue

                    res = backtest(
                        df=df_prepared,
                        buy_rule_group=s_def.get("buy_logic"),
                        sell_rule_group=s_def.get("sell_logic"),
                        initial_cash=initial_cash,
                        signal_buy_qty=s_def.get("buy_qty", signal_buy_qty),
                        sell_mode=s_def.get("sell_mode", "fixed"),
                        sell_qty=s_def.get("sell_qty", 1),
                        sell_pct=s_def.get("sell_pct", 0.5),
                        buy_mode=s_def.get("buy_mode", "signal"),
                        allow_short=s_def.get("allow_short", allow_short)
                    )

                    metrics = res.get("metrics", {})
                    results.append({
                        "id": f"{strat['name']}_{stock['Code']}_{scenario['name']}",
                        "strategy_name": strat['name'],
                        "stock_name": stock['Name'],
                        "stock_code": stock['Code'],
                        "scenario_name": scenario['name'],
                        "scenario_start": scenario['start'],
                        "scenario_end": scenario['end'],
                        "status": "Success",
                        "metrics": metrics,
                        "portfolio_value": res.get("portfolio_value"),
                        "trades": res.get("trades"),
                        "full_res": res,
                        "df_plot": df_prepared
                    })

                except Exception as e:
                    results.append({
                        "id": f"{strat['name']}_{stock['Code']}_{scenario['name']}",
                        "strategy_name": strat['name'],
                        "stock_name": stock['Name'],
                        "stock_code": stock['Code'],
                        "scenario_name": scenario['name'],
                        "scenario_start": scenario['start'],
                        "scenario_end": scenario['end'],
                        "status": f"Error: {str(e)}",
                        "metrics": {}
                    })

                progress_bar.progress(min(current_run / total_runs, 1.0))

    status_text.empty()
    progress_bar.empty()
    return results


def _build_heatmap(df_summary: pd.DataFrame, metric_col: str, row_col: str, col_col: str) -> go.Figure:
    """Creates a heatmap from summary data."""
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
    st.header(":material/compare: 전략 비교 분석 (Multi-Strategy · Multi-Stock · Multi-Scenario)")
    st.caption("여러 전략을 동등한 조건에서 여러 종목, 여러 시나리오(기간)에 대해 실행하고 결과를 비교합니다.")

    # ─── Sidebar ──────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### :material/settings: 비교 설정")

        # 1. Strategies
        all_strategies = list_strategies()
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

        # 2. Stocks
        all_stock_names = [s['Name'] for s in MAJOR_KOSPI_STOCKS]
        selected_stock_names = st.multiselect(
            ":material/candlestick_chart: 분석 대상 종목",
            options=all_stock_names,
            default=["삼성전자", "SK하이닉스"]
        )
        selected_stocks = [s for s in MAJOR_KOSPI_STOCKS if s['Name'] in selected_stock_names]

        st.divider()

        # 3. Scenarios (Time Periods)
        st.markdown("#### :material/schedule: 시나리오 (기간) 선택")
        preset_options = list(PREDEFINED_SCENARIOS.keys())
        chosen_presets = st.multiselect(
            "프리셋 시나리오",
            preset_options,
            default=["최근 1년", "2022 하락장", "2021 상승장"]
        )

        # Custom scenario editor
        if "커스텀" in chosen_presets:
            with st.expander("커스텀 기간 설정", expanded=True):
                custom_start = st.date_input("시작일", value=date.today() - timedelta(days=365), key="cmp_custom_start")
                custom_end = st.date_input("종료일", value=date.today(), key="cmp_custom_end")

        # Build scenario list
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

        # 4. Execution parameters
        with st.expander(":material/tune: 실행 파라미터", expanded=False):
            initial_cash = st.number_input("초기 자산 (원)", value=10_000_000, step=1_000_000)
            signal_buy_qty = st.number_input("기본 매수 수량 (주)", value=10, min_value=1)
            allow_short = st.toggle("공매도 허용", value=False)

        run_btn = st.button(
            f"🔴 분석 실행  ({len(selected_strats)}전략 × {len(selected_stocks)}종목 × {len(scenarios)}시나리오)",
            type="primary",
            use_container_width=True,
            disabled=(not selected_strats or not selected_stocks or not scenarios)
        )

    # ─── Main Content ─────────────────────────────────────────────────────────
    if run_btn:
        with st.spinner("백테스트 실행 중..."):
            results = run_multi_scenario_comparison(
                selected_strats, selected_stocks, scenarios, initial_cash, signal_buy_qty, allow_short
            )
        st.session_state.cmp_results = results
        st.session_state.cmp_initial_cash = initial_cash

    if not st.session_state.get("cmp_results"):
        st.info("왼쪽 사이드바에서 전략·종목·시나리오를 선택한 후 '분석 실행' 버튼을 눌러주세요.", icon="👈")
        return

    results = st.session_state.cmp_results
    initial_cash = st.session_state.get("cmp_initial_cash", 10_000_000)

    # Build summary dataframe
    summary_rows = []
    for r in results:
        m = r.get("metrics", {})
        summary_rows.append({
            "전략": r["strategy_name"],
            "종목": r["stock_name"],
            "시나리오": r["scenario_name"],
            "기간": f"{r['scenario_start']} ~ {r['scenario_end']}",
            "총 수익률(%)": round(m.get("total_return_pct", 0), 2),
            "MDD(%)": round(m.get("mdd_pct", 0), 2),
            "승률(%)": round(m.get("win_rate", 0), 1),
            "샤프": round(m.get("sharpe_ratio", 0), 2),
            "매수 횟수": int(m.get("buy_count", 0)),
            "최종 자산": int(m.get("final_value", 0)),
            "상태": r["status"],
            "_id": r["id"],
        })

    df_summary = pd.DataFrame(summary_rows)
    success_df = df_summary[df_summary["상태"] == "Success"]

    # ── Tabs ─────────────────────────────────────────────────────────────────
    tab_summary, tab_heatmap, tab_chart, tab_detail = st.tabs([
        "📊 요약 비교", "🗺️ 히트맵", "📈 누적 수익률", "🔍 상세 분석"
    ])

    # ── Tab 1: Summary Table ──────────────────────────────────────────────────
    with tab_summary:
        st.subheader(":material/analytics: 전체 성과 요약")

        def color_return(val):
            if not isinstance(val, (int, float)):
                return ""
            color = "#D32F2F" if val < 0 else ("#2E7D32" if val > 0 else "#555")
            return f"color: {color}; font-weight: bold"

        display_df = df_summary.drop(columns=["_id"], errors="ignore")

        if not display_df.empty:
            formatted = display_df.style.applymap(color_return, subset=["총 수익률(%)", "MDD(%)"]).format({
                "총 수익률(%)": "{:.2f}%",
                "MDD(%)": "{:.2f}%",
                "승률(%)": "{:.1f}%",
                "샤프": "{:.2f}",
                "최종 자산": lambda x: format_number(x) if isinstance(x, (int, float)) else str(x),
            })
            st.dataframe(formatted, use_container_width=True, height=400)

        # Quick stats: best combination
        if not success_df.empty:
            best_idx = success_df["총 수익률(%)"].idxmax()
            worst_idx = success_df["총 수익률(%)"].idxmin()
            best = success_df.loc[best_idx]
            worst = success_df.loc[worst_idx]

            st.divider()
            col_best, col_worst = st.columns(2)
            with col_best:
                st.success(
                    f"**🏆 최고 조합**\n\n"
                    f"`{best['전략']}` × `{best['종목']}` × `{best['시나리오']}`\n\n"
                    f"수익률: **{best['총 수익률(%)']:.2f}%** | MDD: {best['MDD(%)']:.2f}% | 승률: {best['승률(%)']:.1f}%"
                )
            with col_worst:
                st.error(
                    f"**⚠️ 최저 조합**\n\n"
                    f"`{worst['전략']}` × `{worst['종목']}` × `{worst['시나리오']}`\n\n"
                    f"수익률: **{worst['총 수익률(%)']:.2f}%** | MDD: {worst['MDD(%)']:.2f}% | 승률: {worst['승률(%)']:.1f}%"
                )

    # ── Tab 2: Heatmaps ───────────────────────────────────────────────────────
    with tab_heatmap:
        st.subheader(":material/grid_view: 전략 × 종목 성과 히트맵")
        st.caption("셀 값은 시나리오 전체 평균입니다. 녹색이 높을수록 좋은 성과입니다.")

        if not success_df.empty:
            metric_to_show = st.selectbox(
                "표시할 지표",
                ["총 수익률(%)", "MDD(%)", "승률(%)", "샤프"],
                key="hm_metric"
            )

            # Scenario selector for heatmap
            all_scenarios_in_results = success_df["시나리오"].unique().tolist()
            hm_scenarios = st.multiselect(
                "표시할 시나리오 필터 (비워두면 전체 평균)",
                all_scenarios_in_results,
                key="hm_scenarios"
            )

            filtered_df = success_df[success_df["시나리오"].isin(hm_scenarios)] if hm_scenarios else success_df

            if not filtered_df.empty:
                fig_hm = _build_heatmap(filtered_df, metric_to_show, row_col="전략", col_col="종목")
                st.plotly_chart(fig_hm, use_container_width=True)

                st.divider()
                st.subheader("전략 × 시나리오 히트맵 (종목 평균)")
                fig_hm2 = _build_heatmap(filtered_df, metric_to_show, row_col="전략", col_col="시나리오")
                st.plotly_chart(fig_hm2, use_container_width=True)
            else:
                st.warning("선택한 조건에 해당하는 데이터가 없습니다.")
        else:
            st.warning("성공한 백테스트 결과가 없습니다.")

    # ── Tab 3: Cumulative Performance Chart ──────────────────────────────────
    with tab_chart:
        st.subheader(":material/show_chart: 누적 수익률 비교")
        st.caption("초기 자산을 100으로 정규화한 상대 성과를 비교합니다.")

        if not success_df.empty:
            # Filters for cleaner chart
            chart_filter_col1, chart_filter_col2, chart_filter_col3 = st.columns(3)
            filter_strats = chart_filter_col1.multiselect(
                "전략 필터", success_df["전략"].unique().tolist(), key="ch_strats"
            )
            filter_stocks = chart_filter_col2.multiselect(
                "종목 필터", success_df["종목"].unique().tolist(), key="ch_stocks"
            )
            filter_scenarios = chart_filter_col3.multiselect(
                "시나리오 필터", success_df["시나리오"].unique().tolist(), key="ch_scenarios"
            )

            fig_cmp = go.Figure()
            colors = px.colors.qualitative.Plotly

            color_idx = 0
            for r in results:
                if r["status"] != "Success":
                    continue

                # Apply filters
                if filter_strats and r["strategy_name"] not in filter_strats:
                    continue
                if filter_stocks and r["stock_name"] not in filter_stocks:
                    continue
                if filter_scenarios and r["scenario_name"] not in filter_scenarios:
                    continue

                pv = r["portfolio_value"]
                if pv is None or pv.empty:
                    continue

                pv_series = pv["portfolio_value"]
                norm_pv = (pv_series / initial_cash) * 100

                fig_cmp.add_trace(go.Scatter(
                    x=pv_series.index,
                    y=norm_pv,
                    name=f"{r['strategy_name']} | {r['stock_name']} | {r['scenario_name']}",
                    line=dict(color=colors[color_idx % len(colors)], width=1.5),
                    hovertemplate="날짜: %{x}<br>상대 수익: %{y:.2f}%<extra></extra>"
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
            st.plotly_chart(fig_cmp, use_container_width=True)
        else:
            st.warning("성공한 백테스트 결과가 없습니다.")

    # ── Tab 4: Drill-down ────────────────────────────────────────────────────
    with tab_detail:
        st.subheader(":material/search: 개별 조합 상세 분석")

        if not success_df.empty:
            d_col1, d_col2, d_col3 = st.columns(3)
            drill_strat = d_col1.selectbox("전략", success_df["전략"].unique(), key="drill_strat")
            drill_stock = d_col2.selectbox("종목", success_df[success_df["전략"] == drill_strat]["종목"].unique(), key="drill_stock")
            drill_scenario = d_col3.selectbox(
                "시나리오",
                success_df[(success_df["전략"] == drill_strat) & (success_df["종목"] == drill_stock)]["시나리오"].unique(),
                key="drill_scenario"
            )

            drill_target = next(
                (r for r in results
                 if r["strategy_name"] == drill_strat
                 and r["stock_name"] == drill_stock
                 and r["scenario_name"] == drill_scenario),
                None
            )

            if drill_target and drill_target["status"] == "Success":
                with st.container(border=True):
                    st.markdown(f"#### {drill_strat} + {drill_stock} + {drill_scenario}")

                    tab_chart_, tab_trades_, tab_metrics_ = st.tabs(["📊 차트 분석", "📜 거래 내역", "📉 상세 지표"])

                    with tab_chart_:
                        fig_main = build_strategy_chart(drill_target["df_plot"], drill_target["full_res"], drill_target["stock_name"])
                        st.plotly_chart(fig_main, use_container_width=True)
                        fig_pnl = build_pnl_chart(drill_target["portfolio_value"], initial_cash)
                        st.plotly_chart(fig_pnl, use_container_width=True)

                    with tab_trades_:
                        trades = drill_target["trades"]
                        if trades is not None and not trades.empty:
                            st.dataframe(trades, use_container_width=True)
                        else:
                            st.info("거래 내역이 없습니다.")

                    with tab_metrics_:
                        m = drill_target["metrics"]
                        cols = st.columns(4)
                        cols[0].metric("총 수익률", f"{m.get('total_return_pct', 0):.2f}%")
                        cols[1].metric("MDD", f"{m.get('mdd_pct', 0):.2f}%")
                        cols[2].metric("승률", f"{m.get('win_rate', 0):.1f}%")
                        cols[3].metric("샤프 지수", f"{m.get('sharpe_ratio', 0):.2f}")

                        st.markdown("---")
                        dist_col, step_col = st.columns(2)
                        with dist_col:
                            fig_dist = build_return_dist_chart(drill_target["full_res"].get("trade_returns", []))
                            st.plotly_chart(fig_dist, use_container_width=True)
                        with step_col:
                            fig_step = build_trade_step_chart(drill_target["trades"], initial_cash)
                            st.plotly_chart(fig_step, use_container_width=True)
            elif drill_target:
                st.error(f"분석 실패: {drill_target['status']}")
        else:
            st.warning("성공한 백테스트 결과가 없습니다.")
