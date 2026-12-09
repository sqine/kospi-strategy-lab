"""
Comparative Analysis page.
Extracted from src/ui/dashboard.py: render_comparison_page() + render_comparison_sidebar().
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import glob
import plotly.graph_objects as go

from src.widgets.charts import create_comparison_chart
from src.shared.constants.stocks import MAJOR_KOSPI_STOCKS
from src.widgets.ai_chat.content_blocks import ContentBlock, ContentPage
from src.widgets.ai_chat.section import render_chat_page
from src.widgets.ai_chat.data_interpreter import interpret_comparison
from src.shared.constants.colors import ACCENT_BLUE
from src.data_pipeline.loader import load_ohlcv


def render_comparison_sidebar(combined_options):
    st.sidebar.markdown("### :material/settings: 비교 분석 설정")

    selected_items = st.sidebar.multiselect(
        "분석 대상 선택 (종목 및 섹터)",
        combined_options,
        default=["삼성전자", "SK하이닉스"],
        key="sb_comp_items"
    )

    st.sidebar.divider()
    st.sidebar.markdown("#### :material/analytics: 상관관계 분석 설정")

    base_item = st.sidebar.selectbox("기준 종목 (A_t)", selected_items if selected_items else ["삼성전자"], key="sb_ccf_base")
    comp_options = [item for item in selected_items if item != base_item]
    compare_with = st.sidebar.selectbox("비교 종목 (B_t-k)", comp_options if comp_options else ["SK하이닉스"], key="sb_ccf_compare")

    metric_type = st.sidebar.selectbox("분석 지표", [
        "로그 수익률 (Log Return)",
        "퍼센트 변화율 (Pct Change)",
        "볼린저 밴드 위치 (BB Location)"
    ], key="sb_ccf_metric")

    return selected_items, base_item, compare_with, metric_type


def render_comparison_page():
    sector_files = glob.glob("data/sectors/*.parquet")
    sector_names = [os.path.basename(f).replace(".parquet", "").replace("_", "/") for f in sector_files]

    stock_options = [s['Name'] for s in MAJOR_KOSPI_STOCKS]
    combined_options = stock_options + [f"[Sector] {s}" for s in sector_names]

    selected_items, base_item, compare_with, metric_type = render_comparison_sidebar(combined_options)

    # 액션 바에서 트리거
    if st.session_state.pop("comparison_run_comparison", False):
        st.session_state.comparison_executed = True

    if "comparison_executed" not in st.session_state:
        start_date = st.session_state.get("start_date")
        end_date = st.session_state.get("end_date")
        items_text = ", ".join(selected_items) if selected_items else "없음"
        period_text = f"{start_date} – {end_date}" if start_date and end_date else "미설정"
        action_context = (
            f"**{items_text}** 종목에 대해 비교 분석을 실행하려고 합니다.\n\n"
            f"분석 기간: `{period_text}`\n\n"
            f"기준 종목: **{base_item}** → 비교 종목: **{compare_with}** ({metric_type})"
        )
        render_chat_page(
            page_key="comparison",
            page_label="종목 비교",
            agent_name="ComparisonAnalyst",
            agent_role="종목 비교 및 상관관계 분석",
            build_context=lambda: f"비교 대상: {', '.join(selected_items)}, 분석 미실행 상태",
            page_content=ContentPage(),
            quick_prompts={},
            actions=[{"label": "비교 실행", "icon": "compare_arrows", "key": "run_comparison", "type": "primary", "context": action_context}],
        )
        return

    raw_compare_df = pd.DataFrame()
    for item in selected_items:
        if item.startswith("[Sector] "):
            s_name = item.replace("[Sector] ", "").replace("/", "_")
            path = f"data/sectors/{s_name}.parquet"
            if os.path.exists(path):
                sdf = pd.read_parquet(path)
                raw_compare_df[item] = sdf['Close']
        else:
            code = next(s['Code'] for s in MAJOR_KOSPI_STOCKS if s['Name'] == item)
            df = load_ohlcv(code)
            if df is not None: raw_compare_df[item] = df['Close']

    if not raw_compare_df.empty:
        raw_compare_df = raw_compare_df.sort_index()

        start_date = st.session_state.get("start_date")
        end_date = st.session_state.get("end_date")

        compare_df = raw_compare_df.loc[str(start_date):str(end_date)].ffill()

        if compare_df.empty:
            st.warning("선택한 기간에 데이터가 없습니다.")
            return

        norm_df = (compare_df / compare_df.iloc[0]) * 100
        fig_comp = create_comparison_chart(norm_df)

        # 상관관계 분석
        content_blocks = [
            ContentBlock(
                kind="plotly",
                data=fig_comp.to_dict(),
                title="📊 상대 수익률 비교 (Base=100)",
                collapsible=True,
                expanded=True,
            ),
        ]

        if len(selected_items) > 1:
            proc_df = pd.DataFrame(index=compare_df.index)
            for item in [base_item, compare_with]:
                series = compare_df[item]
                if metric_type == "로그 수익률 (Log Return)":
                    proc_df[item] = np.log(series / series.shift(1))
                elif metric_type == "퍼센트 변화율 (Pct Change)":
                    proc_df[item] = series.pct_change()
                elif metric_type == "볼린저 밴드 위치 (BB Location)":
                    ma = series.rolling(20).mean()
                    std = series.rolling(20).std()
                    proc_df[item] = (series - (ma - 2 * std)) / (4 * std)

            proc_df = proc_df.dropna()

            if len(proc_df) < 10:
                st.error("분석에 필요한 충분한 데이터(최소 10영업일)가 없습니다.")
            else:
                lags = list(range(21))
                corrs = [proc_df[base_item].corr(proc_df[compare_with].shift(k)) for k in lags]

                fig_ccf = go.Figure(go.Bar(x=lags, y=corrs, marker_color=ACCENT_BLUE))
                fig_ccf.update_layout(
                    title=f"{compare_with} → {base_item} (선행성 분석)",
                    height=400,
                    xaxis_title="Lag (k일 전)",
                    yaxis_title="Correlation",
                    yaxis_range=[-1, 1],
                    template="plotly_white"
                )

                abs_corrs = [abs(c) if pd.notnull(c) else 0 for c in corrs]
                best_lag = np.argmax(abs_corrs)

                # CCF 차트를 ContentBlock으로 추가
                content_blocks.append(ContentBlock(
                    kind="plotly",
                    data=fig_ccf.to_dict(),
                    title=f"📊 상호 상관관계 ({compare_with} → {base_item})",
                    comment=f"최적 Lag: {best_lag}일 | 최대 상관계수: {corrs[best_lag]:.3f}",
                    collapsible=True,
                    expanded=False,
                ))

                # 메트릭 블록
                content_blocks.append(ContentBlock(
                    kind="metrics",
                    data=[
                        {"label": "최적 Lag", "value": f"{best_lag}일"},
                        {"label": "최대 상관 계수", "value": f"{corrs[best_lag]:.3f}"},
                        {"label": "데이터 수", "value": f"{len(proc_df)}일"},
                    ],
                ))

                # ── AI 분석 섹션 ──────────────────────────────────
                returns_summary = {}
                for item in selected_items:
                    if item in norm_df.columns:
                        ret = norm_df[item].iloc[-1] - 100
                        returns_summary[item] = f"{ret:+.2f}%"

                initial_comment = interpret_comparison(
                    selected_items=selected_items,
                    returns_summary=returns_summary,
                    base_item=base_item,
                    compare_with=compare_with,
                    best_lag=best_lag,
                    max_corr=corrs[best_lag],
                    metric_type=metric_type,
                    start_date=start_date,
                    end_date=end_date,
                )

                def _build_comp_context():
                    return f"""
- 비교 대상: {', '.join(selected_items)}
- 분석 기간: {start_date} ~ {end_date}
- 기간 수익률: {', '.join(f'{k}: {v}' for k, v in returns_summary.items())}
- 기준 종목(A): {base_item}, 비교 종목(B): {compare_with}
- 분석 메트릭: {metric_type}
- 최적 Lag: {best_lag}일
- 최대 상관계수: {corrs[best_lag]:.3f}
- Lag별 상관계수: {', '.join(f'lag{i}={c:.3f}' for i, c in enumerate(corrs[:6]))}
"""

                comp_prompts = {
                    "1. 비교 분석": [
                        {"label": "선행/후행 관계 해석", "prompt": "현재 상관관계 분석 결과를 바탕으로, 두 종목/섹터 간의 선행-후행 관계를 해석하고 이를 활용한 매매 전략을 제안해줘."},
                        {"label": "페어 트레이딩 기회", "prompt": "비교 대상 간의 가격 괴리와 상관관계를 분석하여, 페어 트레이딩(롱-숏) 진입 기회가 있는지 판단해줘."},
                        {"label": "상대가치 평가", "prompt": "비교 대상들의 상대적 수익률과 가격 움직임을 분석하고, 현재 저평가/고평가된 항목을 식별해줘."},
                    ],
                    "2. 포트폴리오": [
                        {"label": "분산 효과 분석", "prompt": "선택된 종목/섹터 간의 상관관계를 바탕으로 포트폴리오 분산 효과를 분석하고, 최적 비중을 제안해줘."},
                        {"label": "섹터 로테이션", "prompt": "비교 대상의 상대 강도와 모멘텀을 분석하여, 현재 섹터 로테이션 관점에서 유리한 포지셔닝을 알려줘."},
                    ],
                }

                # ── 채팅 = 메인 UI (모든 차트가 채팅 안으로) ──
                page_content = ContentPage(
                    blocks=content_blocks,
                    summary=initial_comment,
                )
                render_chat_page(
                    page_key="comparison",
                    page_label="종목 비교",
                    agent_name="ComparisonAnalyst",
                    agent_role="종목 비교 및 상관관계 분석",
                    build_context=_build_comp_context,
                    page_content=page_content,
                    quick_prompts=comp_prompts,
                    actions=[{"label": "비교 재실행", "icon": "refresh", "key": "run_comparison", "type": "secondary"}],
                )
        else:
            st.warning("분석을 위해 최소 2개 이상의 종목을 선택해 주세요.")
