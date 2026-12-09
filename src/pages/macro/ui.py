"""
Macro & Market Outlook page.
Extracted from src/ui/dashboard.py: render_macro_page() + render_macro_sidebar().
"""

import streamlit as st
import pandas as pd

from src.widgets.charts import create_dual_axis_chart
from src.data_pipeline.loader import load_macro_data, get_macro_col
from src.pages.settings.ui import load_macro_settings
from src.shared.constants.stocks import MAJOR_KOSPI_STOCKS
from src.widgets.ai_chat.content_blocks import ContentBlock, ContentPage
from src.widgets.ai_chat.section import render_chat_page
from src.widgets.ai_chat.data_interpreter import interpret_macro


AI_QUICK_PROMPTS = {
    "1. 시나리오 및 매크로 영향": [
        {"label": "시나리오 확률 분석", "prompt": "현재 장단기 금리차와 달러 인덱스(DXY)의 추세를 고려할 때, 다음 한 주간 발생 가능한 상승/하락/보합 시나리오별 확률을 도출하고 각 시나리오를 촉발할 핵심 매크로 트리거를 요약해줘."},
        {"label": "매크로 충격 테스트", "prompt": "만약 미 연준(Fed)이 예상보다 매파적인 발언을 내놓을 경우, 과거 유사 시나리오 데이터를 바탕으로 **KOSPI 100 지수의 예상 낙폭(Expected Delta)**과 변동성 확대 가능성을 진단해줘."},
        {"label": "환율-수급 인과 분석", "prompt": "원/달러 환율의 급격한 변동이 외국인 수급에 미치는 인과 관계를 분석하고, 현재 환율 수준에서 **외국인이 이탈할 임계점(Threshold)**이 어디인지 정량적으로 추정해줘."}
    ],
    "2. 리스크 및 변동성 관리": [
        {"label": "변동성 클러스터링 징후", "prompt": "VKOSPI 지수와 ATR 지표를 분석했을 때, 현재 시장이 **변동성 클러스터링(고변동성 지속 구간)**에 진입했는지 여부와 향후 5거래일 내 대규모 가격 충격 발생 가능성을 알려줘."},
        {"label": "테일 리스크 탐지", "prompt": "정량적 지표가 놓치기 쉬운 뉴스/공시 상의 비정형 리스크를 LLM으로 종합 분석하여, 현재 시장이 간과하고 있는 '블랙 스완' 혹은 테일 리스크(Tail Risk) 후보를 3가지 꼽아줘."},
        {"label": "숏(Short) 시그널 포착", "prompt": "KOSPI 100 종목 중 기술적으로 RSI 과매수 상태이면서, 동시에 LLM 기반 펀더멘탈 리스크 점수가 급등하여 숏 포지션 진입이 유리한 종목을 선별해줘."}
    ],
    "3. 섹터 및 수급 흐름": [
        {"label": "섹터 로테이션 지도", "prompt": "10개 주요 섹터별로 거래량 증가율과 모멘텀(ADX, MACD) 강도를 비교하여, 현재 스마트 머니가 유입되고 있는 주도 섹터와 소외되고 있는 섹터를 맵핑해줘."},
        {"label": "수급 주체별 매집 분석", "prompt": "최근 2주간 기관과 외국인이 동시에 매집 중인(쌍끌이 매수) 섹터를 찾고, 해당 종목들의 평균 매수 단가 대비 현재가 위치를 바탕으로 추가 상승 여력을 분석해줘."},
        {"label": "섹터 내 상대 강도(RS)", "prompt": "특정 섹터(예: 반도체) 내에서 지수 수익률 대비 초과 성과를 내고 있는 종목을 선정하고, 그 성과가 개별 종목의 호재 때문인지 혹은 섹터 전체의 훈풍 때문인지 인과 관계를 구분해줘."}
    ],
    "4. LLM 기반 펀더멘탈 인사이트": [
        {"label": "공시 톤(Tone) 분석", "prompt": "이번 주 발표된 KOSPI 100 기업들의 공시 보고서 텍스트를 LLM으로 전수 분석했을 때, 경영진의 미래 전망이 가장 비관적으로 변한 섹터와 그 구체적인 이유는 무엇인가요?"},
        {"label": "이벤트 카운팅 대조", "prompt": "지난 3개월간 발생한 주요 거시 이벤트(대선, 유가 급등 등)의 발생 빈도와 지수 변동성을 대조하여, 어떤 종류의 뉴스가 시장 가격에 가장 즉각적인 영향을 미치고 있는지 분석해줘."}
    ]
}


@st.cache_data
def _calculate_all_sector_indices():
    from src.data_pipeline.loader import load_ohlcv
    sector_data = {}
    for stock in MAJOR_KOSPI_STOCKS:
        df = load_ohlcv(stock['Code'])
        if df is not None:
            norm_price = (df['Close'] / df['Close'].iloc[0]) * 100
            sector = stock['Sector']
            if sector not in sector_data:
                sector_data[sector] = []
            sector_data[sector].append(norm_price)
    return {sector: pd.concat(series_list, axis=1).mean(axis=1) for sector, series_list in sector_data.items()}


def render_macro_sidebar(macro_mapping, sec_df_cols):
    st.sidebar.markdown("### :material/settings: 매크로 분석 설정")

    selected_label = st.sidebar.selectbox("집중 분석 매크로 지표", list(macro_mapping.keys()), key="sb_macro_label")
    target_sector = st.sidebar.selectbox("비교할 섹터/지수", sec_df_cols if len(sec_df_cols) > 0 else ["KOSPI 지수"], key="sb_macro_target")

    return selected_label, target_sector


def render_macro_page():
    # 헤더는 채팅 안내 메시지로 이동

    macro_config = load_macro_settings()
    active_inds = macro_config.get("active_indicators", [])

    if not active_inds:
        st.warning("활성화된 매크로 지표가 없습니다. [설정] 페이지에서 지표를 추가해 주세요.")
        return

    macro_mapping = {m['name']: m['id'] for m in active_inds}

    sector_indices = _calculate_all_sector_indices()
    sec_df = pd.DataFrame(sector_indices)

    for idx_name, f_name in [("KOSPI 지수", "KOSPI"), ("KOSDAQ 지수", "KOSDAQ")]:
        benchmark_df = load_macro_data(f_name)
        if benchmark_df is not None and not benchmark_df.empty:
            b_col = get_macro_col(benchmark_df)
            if b_col:
                sec_df[idx_name] = benchmark_df[b_col]

    selected_label, target_sector = render_macro_sidebar(macro_mapping, sec_df.columns)

    file_name = macro_mapping[selected_label]
    m_df = load_macro_data(file_name)

    if m_df is not None:
        m_col = get_macro_col(m_df)
        if not m_col:
            st.error("매크로 데이터의 컬럼을 확인할 수 없습니다.")
            return

        sector_indices = _calculate_all_sector_indices()
        sec_df = pd.DataFrame(sector_indices)

        for idx_name, f_name in [("KOSPI 지수", "KOSPI"), ("KOSDAQ 지수", "KOSDAQ")]:
            benchmark_df = load_macro_data(f_name)
            if benchmark_df is not None and not benchmark_df.empty:
                b_col = get_macro_col(benchmark_df)
                if b_col:
                    sec_df[idx_name] = benchmark_df[b_col]

        # 차트 생성 (채팅 안에서 렌더링)
        content_blocks = []
        if not sec_df.empty:
            combined = pd.concat([sec_df[target_sector], m_df[m_col]], axis=1).dropna()
            combined.columns = [target_sector, selected_label]
            fig_dual = create_dual_axis_chart(combined.tail(250), target_sector, selected_label, f"{target_sector} Performance vs {selected_label}")
            content_blocks.append(ContentBlock(
                kind="plotly",
                data=fig_dual.to_dict(),
                title=f"📊 {target_sector} vs {selected_label}",
                collapsible=True,
                expanded=True,
            ))

        # 상관관계 매트릭스 계산 (히트맵 + AI context 공용)
        corr_matrix = None
        if not sec_df.empty:
            corr_data = {}
            for m_name, m_id in macro_mapping.items():
                mdf = load_macro_data(m_id)
                if mdf is not None:
                    mc = get_macro_col(mdf)
                    if mc:
                        row = {}
                        for sec in sec_df.columns:
                            merged = pd.concat([sec_df[sec], mdf[mc]], axis=1).dropna()
                            if len(merged) > 10:
                                row[sec] = round(merged.iloc[:, 0].corr(merged.iloc[:, 1]), 3)
                            else:
                                row[sec] = None
                        corr_data[m_name] = row
            if corr_data:
                corr_matrix = pd.DataFrame(corr_data).T  # 행: 매크로, 열: 섹터

        # Correlation Heatmap → ContentBlock
        if corr_matrix is not None:
            import plotly.express as px
            fig_hm = px.imshow(
                corr_matrix,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                aspect="auto",
                zmin=-1, zmax=1,
                labels=dict(x="섹터 / 지수", y="매크로 지표", color="상관계수"),
            )
            fig_hm.update_layout(
                height=max(250, 45 * len(corr_matrix)),
                template="plotly_white",
                margin=dict(l=10, r=10, t=10, b=10),
            )
            content_blocks.append(ContentBlock(
                kind="plotly",
                data=fig_hm.to_dict(),
                title="🗺️ 상관관계 히트맵",
                collapsible=True,
                expanded=False,
            ))

        # ── AI 분석 섹션 ──────────────────────────────────────────
        m_df_clean = m_df[m_col].dropna()
        if len(m_df_clean) < 2:
            st.warning("분석을 위한 데이터가 충분하지 않습니다.")
            return

        recent_val = m_df_clean.iloc[-1]
        is_monthly = "Unemployment" in selected_label
        compare_idx = -2 if is_monthly else (-22 if len(m_df_clean) > 22 else 0)
        prev_val = m_df_clean.iloc[compare_idx]
        m_change = ((recent_val / prev_val) - 1) * 100
        period_desc = "약 1개월" if is_monthly else "최근 약 1개월(22거래일)"
        trend_desc = "상승세" if m_change > 0 else "하락세"

        macro_tip = ""
        if "USD/KRW" in selected_label:
            if m_change > 1:
                macro_tip = "\n\n⚠️ **환율 급등**: 원화 약세로 인해 외국인 이탈 가능성이 높아지며, 수출주 유불리를 점검해야 합니다."
            elif m_change < -1:
                macro_tip = "\n\n✅ **환율 안정**: 원화 강세 기조로 외국인 수급 개선 및 내수주/항공주 등에 우호적인 환경입니다."

        corr_val = sec_df[target_sector].corr(m_df[m_col]) if target_sector in sec_df.columns else 0
        initial_comment = interpret_macro(
            selected_label=selected_label,
            recent_val=recent_val,
            m_change=m_change,
            trend_desc=trend_desc,
            target_sector=target_sector,
            corr_val=corr_val,
            period_desc=period_desc,
            corr_matrix=corr_matrix,
        )

        def _build_macro_context():
            corr_context = ""
            if corr_matrix is not None:
                if selected_label in corr_matrix.index:
                    row = corr_matrix.loc[selected_label].dropna()
                    top_pos = row.sort_values(ascending=False).head(3)
                    top_neg = row.sort_values(ascending=True).head(3)
                    corr_context = f"\n- [{selected_label}] 섹터별 상관계수 (양의 상관 Top3): {', '.join(f'{k}({v:+.3f})' for k, v in top_pos.items())}"
                    corr_context += f"\n- [{selected_label}] 섹터별 상관계수 (음의 상관 Top3): {', '.join(f'{k}({v:+.3f})' for k, v in top_neg.items())}"
                corr_context += f"\n- 전체 상관계수 매트릭스 (매크로 지표 × 섹터):\n{corr_matrix.to_string()}"
            return f"""
- 분석 지표: {selected_label}
- 최근 영업일 변화율: {m_change:.2f}% ({trend_desc})
- 현재가: {recent_val:,.2f}
- 상관관계 분석 섹터: {target_sector}
- 상관관계 계수: {sec_df[target_sector].corr(m_df[m_col]) if target_sector in sec_df.columns else 'N/A'}
- 팁: {macro_tip}{corr_context}
"""

        # ── 채팅 = 메인 UI (차트 + 히트맵이 채팅 안으로) ──
        page_content = ContentPage(
            blocks=content_blocks,
            summary=initial_comment,
        )
        render_chat_page(
            page_key="macro",
            page_label="매크로",
            agent_name="MacroAnalyst",
            agent_role="거시 경제 및 시장 분석",
            build_context=_build_macro_context,
            page_content=page_content,
            quick_prompts=AI_QUICK_PROMPTS,
        )
    else:
        st.error("매크로 데이터를 불러올 수 없습니다.")
