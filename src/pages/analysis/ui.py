"""
Stock Analysis page.
Extracted from src/ui/dashboard.py: render_analysis_page() + render_analysis_sidebar().
"""

import streamlit as st
import pandas as pd
from src.widgets.charts import create_ohlcv_chart
from src.shared.constants.stocks import MAJOR_KOSPI_STOCKS
from src.widgets.ai_chat.content_blocks import ContentBlock, ContentPage
from src.widgets.ai_chat.section import render_chat_page
from src.widgets.ai_chat.data_interpreter import interpret_analysis
from src.shared.constants.indicators import INDICATOR_METADATA
from src.data_pipeline.loader import (
    load_ohlcv, load_investor_data, load_indicator_config, save_indicator_config
)


@st.dialog("수급 데이터 없음")
def _synthetic_investor_dialog(ticker: str, start_date, end_date, stock_name: str):
    """수급 데이터가 없을 때 가상 데이터 생성 여부를 사용자에게 확인."""
    st.warning(
        f"**{stock_name}**의 수급(투자자) 데이터가 없습니다.\n\n"
        f"조회 기간: {start_date} ~ {end_date}"
    )
    st.write("가상 데이터를 생성해 표시하겠습니까?")
    st.caption("⚠️ 가상 데이터는 실제 수급 흐름과 무관하며, 차트 레이아웃 확인 용도입니다.")

    col_yes, col_no = st.columns(2)
    if col_yes.button("생성하기", type="primary", use_container_width=True):
        from src.data_pipeline.investor_collector import generate_synthetic_investor_data
        inv_df = generate_synthetic_investor_data(ticker, str(start_date), str(end_date))
        if inv_df is not None:
            st.session_state[f"synthetic_inv_{ticker}"] = inv_df
            st.session_state[f"synthetic_inv_confirmed_{ticker}"] = True
        st.rerun()
    if col_no.button("닫기", use_container_width=True):
        st.session_state[f"synthetic_inv_confirmed_{ticker}"] = False
        st.rerun()


def _calculate_dynamic_indicators(df, config):
    if df is None or df.empty or not config:
        return df
    try:
        from src.analysis.indicators import calculate_indicators
        return calculate_indicators(df, config)
    except Exception as e:
        st.error(f"지표 계산 오류: {e}")
        return df


def render_analysis_sidebar():
    st.sidebar.markdown("### :material/search: 종목 선택")
    symbols = [f"{s['Name']} ({s['Code']})" for s in MAJOR_KOSPI_STOCKS]
    if 'current_stock_label' not in st.session_state:
        st.session_state.current_stock_label = symbols[0]
    selected_stock_label = st.sidebar.selectbox(
        "분석 종목 선택",
        options=symbols,
        index=symbols.index(st.session_state.current_stock_label),
        key="analysis_stock_select"
    )
    if selected_stock_label != st.session_state.current_stock_label:
        st.session_state.current_stock_label = selected_stock_label
        st.session_state.current_ticker = selected_stock_label.split('(')[1].replace(')', '')
        st.rerun()
    elif 'current_ticker' not in st.session_state:
        st.session_state.current_ticker = st.session_state.current_stock_label.split('(')[1].replace(')', '')

    st.sidebar.markdown("### :material/settings: 지표 설정")

    config = st.session_state.indicator_config
    overlay_inds = [ind for ind in config if INDICATOR_METADATA.get(ind['type'], {}).get('type', 'subplot') == 'overlay']
    subplot_inds = [ind for ind in config if INDICATOR_METADATA.get(ind['type'], {}).get('type', 'subplot') == 'subplot']

    investor_metrics_list = ["Net_Buy_Qty", "Net_Buy_Amt", "Vol", "Buy_Qty", "Sell_Qty"]
    investor_metric_labels = {
        "Net_Buy_Qty": "수급: 순매수량",
        "Net_Buy_Amt": "수급: 순매수대금",
        "Vol": "수급: 거래량",
        "Buy_Qty": "수급: 매수량",
        "Sell_Qty": "수급: 매도량"
    }

    sel_ov = st.sidebar.multiselect(
        "차트 겹침 지표 (Overlay)",
        options=[ind['id'] for ind in overlay_inds],
        format_func=lambda x: next(ind['name'] for ind in overlay_inds if ind['id'] == x),
        default=[ind['id'] for ind in overlay_inds if st.session_state.indicator_visibility.get(ind['id'], False)],
        key="sb_sel_ov"
    )

    sub_options = [ind['id'] for ind in subplot_inds] + investor_metrics_list

    def format_sub(x):
        if x in investor_metric_labels: return investor_metric_labels[x]
        ind = next(i for i in subplot_inds if i['id'] == x)
        return ind['name']

    default_sub = [ind['id'] for ind in subplot_inds if st.session_state.indicator_visibility.get(ind['id'], False)]
    if 'active_investor_metrics' in st.session_state:
        for m in st.session_state.active_investor_metrics:
            if m in sub_options: default_sub.append(m)

    sel_sub = st.sidebar.multiselect(
        "하단 보조 지표 (Subplot)",
        options=sub_options,
        format_func=format_sub,
        default=default_sub,
        key="sb_sel_sub"
    )

    selected_investor_metrics = [m for m in sel_sub if m in investor_metrics_list]
    st.session_state.active_investor_metrics = selected_investor_metrics
    for ind in config:
        ind_id = ind['id']
        st.session_state.indicator_visibility[ind_id] = (ind_id in sel_ov) or (ind_id in sel_sub)

    return sel_ov, sel_sub


def render_analysis_page():
    ticker = st.session_state.get("current_ticker", "005930")
    start_date = st.session_state.get("start_date")
    end_date = st.session_state.get("end_date")
    selected_name = st.session_state.get("current_stock_label", "삼성전자").split(" (")[0]

    sel_ov, sel_sub = render_analysis_sidebar()

    # 액션 바 또는 슬래시 명령에서 트리거
    if st.session_state.pop("analysis_run_analysis", False):
        from src.pages.settings.ui import save_chart_settings
        save_chart_settings()
        st.session_state.analysis_executed = True

    df = load_ohlcv(ticker)
    settings = {
        "log_scale": getattr(st.session_state, 'log_scale', False),
        "remove_nan": getattr(st.session_state, 'remove_nan', True),
        "hide_empty_dates": getattr(st.session_state, 'hide_empty_dates', True),
        "indicator_visibility": st.session_state.indicator_visibility,
        "indicator_config": st.session_state.indicator_config,
    }

    if "analysis_executed" not in st.session_state:
        # 활성 지표 목록
        active_inds = [ind["name"] for ind in settings["indicator_config"]
                       if settings["indicator_visibility"].get(ind["id"], False)]
        ind_text = ", ".join(active_inds) if active_inds else "없음"
        period_text = f"{start_date} – {end_date}" if start_date and end_date else "미설정"
        action_context = (
            f"**{selected_name}** ({ticker})에 대해 "
            f"**{ind_text}** 지표로 기술적 분석을 실행하려고 합니다.\n\n"
            f"분석 기간: `{period_text}`"
        )
        render_chat_page(
            page_key="analysis",
            page_label="주가 분석",
            agent_name="StockAnalyst",
            agent_role="기술적 분석 및 투자자 수급 해석",
            build_context=lambda: f"종목: {selected_name} ({ticker}), 분석 미실행 상태",
            page_content=ContentPage(),
            quick_prompts={},
            actions=[{"label": "분석 실행", "icon": "play_arrow", "key": "run_analysis", "type": "primary", "context": action_context}],
        )
        return

    if df is not None and start_date is not None:
        inv_df = load_investor_data(ticker)

        # 가상 수급 데이터 (사용자 확인 후 생성된 경우)
        if inv_df is None and st.session_state.get(f"synthetic_inv_confirmed_{ticker}"):
            inv_df = st.session_state.get(f"synthetic_inv_{ticker}")

        # 지표는 전체 이력으로 계산한 뒤 기간을 자른다 (시작 구간 지표가 잘린 데이터로 계산되지 않도록)
        df_plot = _calculate_dynamic_indicators(df.loc[:end_date], settings["indicator_config"])
        df_plot = df_plot.loc[start_date:end_date]
        if settings["remove_nan"]:
            df_plot = df_plot[(df_plot['Close'] > 0) & (df_plot['Volume'] > 0)]
            df_plot = df_plot.dropna()

        current_inv_df = None
        is_synthetic = False
        if inv_df is not None:
            current_inv_df = inv_df.loc[df_plot.index.min():df_plot.index.max()]
            is_synthetic = st.session_state.get(f"synthetic_inv_confirmed_{ticker}", False) and load_investor_data(ticker) is None

        # 차트 생성 (채팅 안에서 렌더링)
        fig_ohlcv = create_ohlcv_chart(
            df_plot,
            f"{selected_name} {start_date} ~ {end_date}",
            use_log_scale=settings["log_scale"],
            indicator_visibility=settings["indicator_visibility"],
            indicator_config=settings["indicator_config"],
            investor_df=current_inv_df,
            active_subplots=sel_sub,
            hide_empty_dates=settings["hide_empty_dates"]
        )

        # ── AI 분석 섹션 ──────────────────────────────────────
        last_close = df_plot["Close"].iloc[-1] if not df_plot.empty else 0
        first_close = df_plot["Close"].iloc[0] if not df_plot.empty else 1
        period_return = ((last_close / first_close) - 1) * 100 if first_close else 0

        # 활성 지표 최근값 수집
        active_indicators = []
        for ind in settings["indicator_config"]:
            if settings["indicator_visibility"].get(ind["id"], False):
                for col in df_plot.columns:
                    if ind["id"] in col or ind.get("name", "") in col:
                        val = df_plot[col].dropna().iloc[-1] if not df_plot[col].dropna().empty else None
                        if val is not None:
                            active_indicators.append(f"{col}: {val:.2f}")

        # 투자자 수급 요약
        inv_summary = "수급 데이터 없음"
        if current_inv_df is not None and not current_inv_df.empty:
            inv_parts = []
            for col in ["Net_Buy_Qty", "Net_Buy_Amt"]:
                if col in current_inv_df.columns:
                    total = current_inv_df[col].sum()
                    inv_parts.append(f"{col}: {total:,.0f}")
            inv_summary = ", ".join(inv_parts) if inv_parts else "수급 데이터 있음"

        initial_comment = interpret_analysis(
            stock_name=selected_name,
            ticker=ticker,
            start_date=start_date,
            end_date=end_date,
            period_return=period_return,
            last_close=last_close,
            first_close=first_close,
            data_points=len(df_plot),
            active_indicators=active_indicators,
            inv_summary=inv_summary,
            df_plot=df_plot,
        )

        def _build_analysis_context():
            return f"""
- 종목: {selected_name} ({ticker})
- 분석 기간: {start_date} ~ {end_date}
- 현재가: {last_close:,.0f}원
- 기간 수익률: {period_return:+.2f}%
- 활성 기술적 지표: {', '.join(active_indicators) if active_indicators else '없음'}
- 투자자 수급 요약: {inv_summary}
- 데이터 포인트 수: {len(df_plot)}일
"""

        analysis_prompts = {
            "1. 기술적 분석": [
                {"label": "추세 진단", "prompt": "현재 종목의 가격 추세(상승/하락/횡보)를 기술적 지표를 바탕으로 진단하고, 향후 5~10거래일 예상 방향성을 분석해줘."},
                {"label": "지지/저항선 분석", "prompt": "현재 차트에서 주요 지지선과 저항선을 식별하고, 돌파 또는 이탈 시 예상되는 가격 목표를 제시해줘."},
                {"label": "매매 시그널 해석", "prompt": "현재 활성화된 기술적 지표들이 보내는 매수/매도 시그널을 종합 분석하고, 지금 진입/청산이 적절한지 판단해줘."},
            ],
            "2. 수급 분석": [
                {"label": "주체별 동향", "prompt": "외국인/기관/개인 투자자의 최근 수급 동향을 분석하고, 주도 세력과 향후 수급 전망을 알려줘."},
                {"label": "수급-가격 괴리", "prompt": "가격 움직임과 투자자 수급 흐름 사이에 괴리가 있는지 분석하고, 있다면 어떤 의미인지 해석해줘."},
            ],
        }

        # ── 콘텐츠 블록 (채팅 안에서 접을 수 있는 차트) ──
        content_blocks = [
            ContentBlock(
                kind="plotly",
                data=fig_ohlcv.to_dict(),
                title=f"📊 {selected_name} 차트 ({start_date} ~ {end_date})",
                comment=f"기간 수익률: {period_return:+.2f}% | 현재가: {last_close:,.0f}원",
                collapsible=True,
                expanded=True,
            ),
        ]

        # 가상 수급 데이터 알림
        if is_synthetic:
            content_blocks.append(ContentBlock(
                kind="markdown",
                data="⚠️ 가상 수급 데이터가 표시되고 있습니다 (실제 데이터 아님)",
            ))

        page_content = ContentPage(
            blocks=content_blocks,
            summary=initial_comment,
        )
        render_chat_page(
            page_key="analysis",
            page_label="주가 분석",
            agent_name="StockAnalyst",
            agent_role="기술적 분석 및 투자자 수급 해석",
            build_context=_build_analysis_context,
            page_content=page_content,
            quick_prompts=analysis_prompts,
            actions=[{"label": "분석 재실행", "icon": "refresh", "key": "run_analysis", "type": "secondary"}],
        )
    else:
        st.error("데이터를 불러올 수 없습니다.")
