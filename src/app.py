"""
Application entry point.
Replaces src/ui/dashboard.py: session init, navigation, and page routing.
"""

import sys
from pathlib import Path
import os

# Ensure project root is in sys.path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))

import streamlit as st
import datetime
from dotenv import load_dotenv
load_dotenv()

_ASSET_DIR = Path(__file__).parent / "shared" / "assets"

from src.pages.settings.ui import load_chart_settings, load_ai_config
from src.pages.analysis.ui import render_analysis_page
from src.pages.screener.ui import render_screener_page
from src.pages.comparison.ui import render_comparison_page
from src.pages.macro.ui import render_macro_page
from src.pages.overview.ui import render_overview_page
from src.pages.settings.ui import render_settings_page
from src.pages.strategy_builder.ui import render_strategy_page
from src.pages.strategy_comparison.ui import render_strategy_comparison
from src.pages.robustness.ui import render_robustness_page
from src.widgets.date_picker import render_date_range_picker
from src.shared.constants.stocks import MAJOR_KOSPI_STOCKS
from src.data_pipeline.loader import load_indicator_config, load_ohlcv
from src.shared.styles import build_css


st.set_page_config(
    page_title="KOSPI Strategy Lab",
    page_icon=str(_ASSET_DIR / "logo_icon.svg"),
    layout="wide",
    menu_items={
        "About": (
            "### KOSPI Strategy Lab\n"
            "채팅형 전략 수립 · 백테스트 도구.  \n"
            "KOSPI 주요 종목의 OHLCV · 투자자 수급 · 매크로 데이터를 통합 분석하고, "
            "전략 수립 · 백테스트 · 비교까지 한 곳에서 수행합니다."
        ),
    },
)
st.markdown(build_css(), unsafe_allow_html=True)
st.logo(
    str(_ASSET_DIR / "logo.svg"),
    icon_image=str(_ASSET_DIR / "logo_icon_empty.svg"),
)


def init_session_state():
    if 'active_page' not in st.session_state:
        st.session_state.active_page = "Market Screener"

    if 'chart_settings_loaded' not in st.session_state:
        persisted = load_chart_settings()
        st.session_state.log_scale = persisted.get('log_scale', False)
        st.session_state.remove_nan = persisted.get('remove_nan', True)
        st.session_state.hide_empty_dates = persisted.get('hide_empty_dates', True)
        st.session_state.active_investor_metrics = persisted.get('active_investor_metrics', ["Net_Buy_Qty"])
        st.session_state.price_format = persisted.get('price_format', {
            "unit": "원", "use_separator": True, "decimal_places": 0
        })
        st.session_state.ratio_format = persisted.get('ratio_format', {
            "decimal_places": 2, "show_pct_symbol": True
        })
        config = load_indicator_config()
        base_visibility = {ind['id']: False for ind in config}
        base_visibility.update(persisted.get('indicator_visibility', {}))
        st.session_state.indicator_visibility = base_visibility
        st.session_state.chart_settings_loaded = True

    if 'indicator_config' not in st.session_state:
        st.session_state.indicator_config = load_indicator_config()

    if 'ai_config' not in st.session_state:
        st.session_state.ai_config = load_ai_config()

    if 'current_ticker' not in st.session_state:
        st.session_state.current_ticker = MAJOR_KOSPI_STOCKS[0]['Code']

    if 'current_stock_label' not in st.session_state:
        s = MAJOR_KOSPI_STOCKS[0]
        st.session_state.current_stock_label = f"{s['Name']} ({s['Code']})"


def main():
    init_session_state()

    menu_items = {
        "🔍 마켓 스크리너": "Market Screener",
        "📉 주가 분석": "Stock Analysis",
        "⚖️ 종목 비교": "Comparative Analysis",
        "📐 전략 수립": "Strategy Builder",
        "⚔️ 전략 비교 분석": "Strategy Comparison",
        "강건성 보고서": "Robustness Report",
        "🌐 매크로 분석": "Macro & Market",
        "📊 데이터 현황": "Data Overview",
        "⚙️ 설정": "Settings"
    }

    st.sidebar.markdown("### :material/menu: 메뉴 선택")

    menu_options = list(menu_items.keys())
    current_label = next((l for l, p in menu_items.items() if p == st.session_state.active_page), menu_options[0])
    selected_label = st.sidebar.selectbox(
        "페이지를 이동하려면 선택하세요",
        options=menu_options,
        index=menu_options.index(current_label),
        label_visibility="collapsed"
    )

    if menu_items[selected_label] != st.session_state.active_page:
        st.session_state.active_page = menu_items[selected_label]
        st.rerun()

    st.sidebar.divider()
    st.sidebar.markdown("### :material/filter_list: 공통 설정")

    df_for_dates = load_ohlcv(st.session_state.current_ticker)
    if df_for_dates is not None and not df_for_dates.empty:
        min_date = df_for_dates.index.min().date()
        max_date = df_for_dates.index.max().date()
    else:
        max_date = datetime.date.today()
        min_date = max_date - datetime.timedelta(days=365*3)

    start_date, end_date = render_date_range_picker(min_date, max_date, "sb_date")
    st.session_state.start_date = start_date
    st.session_state.end_date = end_date

    st.sidebar.divider()

    # ── 페이지 라우팅 (단순 — 각 페이지가 자체적으로 채팅 UI 포함) ──
    page = st.session_state.active_page
    if page == "Stock Analysis":
        render_analysis_page()
    elif page == "Market Screener":
        render_screener_page()
    elif page == "Strategy Builder":
        render_strategy_page()
    elif page == "Comparative Analysis":
        render_comparison_page()
    elif page == "Strategy Comparison":
        render_strategy_comparison()
    elif page == "Robustness Report":
        render_robustness_page()
    elif page == "Macro & Market":
        render_macro_page()
    elif page == "Data Overview":
        render_overview_page()
    elif page == "Settings":
        render_settings_page()


if __name__ == "__main__":
    main()
