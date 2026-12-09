import streamlit as st
import pandas as pd
import numpy as np
import os
import importlib
from dotenv import load_dotenv
load_dotenv()  # Load .env so GOOGLE_API_KEY is available for the AI agent
import src.agents.agent_manager as agent_manager
from datetime import datetime
import json
import glob
import plotly.graph_objects as go
from statsmodels.tsa.stattools import pacf
from src.ui.components import (
    create_ohlcv_chart, 
    create_sector_comparison_chart, 
    create_price_distribution_chart,
    create_comparison_chart,
    create_lagged_correlation_chart,
    create_dual_axis_chart,
    render_ai_message,
    create_investor_chart,
    render_date_range_picker,
    ACCENT_BLUE,
    ACCENT_RED
)
from src.ui.strategy_page import render_strategy_page
from src.ui.strategy_comparison import render_strategy_comparison

# 페이지 설정
st.set_page_config(page_title="Antigravity Quant Analytics", layout="wide")

# 프리미엄 스타일링
st.markdown("""
    <style>
    .main { background-color: #FFFFFF; }
    .stMetric { background-color: #F8F9FA; padding: 15px; border-radius: 12px; border: 1px solid #E9ECEF; }
    [data-testid="stSidebar"] { background-color: #F8F9FA; border-right: 1px solid #E9ECEF; }
    
    /* Premium Tab Navigation Styling */
    .nav-container {
        display: flex;
        justify-content: center;
        background-color: #F8F9FA;
        padding: 5px;
        border-radius: 15px;
        margin-bottom: 25px;
        border: 1px solid #E9ECEF;
    }
    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.3s ease;
    }

    /* Premium Sidebar Styling */
    [data-testid="stSidebar"][aria-expanded="true"] {
        background-color: #F8F9FA;
        border-right: 1px solid #E9ECEF;
        min-width: 380px !important;
        max-width: 380px !important;
    }
    [data-testid="stSidebar"][aria-expanded="false"] {
        min-width: 0 !important;
        max-width: 0 !important;
        overflow: hidden;
    }
    
    /* Responsive Columns: Stack on small screens */
    @media (max-width: 900px) {
        [data-testid="column"] {
            width: 100% !important;
            flex: 1 1 100% !important;
            min-width: 100% !important;
        }
    }
    </style>
    """, unsafe_allow_html=True)

# 주요 상수
from src.data_pipeline.loader import (
    load_indicator_config, 
    save_indicator_config, 
    MAJOR_KOSPI_STOCKS, 
    format_number, 
    format_ratio,
    load_ohlcv,
    load_macro_data,
    load_investor_data,
    get_macro_col
)

# --- Indicator Management Helpers ---
INDICATOR_CONFIG_PATH = "data/config/indicators.json"

# --- Chart Settings Persistence ---
CHART_SETTINGS_PATH = "data/config/chart_settings.json"

def load_chart_settings():
    if os.path.exists(CHART_SETTINGS_PATH):
        try:
            with open(CHART_SETTINGS_PATH, "r") as f:
                return json.load(f)
        except:
            pass
    return {
        "log_scale": False,
        "remove_nan": True,
        "hide_empty_dates": True,
        "indicator_visibility": {},
        "active_investor_metrics": ["Net_Buy_Qty"],
        # 가격/수량 형식 (Close, MA, Volume 등)
        "price_format": {
            "unit": "원",
            "use_separator": True,
            "decimal_places": 0
        },
        # 비율/표준화 형식 (RSI, Stochastic, Bollinger %B, Pct_Change 등)
        "ratio_format": {
            "decimal_places": 2,
            "show_pct_symbol": True
        }
    }

def save_chart_settings():
    settings = {
        "log_scale": getattr(st.session_state, 'log_scale', False),
        "remove_nan": getattr(st.session_state, 'remove_nan', True),
        "hide_empty_dates": getattr(st.session_state, 'hide_empty_dates', True),
        "indicator_visibility": st.session_state.get('indicator_visibility', {}),
        "active_investor_metrics": st.session_state.get('active_investor_metrics', ["Net_Buy_Qty"]),
        "price_format": st.session_state.get('price_format', {
            "unit": "원", "use_separator": True, "decimal_places": 0
        }),
        "ratio_format": st.session_state.get('ratio_format', {
            "decimal_places": 2, "show_pct_symbol": True
        })
    }
    os.makedirs(os.path.dirname(CHART_SETTINGS_PATH), exist_ok=True)
    with open(CHART_SETTINGS_PATH, "w") as f:
        json.dump(settings, f, indent=4)



INDICATOR_METADATA = {
    'MA': {'name': '이동평균선 (SMA)', 'category': 'Trend', 'type': 'overlay', 'desc': '단순 이동평균선'},
    'EMA': {'name': '지수이동평균 (EMA)', 'category': 'Trend', 'type': 'overlay', 'desc': '가중치를 둔 지수 이동평균'},
    'MACD': {'name': 'MACD', 'category': 'Trend', 'type': 'subplot', 'desc': '이동평균 수렴/확산 지수'},
    'ADX': {'name': 'ADX', 'category': 'Trend', 'type': 'subplot', 'desc': '평균 방향성 지수 (추세 강도)'},
    'SAR': {'name': 'Parabolic SAR', 'category': 'Trend', 'type': 'overlay', 'desc': '추세 반전 지점 포착'},
    'RSI': {'name': 'RSI', 'category': 'Momentum', 'type': 'subplot', 'desc': '상대강도지수 (과매수/과매도)'},
    'Stochastic': {'name': 'Stochastic', 'category': 'Momentum', 'type': 'subplot', 'desc': '스토캐스틱 오실레이터'},
    'ROC': {'name': 'ROC', 'category': 'Momentum', 'type': 'subplot', 'desc': '가격 변화율'},
    'CCI': {'name': 'CCI', 'category': 'Momentum', 'type': 'subplot', 'desc': '상품 채널 지수'},
    'ATR': {'name': 'ATR', 'category': 'Volatility', 'type': 'subplot', 'desc': '평균 변동 폭'},
    'Bollinger': {'name': 'Bollinger Bands', 'category': 'Volatility', 'type': 'overlay', 'desc': '이동평균 기반 변동성 밴드'},
    'StdDev': {'name': '표준편차', 'category': 'Volatility', 'type': 'subplot', 'desc': '가격 변동성 수치화'},
    'OBV': {'name': 'OBV', 'category': 'SupplyDemand', 'type': 'subplot', 'desc': '거래량 누적 지표'},
    'MFI': {'name': 'MFI', 'category': 'SupplyDemand', 'type': 'subplot', 'desc': '자금 유출입 지수'},
    'CMF': {'name': 'Chaikin Money Flow', 'category': 'SupplyDemand', 'type': 'subplot', 'desc': '매수/매도 세력 강도'},
}

# --- AI Configuration Helpers ---
AI_CONFIG_PATH = "data/config/ai_config.json"

def load_ai_config():
    if os.path.exists(AI_CONFIG_PATH):
        try:
            with open(AI_CONFIG_PATH, "r") as f:
                return json.load(f)
        except:
            return {"model_name": "gemini-3.1-flash-lite-preview"}
    return {"model_name": "gemini-3.1-flash-lite-preview"}

def save_ai_config(config):
    os.makedirs(os.path.dirname(AI_CONFIG_PATH), exist_ok=True)
    with open(AI_CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=4)

# --- AI Quick Prompts Library ---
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

def calculate_dynamic_indicators(df, config):
    if df is None or df.empty or not config:
        return df
    
    try:
        from src.analysis.indicators import calculate_indicators
        return calculate_indicators(df, config)
    except Exception as e:
        st.error(f"지표 계산 오류: {e}")
        return df

# --- Data Loading Helpers ---



@st.cache_data
def calculate_all_sector_indices():
    sector_data = {}
    for stock in MAJOR_KOSPI_STOCKS:
        df = load_ohlcv(stock['Code'])
        if df is not None:
            norm_price = (df['Close'] / df['Close'].iloc[0]) * 100
            sector = stock['Sector']
            if sector not in sector_data: sector_data[sector] = []
            sector_data[sector].append(norm_price)
    return {sector: pd.concat(series_list, axis=1).mean(axis=1) for sector, series_list in sector_data.items()}

# --- GLOBAL STATE INITIALIZATION ---
def init_session_state():
    if 'active_page' not in st.session_state:
        st.session_state.active_page = "Stock Analysis"
    # Load persisted chart settings on first run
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
        # Merge persisted visibility with any new indicators from config
        config = load_indicator_config()
        base_visibility = {ind['id']: False for ind in config}
        base_visibility.update(persisted.get('indicator_visibility', {}))
        st.session_state.indicator_visibility = base_visibility
        st.session_state.chart_settings_loaded = True
    if 'indicator_config' not in st.session_state:
        st.session_state.indicator_config = load_indicator_config()
    if 'ai_config' not in st.session_state:
        st.session_state.ai_config = load_ai_config()

init_session_state()

def get_current_settings():
    return {
        "log_scale": getattr(st.session_state, 'log_scale', False),
        "remove_nan": getattr(st.session_state, 'remove_nan', True),
        "hide_empty_dates": getattr(st.session_state, 'hide_empty_dates', True),
        "indicator_visibility": st.session_state.indicator_visibility,
        "indicator_config": st.session_state.indicator_config
    }

# --- PAGE: Deep Analysis ---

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
        if x in investor_metric_labels: return f"{investor_metric_labels[x]}"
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
    
    # Selection Persistence
    selected_investor_metrics = [m for m in sel_sub if m in investor_metrics_list]
    st.session_state.active_investor_metrics = selected_investor_metrics
    for ind in config:
        ind_id = ind['id']
        st.session_state.indicator_visibility[ind_id] = (ind_id in sel_ov) or (ind_id in sel_sub)
    
    analysis_run = st.sidebar.button("분석 실행", icon=":material/play_arrow:", use_container_width=True, type="primary")
    if analysis_run:
        save_chart_settings()
        st.session_state.analysis_executed = True
        st.rerun()

    return sel_ov, sel_sub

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
    
    run_comp = st.sidebar.button("비교 분석 실행", icon=":material/bar_chart:", use_container_width=True, type="primary")
    if run_comp:
        st.session_state.comparison_executed = True
        st.rerun()
        
    return selected_items, base_item, compare_with, metric_type

def render_analysis_page():
    # Get common state from sidebar
    ticker = st.session_state.get("current_ticker", "005930")
    start_date = st.session_state.get("start_date")
    end_date = st.session_state.get("end_date")
    selected_name = st.session_state.get("current_stock_label", "삼성전자").split(" (")[0]

    # Sidebar settings
    sel_ov, sel_sub = render_analysis_sidebar()
    
    df = load_ohlcv(ticker)
    settings = get_current_settings()
    
    if "analysis_executed" not in st.session_state:
        st.info("왼쪽 사이드바에서 지표를 설정하고 '🚀 분석 실행' 버튼을 클릭하세요.", icon="👈")
        return

    if df is not None and start_date is not None:
        inv_df = load_investor_data(ticker)
        
        # Apply filter
        df_plot = df.loc[start_date:end_date]
        df_plot = calculate_dynamic_indicators(df_plot, settings["indicator_config"])
        if settings["remove_nan"]:
            # Clean anomalies (like trading suspensions where Close/Volume is 0)
            df_plot = df_plot[(df_plot['Close'] > 0) & (df_plot['Volume'] > 0)]
            df_plot = df_plot.dropna()
        
        # Prepare investor data
        current_inv_df = None
        if inv_df is not None:
            current_inv_df = inv_df.loc[df_plot.index.min():df_plot.index.max()]

        st.subheader(f":material/trending_up: {selected_name}")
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
        st.plotly_chart(fig_ohlcv, use_container_width=True)
        
        if inv_df is None:
            st.info("수급 데이터를 찾을 수 없습니다. 설정에서 수집을 진행해 주세요.")
    else:
        st.error("데이터를 불러올 수 없습니다.")

# --- PAGE: Comparison ---
def render_comparison_page():
    st.header(":material/compare_arrows: Comparative & Lagged Analysis")
    
    sector_files = glob.glob("data/sectors/*.parquet")
    sector_names = [os.path.basename(f).replace(".parquet", "").replace("_", "/") for f in sector_files]
    
    stock_options = [s['Name'] for s in MAJOR_KOSPI_STOCKS]
    combined_options = stock_options + [f"[Sector] {s}" for s in sector_names]
    
    # Sidebar Settings
    selected_items, base_item, compare_with, metric_type = render_comparison_sidebar(combined_options)
    
    if "comparison_executed" not in st.session_state:
        st.info("왼쪽 사이드바에서 비교 대상을 선택하고 '📊 비교 분석 실행' 버튼을 클릭하세요.", icon="👈")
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
        
        # Use synchronized global dates
        start_date = st.session_state.get("start_date")
        end_date = st.session_state.get("end_date")

        compare_df = raw_compare_df.loc[str(start_date):str(end_date)].ffill()
        
        if compare_df.empty:
            st.warning("선택한 기간에 데이터가 없습니다.")
            return
            
        norm_df = (compare_df / compare_df.iloc[0]) * 100
        st.subheader("Relative Returns (Base=100)")
        st.plotly_chart(create_comparison_chart(norm_df), use_container_width=True)
        
        st.divider()
        st.subheader(":material/search: 상호 상관관계 분석 (Cross-Correlation)")
        st.write("$A_t$와 비교 종목의 과거값 $B_{t-k}$ 사이의 상관관계를 분석하여 선행성을 파악합니다.")
        
        if len(selected_items) > 1:
            # Execution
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
                    proc_df[item] = (series - (ma - 2*std)) / (4*std)
            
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
                st.plotly_chart(fig_ccf, use_container_width=True)
                
                abs_corrs = [abs(c) if pd.notnull(c) else 0 for c in corrs]
                best_lag = np.argmax(abs_corrs)
                
                st.markdown(f"#### :material/analytics: 분석 결과 ({len(proc_df)}일 데이터)")
                res_col1, res_col2 = st.columns(2)
                res_col1.metric("최적 Lag", f"{best_lag}일")
                res_col2.metric("최대 상관 계수", f"{corrs[best_lag]:.3f}")
                st.info(f"**해석**: '{compare_with}'의 {best_lag}일 전 움직임이 현재의 '{base_item}'과 가장 높은 관련성을 보입니다.")
        else:
            st.warning("분석을 위해 최소 2개 이상의 종목을 선택해 주세요.")

def render_macro_sidebar(macro_mapping, sec_df_cols):
    st.sidebar.markdown("### :material/settings: 매크로 분석 설정")
    
    selected_label = st.sidebar.selectbox("집중 분석 매크로 지표", list(macro_mapping.keys()), key="sb_macro_label")
    target_sector = st.sidebar.selectbox("비교할 섹터/지수", sec_df_cols if not sec_df_cols.empty else ["KOSPI 지수"], key="sb_macro_target")
    
    st.sidebar.divider()
    if st.sidebar.button("매크로 설정 이동", icon=":material/settings:", use_container_width=True):
        st.session_state.active_page = "Settings"
        st.rerun()
        
    return selected_label, target_sector

# --- PAGE: Macro & Market ---
def render_macro_page():
    st.header(":material/public: Macro & Market Outlook")
    
    # Load dynamic macro configuration
    macro_config = load_macro_settings()
    active_inds = macro_config.get("active_indicators", [])
    
    if not active_inds:
        st.warning("활성화된 매크로 지표가 없습니다. [설정] 페이지에서 지표를 추가해 주세요.")
        return
        
    macro_mapping = {m['name']: m['id'] for m in active_inds}
    
    # Prepare data for sidebar selection
    sector_indices = calculate_all_sector_indices()
    sec_df = pd.DataFrame(sector_indices)

    for idx_name, f_name in [("KOSPI 지수", "KOSPI"), ("KOSDAQ 지수", "KOSDAQ")]:
        benchmark_df = load_macro_data(f_name)
        if benchmark_df is not None and not benchmark_df.empty:
            b_col = get_macro_col(benchmark_df)
            if b_col:
                sec_df[idx_name] = benchmark_df[b_col]
    
    # Sidebar
    selected_label, target_sector = render_macro_sidebar(macro_mapping, sec_df.columns)
            
    file_name = macro_mapping[selected_label]
    m_df = load_macro_data(file_name)
    
    if m_df is not None:
        m_col = get_macro_col(m_df)
        if not m_col:
            st.error("매크로 데이터의 컬럼을 확인할 수 없습니다.")
            return

        sector_indices = calculate_all_sector_indices()
        sec_df = pd.DataFrame(sector_indices)

        for idx_name, f_name in [("KOSPI 지수", "KOSPI"), ("KOSDAQ 지수", "KOSDAQ")]:
            benchmark_df = load_macro_data(f_name)
            if benchmark_df is not None and not benchmark_df.empty:
                b_col = get_macro_col(benchmark_df)
                if b_col:
                    sec_df[idx_name] = benchmark_df[b_col]

        col1, col2 = st.columns([2, 1])
        with col1:
            st.subheader(f"Price vs {selected_label}")
            if not sec_df.empty:
                target_sector = st.selectbox("비교할 섹터/지수", list(sec_df.columns))
                combined = pd.concat([sec_df[target_sector], m_df[m_col]], axis=1).dropna()
                combined.columns = [target_sector, selected_label]
                fig_dual = create_dual_axis_chart(combined.tail(250), target_sector, selected_label, f"{target_sector} Performance vs {selected_label}")
                st.plotly_chart(fig_dual, use_container_width=True)
            else:
                st.warning("비교할 섹터 데이터가 없습니다.")
            
        with col2:
            st.subheader("Correlation Analysis")
            if not sec_df.empty:
                corrs = []
                for sec in sec_df.columns:
                    c = sec_df[sec].corr(m_df[m_col])
                    corrs.append({"Sector": sec, "Corr": round(c, 4)})
                st.table(pd.DataFrame(corrs).sort_values("Corr", ascending=False))

        st.divider()
        col1, col2 = st.columns([1, 0.2])
        with col1:
            st.subheader(":material/auto_awesome: Antigravity AI Market Insight")
        with col2:
            if st.button("채팅 삭제", icon=":material/delete:", key="clear_chat_macro", use_container_width=True):
                st.session_state.macro_chat_history = []
                st.rerun()
        
        if "macro_agent" not in st.session_state:
            importlib.reload(agent_manager)
            model_name = st.session_state.ai_config.get("model_name", "gemini-3.1-flash-lite-preview")
            st.session_state.macro_agent = agent_manager.Agent("MacroAnalyst", "거시 경제 및 시장 분석", model_name=model_name)
        if "macro_chat_history" not in st.session_state:
            st.session_state.macro_chat_history = []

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
        
        # Initial Summary (only if history is empty)
        if not st.session_state.macro_chat_history:
            corr_val = sec_df[target_sector].corr(m_df[m_col]) if 'target_sector' in locals() else 0
            initial_commentary = f"""
            {period_desc}간 **{selected_label}** 지표는 약 **{m_change:.2f}%**의 {trend_desc}를 기록하고 있습니다. (현재가: {recent_val:,.2f})
            
            분석 결과, 현재 **{target_sector if 'target_sector' in locals() else '선택된'}** 섹터와 {selected_label} 사이의 상관관계는 **{corr_val:.4f}**입니다. 
            {macro_tip}
            
            추가로 궁금한 점이 있다면 아래 채팅창에 물어보세요!
            """
            st.session_state.macro_chat_history.append({"role": "assistant", "content": initial_commentary})

        # Display Chat History
        for msg in st.session_state.macro_chat_history:
            render_ai_message(msg["role"], msg["content"])
        
        # Quick Prompts Section
        st.write("---")
        st.caption(":material/tips_and_updates: **추천 질문 (Quick Prompts)**: 아래 질문을 클릭하여 심층 분석을 시작해 보세요.")
        
        cols = st.columns(2)
        all_categories = list(AI_QUICK_PROMPTS.keys())
        
        triggered_query = None
        for i, cat in enumerate(all_categories):
            with cols[i % 2]:
                with st.expander(f":material/push_pin: {cat}", expanded=False):
                    for item in AI_QUICK_PROMPTS[cat]:
                        if st.button(item["label"], key=f"btn_{item['label']}"):
                            triggered_query = item["prompt"]
        
        # Chat Input & Logic
        user_query = st.chat_input("AI에게 시장 상황에 대해 더 물어보세요...")
        
        # Override user_query if a button was clicked
        final_query = triggered_query if triggered_query else user_query
        
        if final_query:
            st.session_state.macro_chat_history.append({"role": "user", "content": final_query})
            if not triggered_query: # Manual query needs immediate render
                render_ai_message("user", final_query)
            
            # Prepare context for AI
            context = f"""
            - 분석 지표: {selected_label}
            - 최근 영업일 변화율: {m_change:.2f}% ({trend_desc})
            - 현재가: {recent_val:,.2f}
            - 상관관계 분석 섹터: {target_sector if 'target_sector' in locals() else 'N/A'}
            - 상관관계 계수: {sec_df[target_sector].corr(m_df[m_col]) if 'target_sector' in locals() else 'N/A'}
            - 팁: {macro_tip}
            """
            
            with st.spinner("gemini AI가 분석 중..."):
                response = st.session_state.macro_agent.chat(
                    context=context,
                    query=final_query,
                    history=st.session_state.macro_chat_history[:-1] # 현재 질문 제외
                )
            
            st.session_state.macro_chat_history.append({"role": "assistant", "content": response})
            st.rerun()
    else:
        st.error("매크로 데이터를 불러올 수 없습니다.")

# --- PAGE: Data Overview ---
def render_overview_page():
    st.header(":material/analytics: Global Data Status")
    ohlcv_stats = []
    for stock in MAJOR_KOSPI_STOCKS:
        path = f"data/ohlcv/{stock['Code']}.parquet"
        if os.path.exists(path):
            df = pd.read_parquet(path)
            ohlcv_stats.append({
                "종목명": stock['Name'], "코드": stock['Code'], "행 수": len(df), "결측치": df.isnull().sum().sum(),
                "시작일": df.index[0].strftime('%Y-%m-%d') if not df.empty else "N/A",
                "종료일": df.index[-1].strftime('%Y-%m-%d') if not df.empty else "N/A"
            })
        else:
            ohlcv_stats.append({"종목명": stock['Name'], "코드": stock['Code'], "행 수": 0, "결측치": "N/A", "시작일": "미수집", "종료일": "미수집"})
    st.dataframe(pd.DataFrame(ohlcv_stats), use_container_width=True)

    st.divider()
    st.subheader(":material/language: 매크로/투자자 데이터 현황")
    macro_files = glob.glob("data/macro/*.parquet")
    macro_stats = []
    for f in macro_files:
        df = pd.read_parquet(f)
        fname = os.path.basename(f).replace(".parquet", "")
        macro_stats.append({
            "지표/파일": fname, "행 수": len(df), "결측치": df.isnull().sum().sum(),
            "시작일": df.index[0].strftime('%Y-%m-%d') if not df.empty else "N/A",
            "종료일": df.index[-1].strftime('%Y-%m-%d') if not df.empty else "N/A"
        })
    if macro_stats:
        st.dataframe(pd.DataFrame(macro_stats), use_container_width=True)
    else:
        st.info("수집된 매크로 데이터가 없습니다.")

# --- PAGE: Market Screener ---
def render_screener_page():
    st.header(":material/search: Market Screener")
    st.write("나만의 조건(필터)을 조합하여 종목을 정밀하게 필터링합니다.")
    
    snapshot_path = "data/screener_snapshot.parquet"
    if not os.path.exists(snapshot_path):
        st.warning("스크리너 데이터가 없습니다. [로그] 또는 [데이터 수집]을 통해 스냅샷을 생성해 주세요.")
        if st.button("지금 스냅샷 생성하기"):
            from src.analysis.screener_engine import update_screener_snapshot
            with st.spinner("스냅샷 생성 중..."):
                if update_screener_snapshot():
                    st.success("스냅샷 생성 완료!")
                    st.rerun()
                else:
                    st.error("스냅샷 생성 실패. 원천 데이터가 충분한지 확인해 주세요.")
        return

    df = pd.read_parquet(snapshot_path)
    
    # --- Screener Filter Persistence ---
    SCREENER_FILTERS_PATH = "data/config/screener_filters.json"

    def load_screener_filters():
        if os.path.exists(SCREENER_FILTERS_PATH):
            try:
                with open(SCREENER_FILTERS_PATH, "r") as f_:
                    return json.load(f_)
            except Exception:
                pass
        return [
            {'id': 'RSI_14', 'label': 'RSI (14)', 'min': 30.0, 'max': 70.0, 'active': True},
            {'id': 'Pct_Change_1D', 'label': '가격 등락률 (1일)', 'min': -5.0, 'max': 5.0, 'active': False}
        ]

    def save_screener_filters():
        os.makedirs(os.path.dirname(SCREENER_FILTERS_PATH), exist_ok=True)
        with open(SCREENER_FILTERS_PATH, "w") as f_:
            json.dump(st.session_state.screener_filters, f_, indent=4)

    # Initialize session state
    if 'screener_filters' not in st.session_state:
        st.session_state.screener_filters = load_screener_filters()

    # Sync per-filter min/max session_state keys from the filter list (only once per filter)
    for i, f in enumerate(st.session_state.screener_filters):
        min_key = f"filter_{i}_min"
        max_key = f"filter_{i}_max"
        if min_key not in st.session_state:
            st.session_state[min_key] = float(f['min'])
        if max_key not in st.session_state:
            st.session_state[max_key] = float(f['max'])

    # --- Filter Management UI (Sidebar) ---
    with st.sidebar:
        st.markdown("### :material/filter_alt: 필터 관리")
        
        # 1. Existing Filters List
        if st.session_state.screener_filters:
            for i, f in enumerate(st.session_state.screener_filters):
                f_key = f"filter_{i}_{f['id']}"
                min_key = f"filter_{i}_min"
                max_key = f"filter_{i}_max"

                # Determine bounds for this filter
                low_bound, high_bound = -100.0, 100.0
                if 'RSI' in f['id']:
                    low_bound, high_bound = 0.0, 100.0
                elif 'Pct' in f['id']:
                    low_bound, high_bound = -30.0, 30.0
                elif 'MA' in f['id'] or 'Close' in f['id']:
                    low_bound = float(df[f['id']].min()) if f['id'] in df.columns else 0.0
                    high_bound = float(df[f['id']].max()) if f['id'] in df.columns else 1e6

                # Clamp stored values to bounds
                st.session_state[min_key] = max(low_bound, min(st.session_state[min_key], high_bound))
                st.session_state[max_key] = max(low_bound, min(st.session_state[max_key], high_bound))

                with st.expander(f"**{f['label']}**", expanded=st.session_state.get(f"{f_key}_editing", False)):
                    col_act, col_del = st.columns([0.8, 0.2])
                    active_val = col_act.checkbox("활성화", value=f.get('active', True), key=f"{f_key}_act_sb")
                    if active_val != f.get('active'):
                        f['active'] = active_val
                        save_screener_filters()
                    
                    if col_del.button(" ", icon=":material/delete:", key=f"{f_key}_del_sb", help="필터 삭제"):
                        for k in [min_key, max_key, f"{f_key}_editing"]:
                            st.session_state.pop(k, None)
                        st.session_state.screener_filters.pop(i)
                        save_screener_filters()
                        st.rerun()

                    # Slider & Inputs in sidebar expander
                    def _on_sb_slider_change(mk=min_key, xk=max_key, sk=f"{f_key}_slider_sb"):
                        lo, hi = st.session_state[sk]
                        st.session_state[mk] = float(lo)
                        st.session_state[xk] = float(hi)

                    st.slider(
                        "범위", float(low_bound), float(high_bound),
                        value=(st.session_state[min_key], st.session_state[max_key]),
                        key=f"{f_key}_slider_sb",
                        on_change=_on_sb_slider_change
                    )
                    
                    # Manual Inputs
                    c_min, c_max = st.columns(2)
                    inp_min = c_min.number_input("Min", value=float(st.session_state[min_key]), key=f"{f_key}_min_inp")
                    inp_max = c_max.number_input("Max", value=float(st.session_state[max_key]), key=f"{f_key}_max_inp")
                    
                    # Update back
                    if inp_min != st.session_state[min_key] or inp_max != st.session_state[max_key]:
                        st.session_state[min_key] = min(inp_min, inp_max)
                        st.session_state[max_key] = max(inp_min, inp_max)
                        save_screener_filters()
                        st.rerun()

                    f['min'] = st.session_state[min_key]
                    f['max'] = st.session_state[max_key]

        st.divider()
        # 2. Add New Filter
        st.markdown("#### :material/add: 새 필터 추가")
        available_metrics = [c for c in df.columns if c not in ['Name', 'Code', 'Snapshot_Date', 'Date']]
        new_metric = st.selectbox("지표 선택", available_metrics, key="sb_new_metric")
        if st.button("필터 추가", icon=":material/add:", use_container_width=True):
            col_min = float(df[new_metric].quantile(0.1)) if new_metric in df.columns else 0.0
            col_max = float(df[new_metric].quantile(0.9)) if new_metric in df.columns else 100.0
            new_f = {'id': new_metric, 'label': new_metric, 'min': col_min, 'max': col_max, 'active': True}
            st.session_state.screener_filters.append(new_f)
            ni = len(st.session_state.screener_filters) - 1
            st.session_state[f"filter_{ni}_min"] = col_min
            st.session_state[f"filter_{ni}_max"] = col_max
            save_screener_filters()
            st.rerun()

    # --- Main Content: Display Results ---

    # --- Screening Logic ---
    mask = pd.Series(True, index=df.index)
    for f in st.session_state.screener_filters:
        if f['active'] and f['id'] in df.columns:
            if 'min' in f and 'max' in f:
                mask &= (df[f['id']] >= f['min']) & (df[f['id']] <= f['max'])
            elif f['id'] == 'MA_Alignment': # Custom logical condition if we add more
                mask &= (df['MA_20'] > df['MA_60'])

    satisfied_df = df[mask].copy()
    unsatisfied_df = df[~mask].copy()

    # --- Formatting and Display ---
    display_cols = ['Name', 'Code', 'Close', 'Pct_Change_1D', 'RSI_14', 'MA_20', 'MA_60']
    
    def format_df(target_df):
        if target_df.empty:
            return target_df
        # Only include columns that actually exist in the dataframe
        actual_cols = [c for c in display_cols if c in target_df.columns]
        t_df = target_df[actual_cols].copy()
        # 비율/지수형 컬럼 → format_ratio
        ratio_cols = ['Pct_Change_1D', 'RSI_14']
        for col in ratio_cols:
            if col in t_df.columns:
                t_df[col] = t_df[col].apply(
                    lambda x: format_ratio(x) if pd.notnull(x) else "N/A"
                )
        # 가격형 컬럼 → format_number
        price_cols = ['Close', 'MA_20', 'MA_60']
        for col in price_cols:
            if col in t_df.columns:
                t_df[col] = t_df[col].apply(
                    lambda x: format_number(x) if pd.notnull(x) else "N/A"
                )
        return t_df

    # --- Display Results ---
    st.markdown(f"##### ✅ 조건 만족 종목 ({len(satisfied_df)}개)")
    if not satisfied_df.empty:
        # Sort by first active filter or Pct_Change if available
        sort_col = 'Pct_Change_1D' if 'Pct_Change_1D' in satisfied_df.columns else satisfied_df.columns[0]
        st.dataframe(format_df(satisfied_df.sort_values(by=sort_col, ascending=False)), use_container_width=True)
    else:
        st.info("조건을 만족하는 종목이 없습니다.")

    st.divider()

    with st.expander(f"❌ 조건 미달 종목 ({len(unsatisfied_df)}개)", expanded=False):
        if not unsatisfied_df.empty:
            st.dataframe(format_df(unsatisfied_df), use_container_width=True)
        else:
            st.write("모든 종목이 조건을 만족합니다!")

def load_macro_settings():
    path = "data/config/macro_settings.json"
    if os.path.exists(path):
        with open(path, "r", encoding='utf-8') as f:
            return json.load(f)
    return {"active_indicators": [], "library": []}

def save_macro_settings(config):
    path = "data/config/macro_settings.json"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding='utf-8') as f:
        json.dump(config, f, indent=4, ensure_ascii=False)

def render_settings_page():
    st.header("⚙️ Settings & Configuration")
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Chart Settings", "🛠️ Custom Indicators", "🌍 Macro Data Management", "🪐 AI Configuration"])
    
    with tab1:
        # --- 1. 모든 토글 먼저 묶기 ---
        st.markdown("##### 🔘 차트 옵션")
        st.session_state.log_scale = st.toggle("로그 스케일 적용 (Y축)", value=st.session_state.log_scale)

        pf = st.session_state.get('price_format', {"unit": "원", "use_separator": True, "decimal_places": 0})
        new_sep = st.toggle("천 단위 구분기호 (,)", value=pf.get('use_separator', True))

        st.session_state.remove_nan = st.toggle("결측치(NaN) 자동 제거", value=getattr(st.session_state, 'remove_nan', True))
        st.session_state.hide_empty_dates = st.toggle("차트 빈 날짜(휴장일 등) 숨기기", value=getattr(st.session_state, 'hide_empty_dates', True))

        rf = st.session_state.get('ratio_format', {"decimal_places": 2, "show_pct_symbol": True})
        new_show_pct = st.toggle("비율값에 % 기호 표시 (RSI, 등락률 등)", value=rf.get('show_pct_symbol', True))

        st.divider()

        # --- 2. 숫자 형식 (가격) ---
        st.markdown("##### 🏷️ 가격/수량 표시 형식")
        col_unit, col_dec = st.columns(2)
        with col_unit:
            unit_options = ["원", "천원", "만원", "억원", "-"]
            unit_labels = {"원": "원 (기본)", "천원": "천원", "만원": "만원", "억원": "억원", "-": "단위 없음"}
            cur_unit = pf.get('unit', '원')
            unit_idx = unit_options.index(cur_unit) if cur_unit in unit_options else 0
            new_unit = st.selectbox("기본 단위", unit_options, index=unit_idx,
                                    format_func=lambda x: unit_labels[x])
        with col_dec:
            new_dec = st.number_input("소수점 자릿수", min_value=0, max_value=6,
                                      value=pf.get('decimal_places', 0), step=1)
        st.caption(f"미리보기: {format_number(75430000, unit_override=new_unit)}  ← 7,543만원 기준 샘플")

        # --- 3. 숫자 형식 (비율/지수) ---
        st.markdown("##### 📐 비율/지수 표시 형식")
        new_ratio_dec = st.number_input("소수점 자릿수 (RSI, Stochastic, Bollinger %B 등)",
                                         min_value=0, max_value=6,
                                         value=rf.get('decimal_places', 2), step=1)
        st.caption(f"미리보기: {format_ratio(63.7, show_symbol_override=new_show_pct)}")

        # Persist all settings
        st.session_state.price_format = {"unit": new_unit, "use_separator": new_sep, "decimal_places": int(new_dec)}
        st.session_state.ratio_format = {"decimal_places": int(new_ratio_dec), "show_pct_symbol": new_show_pct}
        save_chart_settings()

    with tab2:
        config = load_indicator_config()
        with st.expander("➕ 새 기술적 지표 추가", expanded=False):
            col1, col2, col3 = st.columns(3)
            categories = sorted(list(set(m['category'] for m in INDICATOR_METADATA.values())))
            selected_cat = col1.selectbox("카테고리", categories)
            
            type_options = [k for k, v in INDICATOR_METADATA.items() if v['category'] == selected_cat]
            new_type = col2.selectbox("지표 유형", type_options, format_func=lambda x: f"{INDICATOR_METADATA[x]['name']} ({x})")
            
            new_name = col1.text_input("지표 이름", value=INDICATOR_METADATA[new_type]['name'])
            new_period = col3.number_input("기간", min_value=1, value=20)
            
            if st.button("지표 저장") and new_name:
                new_id = f"{new_type.lower()}_{new_period}_{new_name.lower().replace(' ', '_')}"
                if not any(ind['id'] == new_id for ind in config):
                    config.append({
                        "id": new_id, 
                        "name": new_name, 
                        "type": new_type, 
                        "period": int(new_period), 
                        "category": selected_cat,
                        "color": "#000000"
                    })
                    save_indicator_config(config)
                    st.rerun()
        
        for i, ind in enumerate(config):
            c1, c2, c3, c4 = st.columns([4, 2, 2, 1])
            c1.write(f"**{ind['name']}**")
            if c4.button("삭제", key=f"del_{ind['id']}", use_container_width=True):
                config.pop(i)
                save_indicator_config(config)
                st.rerun()

    with tab3:
        st.subheader("매크로 데이터 관리")
        st.write("분석에 사용할 매크로 지표 및 지수를 관리합니다.")
        
        macro_config = load_macro_settings()
        
        # 1. Add from Library
        with st.expander("➕ 라이브러리에서 매크로 지표 추가", expanded=True):
            lib_options = [f"{m['name']} ({m['symbol']})" for m in macro_config.get('library', [])]
            selected_lib = st.multiselect("추가할 지표 선택", lib_options)
            
            if st.button("선택된 지표 추가"):
                new_count = 0
                for opt in selected_lib:
                    symbol = opt.split('(')[-1].strip(')')
                    # Find in library
                    match = next((m for m in macro_config['library'] if m['symbol'] == symbol), None)
                    if match and not any(a['id'] == match['id'] for a in macro_config['active_indicators']):
                        macro_config['active_indicators'].append(match)
                        new_count += 1
                
                if new_count > 0:
                    save_macro_settings(macro_config)
                    st.success(f"{new_count}개의 지표가 활성화되었습니다.")
                    st.rerun()

        # 2. Custom Add
        with st.expander("⚒️ 커스텀 지표 직접 추가 (yfinance/FRED)", expanded=False):
            c1, c2, c3, c4 = st.columns([2, 2, 2, 1])
            c_name = c1.text_input("이름 (Ex: US 2Y Yield)", key="c_macro_name")
            c_symbol = c2.text_input("심볼/코드 (Ex: DGS2)", key="c_macro_sym")
            c_source = c3.selectbox("데이터 소스", ["yfinance", "fred"], key="c_macro_src")
            
            if c4.button("추가", key="c_macro_add"):
                if c_name and c_symbol:
                    c_id = c_name.replace(" ", "_").replace("/", "_")
                    new_item = {"id": c_id, "name": c_name, "symbol": c_symbol, "source": c_source}
                    if not any(a['id'] == c_id for a in macro_config['active_indicators']):
                        macro_config['active_indicators'].append(new_item)
                        save_macro_settings(macro_config)
                        st.success(f"'{c_name}' 추가 완료")
                        st.rerun()
                    else:
                        st.error("이미 존재하는 ID입니다.")

        st.divider()
        st.subheader("현재 활성화된 매크로 지표")
        
        for i, ind in enumerate(macro_config['active_indicators']):
            c1, c2, c3, c4 = st.columns([3, 2, 2, 1])
            c1.write(f"**{ind['name']}**")
            c2.write(f"`{ind['symbol']}`")
            c3.write(ind['source'])
            if c4.button("삭제", key=f"del_macro_{ind['id']}"):
                macro_config['active_indicators'].pop(i)
                save_macro_settings(macro_config)
                st.rerun()

        st.divider()
        if st.button("수급(투자자) 데이터 동기화 (KIS API)", icon=":material/sync:", key="sync_investor_btn"):
            with st.spinner("수급 데이터 동기화 중..."):
                try:
                    import src.data_pipeline.investor_collector as investor_collector
                    importlib.reload(investor_collector)
                    # 모든 종목 동기화
                    for stock in MAJOR_KOSPI_STOCKS:
                        investor_collector.sync_investor_data(stock['Code'])
                    st.success("✅ 모든 종목의 수급 데이터 동기화가 완료되었습니다.")
                except Exception as e:
                    st.error(f"❌ 수급 데이터 동기화 중 오류 발생: {e}")

        st.divider()
        if st.button("전체 매크로 데이터 새로고침 (수집 실행)", icon=":material/refresh:", type="primary"):
            from src.ui.components import render_data_collection_progress
            progress_callback = render_data_collection_progress()
            
            with st.spinner("데이터 수집 중..."):
                try:
                    import src.data_pipeline.macro_collector as macro_collector
                    importlib.reload(macro_collector)
                    failed_list = macro_collector.collect_macro_data(progress_callback=progress_callback)
                    
                    if not failed_list:
                        st.success("✅ 모든 매크로 데이터 수집이 완료되었습니다.")
                    else:
                        st.warning(f"⚠️ 수집 완료 (일부 실패): {', '.join(failed_list)} 항목의 데이터를 불러오지 못했습니다.")
                except Exception as e:
                    st.error(f"❌ 수집 중 예상치 못한 오류 발생: {e}")

    with tab4:
        st.subheader("🪐 AI Model Configuration")
        st.write("전문가 분석(Macro Analysis 등)에 사용할 Gemini 모델을 설정합니다.")
        
        ai_config = st.session_state.ai_config
        
        # UI for Model Selection
        model_options = [
            "gemini-3.1-flash-lite-preview",
            "gemini-3.1-pro-preview",
            "gemini-2.5-computer-use-preview-10-2025"
        ]
        
        default_model = model_options[0]
        current_model = ai_config.get("model_name", default_model)
        # Handle cases where current model might not be in options
        if current_model not in model_options:
            model_options.append(current_model)
            
        selected_model = st.selectbox(
            "Gemini 모델 선택", 
            model_options, 
            index=model_options.index(current_model)
        )
        
        if st.button("AI 설정 저장"):
            st.session_state.ai_config["model_name"] = selected_model
            save_ai_config(st.session_state.ai_config)
            # Reset existing agents to use new model
            if "macro_agent" in st.session_state:
                del st.session_state.macro_agent
            st.success(f"AI 모델이 '{selected_model}'로 성공적으로 변경되었습니다.")
            st.rerun()

def main():
    if "active_page" not in st.session_state:
        st.session_state.active_page = "Market Screener"
        
    menu_items = {
        "🔍 마켓 스크리너": "Market Screener",
        "📉 주가 분석": "Stock Analysis",
        "⚖️ 종목 비교": "Comparative Analysis",
        "📐 전략 수립": "Strategy Builder",
        "⚔️ 전략 비교 분석": "Strategy Comparison",
        "🌐 매크로 분석": "Macro & Market",
        "📊 데이터 현황": "Data Overview",
        "⚙️ 설정": "Settings"
    }
    st.sidebar.title("📊 Antigravity Quant")
    
    st.sidebar.markdown("### :material/menu: 메뉴 선택")
    menu_options = list(menu_items.keys())
    # Find current index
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
    
    # --- Global Filter Section ---
    st.sidebar.markdown("### :material/filter_list: 공통 설정")
    
    # Ticker default (date picker depends on this)
    if 'current_ticker' not in st.session_state:
        st.session_state.current_ticker = "005930"
    if 'current_stock_label' not in st.session_state:
        st.session_state.current_stock_label = f"{MAJOR_KOSPI_STOCKS[0]['Name']} ({MAJOR_KOSPI_STOCKS[0]['Code']})"

    # Date Range
    from src.ui.components import render_date_range_picker
    from src.data_pipeline.loader import load_ohlcv
    import datetime
    
    # Load defaults for picker
    df_for_dates = load_ohlcv(st.session_state.current_ticker)
    if df_for_dates is not None and not df_for_dates.empty:
        min_date = df_for_dates.index.min().date()
        max_date = df_for_dates.index.max().date()
    else:
        max_date = datetime.date.today()
        min_date = max_date - datetime.timedelta(days=365*3)
        
    start_date, end_date = render_date_range_picker(min_date, max_date, f"sb_date")
    st.session_state.start_date = start_date
    st.session_state.end_date = end_date
    
    st.sidebar.divider()
    
    if st.session_state.active_page == "Stock Analysis": render_analysis_page()
    elif st.session_state.active_page == "Market Screener": render_screener_page()
    elif st.session_state.active_page == "Strategy Builder": render_strategy_page()
    elif st.session_state.active_page == "Comparative Analysis": render_comparison_page()
    elif st.session_state.active_page == "Strategy Comparison": render_strategy_comparison()
    elif st.session_state.active_page == "Macro & Market": render_macro_page()
    elif st.session_state.active_page == "Data Overview": render_overview_page()
    elif st.session_state.active_page == "Settings": render_settings_page()

if __name__ == "__main__":
    main()
