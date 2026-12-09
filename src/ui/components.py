import plotly.graph_objects as gr
from plotly.subplots import make_subplots
import pandas as pd
import streamlit as st

# 주요 테마 색상
ACCENT_BLUE = "#0077B6"
ACCENT_RED = "#D00000"

def create_ohlcv_chart(df, title, use_log_scale=False, indicator_visibility=None, indicator_config=None, investor_df=None, active_subplots=None, hide_empty_dates=True):
    """
    OHLCV 캔들스틱, 동적 지표 및 투자자 수급 서브플롯 통합 차트 (고도화 버전)
    """
    if indicator_visibility is None: indicator_visibility = {}
    if indicator_config is None: indicator_config = []
    if active_subplots is None: active_subplots = []
    
    # 지표 유형 분류
    INDICATOR_TYPES = {
        'MA': 'overlay', 'EMA': 'overlay', 'Bollinger': 'overlay', 'SAR': 'overlay',
        'MACD': 'subplot', 'ADX': 'subplot', 'RSI': 'subplot', 'Stochastic': 'subplot',
        'ATR': 'subplot', 'ROC': 'subplot', 'CCI': 'subplot', 'OBV': 'subplot',
        'MFI': 'subplot', 'CMF': 'subplot', 'StdDev': 'subplot'
    }
    
    active_inds = [ind for ind in indicator_config if indicator_visibility.get(ind['id'])]
    overlays = [ind for ind in active_inds if INDICATOR_TYPES.get(ind['type'], 'subplot') == 'overlay']
    
    ind_config_map = {ind['id']: ind for ind in indicator_config}
    
    ordered_subplots = []
    for item in active_subplots:
        if item in ind_config_map:
            ordered_subplots.append(('indicator', ind_config_map[item]))
        else:
            ordered_subplots.append(('investor', item))
            
    has_investor = investor_df is not None and any(t == 'investor' for t, _ in ordered_subplots)
    
    # 1: Price, 2: Volume, 3~: Ordered Subplots
    total_rows = 2 + len(ordered_subplots)
    
    titles = [title, 'Volume']
    investor_metric_labels = {
        "Net_Buy_Qty": "순매수량", "Net_Buy_Amt": "순매수대금",
        "Vol": "거래량", "Buy_Qty": "매수량", "Sell_Qty": "매도량"
    }
    
    for t, item in ordered_subplots:
        if t == 'indicator':
            ind = item
            if ind['type'] == 'MACD':
                titles.append(f"{ind['name']} ({ind['period']}) <span style='font-size:11px;'>(<span style='color:blue'>MACD</span>, <span style='color:orange'>Signal</span>, <span style='color:gray'>Hist</span>)</span>")
            elif ind['type'] == 'Stochastic':
                titles.append(f"{ind['name']} ({ind['period']}) <span style='font-size:11px;'>(<span style='color:blue'>%K</span>, <span style='color:orange'>%D</span>)</span>")
            elif ind['type'] == 'RSI':
                titles.append(f"{ind['name']} ({ind['period']}) <span style='font-size:11px;'>(<span style='color:green'>RSI</span>)</span>")
            else:
                c = ind.get('color', 'purple')
                titles.append(f"{ind['name']} ({ind['period']}) <span style='font-size:11px;'>(<span style='color:{c}'>{ind['name']}</span>)</span>")
        else:
            metric = item
            m_label = investor_metric_labels.get(metric, metric)
            titles.append(f"수급: {m_label} <span style='font-size:11px;'>(<span style='color:#4CAF50'>개인</span>, <span style='color:#2196F3'>외국인</span>, <span style='color:#FF9800'>기관</span>)</span>")
            
    # 행 높이 비율 설정
    if total_rows == 2:
        row_heights = [0.8, 0.2]
    elif total_rows == 3:
        row_heights = [0.7, 0.15, 0.15]
    else:
        remaining = 0.5
        each = remaining / (total_rows - 1)
        row_heights = [0.5] + [each] * (total_rows - 1)

    fig = make_subplots(
        rows=total_rows, cols=1, shared_xaxes=True, 
        vertical_spacing=0.05, subplot_titles=titles, 
        row_heights=row_heights
    )

    # 1. Candlestick & Overlays (Row 1)
    fig.add_trace(gr.Candlestick(
        x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'], 
        name='OHLC', increasing_line_color=ACCENT_RED, decreasing_line_color=ACCENT_BLUE
    ), row=1, col=1)
    
    for ind in overlays:
        col_name = ind['id']
        is_bollinger = ind['type'] == 'Bollinger'
        # Bollinger doesn't create a bare column, only _upper/_lower/_mid
        if is_bollinger or col_name in df.columns:
            if is_bollinger:
                for suffix, color_adj in [('_upper', 0.8), ('_lower', 0.8), ('_mid', 1)]:
                    full_col = f"{col_name}{suffix}"
                    if full_col in df.columns:
                        fig.add_trace(gr.Scatter(
                            x=df.index, y=df[full_col], name=f"{ind['name']}{suffix}",
                            line=dict(color=ind.get('color', '#000000'), width=1 if suffix != '_mid' else 2, dash='dash' if suffix != '_mid' else None),
                            opacity=color_adj
                        ), row=1, col=1)
            else:
                fig.add_trace(gr.Scatter(
                    x=df.index, y=df[col_name], name=ind['name'],
                    line=dict(color=ind.get('color', '#000000'), width=1.5)
                ), row=1, col=1)

    # 2. Volume (Row 2)
    fig.add_trace(gr.Bar(
        x=df.index, y=df['Volume'], name='Volume', 
        marker_color=ACCENT_BLUE, opacity=0.4, showlegend=False
    ), row=2, col=1)

    # 3. Ordered Subplots (Row 3 ~)
    current_row = 3
    
    colors_inv = {'Individual': '#4CAF50', 'Foreign': '#2196F3', 'Institutional': '#FF9800'}
    suffix_map = {
        'Net_Buy_Qty': '_Net_Buy_Qty', 'Net_Buy_Amt': '_Net_Buy_Amt',
        'Vol': '_Vol', 'Buy_Qty': '_Buy_Qty', 'Sell_Qty': '_Sell_Qty'
    }
    
    if has_investor and investor_df is not None:
        inv_plot = investor_df.reindex(df.index)
    else:
        inv_plot = None
        
    for t, item in ordered_subplots:
        if t == 'indicator':
            ind = item
            col_name = ind['id']
            if ind['type'] == 'MACD':
                for suffix, color in [('_macd', 'blue'), ('_signal', 'orange')]:
                    full_col = f"{col_name}{suffix}"
                    if full_col in df.columns:
                        fig.add_trace(gr.Scatter(
                            x=df.index, y=df[full_col], name=f"MACD {suffix}",
                            line=dict(color=color, width=1.5), showlegend=False
                        ), row=current_row, col=1)
                full_col = f"{col_name}_hist"
                if full_col in df.columns:
                    fig.add_trace(gr.Bar(
                        x=df.index, y=df[full_col], name="MACD Hist",
                        marker_color='gray', opacity=0.5, showlegend=False
                    ), row=current_row, col=1)
            
            elif ind['type'] == 'Stochastic':
                for suffix, color in [('_k', 'blue'), ('_d', 'orange')]:
                    full_col = f"{col_name}{suffix}"
                    if full_col in df.columns:
                        fig.add_trace(gr.Scatter(
                            x=df.index, y=df[full_col], name=f"Stoch {suffix}",
                            line=dict(color=color, width=1.5), showlegend=False
                        ), row=current_row, col=1)
                fig.add_hline(y=80, line_dash="dash", line_color="red", row=current_row, col=1, opacity=0.3)
                fig.add_hline(y=20, line_dash="dash", line_color="blue", row=current_row, col=1, opacity=0.3)
    
            elif ind['type'] == 'RSI':
                if col_name in df.columns:
                    fig.add_trace(gr.Scatter(
                        x=df.index, y=df[col_name], name=ind['name'],
                        line=dict(color='green', width=1.5), showlegend=False
                    ), row=current_row, col=1)
                fig.add_hline(y=70, line_dash="dash", line_color="red", row=current_row, col=1, opacity=0.5)
                fig.add_hline(y=30, line_dash="dash", line_color="blue", row=current_row, col=1, opacity=0.5)
                fig.update_yaxes(range=[0, 100], row=current_row, col=1)
    
            else:
                if col_name in df.columns:
                    fig.add_trace(gr.Scatter(
                        x=df.index, y=df[col_name], name=ind['name'],
                        line=dict(color=ind.get('color', 'purple'), width=1.5), showlegend=False
                    ), row=current_row, col=1)
                if ind['type'] in ['ROC', 'CCI', 'CMF']:
                    fig.add_hline(y=0, line_dash="dash", line_color="black", row=current_row, col=1, opacity=0.3)
                    
        elif t == 'investor' and has_investor:
            metric = item
            suffix = suffix_map.get(metric, '_Net_Buy_Qty')
            for inv in ['Individual', 'Foreign', 'Institutional']:
                col_name = f"{inv}{suffix}"
                if inv_plot is not None and col_name in inv_plot.columns:
                    fig.add_trace(gr.Scatter(
                        x=inv_plot.index, y=inv_plot[col_name], name=f"{inv} {metric}",
                        mode='lines', line=dict(width=1.5, color=colors_inv[inv]),
                        fill='tozeroy' if 'Net_Buy' in metric else None,
                        opacity=0.6, showlegend=False
                    ), row=current_row, col=1)
            
            if 'Net_Buy' in metric:
                fig.add_hline(y=0, line_dash="dash", line_color="black", opacity=0.3, row=current_row, col=1)
        
        current_row += 1

    # Layout & Scaling
    yaxis_type = "log" if use_log_scale else "linear"
    total_height = 500 + (total_rows - 1) * 150 # Dynamic height based on total_rows
    
    fig.update_layout(
        height=total_height, showlegend=True, 
        xaxis_rangeslider_visible=False, 
        template="plotly_white", margin=dict(l=0, r=0, t=80, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1)
    )
    fig.update_yaxes(type=yaxis_type, row=1, col=1)
    if hide_empty_dates and not df.empty:
        # Construct rangebreaks for all missing dates (weekends + holidays)
        dt_all = pd.date_range(start=df.index.min(), end=df.index.max(), freq='D')
        obs_dates = set(df.index.normalize())
        dt_breaks = [d.strftime('%Y-%m-%d') for d in dt_all if d not in obs_dates]
        if dt_breaks:
            fig.update_xaxes(rangebreaks=[dict(values=dt_breaks)])
        else:
            fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    
    return fig

def create_sector_comparison_chart(df, title="Sector Performance Comparison"):
    """
    섹터별 지수 비교 차트 컴포넌트
    """
    fig = gr.Figure()
    for col in df.columns:
        fig.add_trace(gr.Scatter(x=df.index, y=df[col], name=col, mode='lines', line=dict(width=2)))
    
    fig.update_layout(
        height=500, template="plotly_white", hovermode='x unified',
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1),
        margin=dict(l=0, r=0, t=80, b=0),
        title=title, yaxis_title="Index (Normalized)"
    )
    return fig

def create_price_distribution_chart(series):
    """
    가격 분포 (Box Plot) 컴포넌트
    """
    fig = gr.Figure()
    fig.add_trace(gr.Box(y=series, name='Price Dist', marker_color=ACCENT_BLUE, boxmean='sd'))
    fig.update_layout(height=400, template="plotly_white", margin=dict(l=0, r=0, t=20, b=0))
    return fig

def create_comparison_chart(df, title="Relative Return Comparison"):
    """
    다중 종목/섹터 수익률 비교 차트 (Base=100 정규화)
    """
    fig = gr.Figure()
    for col in df.columns:
        fig.add_trace(gr.Scatter(x=df.index, y=df[col], name=col, mode='lines'))
    
    fig.update_layout(
        height=600, template="plotly_white", hovermode='x unified',
        title=title, yaxis_title="Performance (Base=100)",
        margin=dict(l=0, r=0, t=80, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1)
    )
    return fig

def create_lagged_correlation_chart(lags, correlations, title="Cross-Correlation by Lag"):
    """
    시차(Lag)에 따른 상관계수 변화 차트
    """
    fig = gr.Figure()
    fig.add_trace(gr.Bar(x=lags, y=correlations, name='Correlation', marker_color=ACCENT_BLUE, opacity=0.6))
    fig.add_trace(gr.Scatter(x=lags, y=correlations, mode='lines+markers', name='Trend', line=dict(color=ACCENT_RED)))
    
    fig.update_layout(
        height=400, template="plotly_white", title=title,
        xaxis_title="Lag Offset (Days)", yaxis_title="Correlation Coefficient",
        showlegend=False
    )
    fig.add_vline(x=0, line_dash="dash", line_color="gray")
    return fig

def create_dual_axis_chart(df, price_col, macro_col, title):
    """
    주가와 매크로 지표를 동시에 보여주는 이중 축 차트
    """
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    
    fig.add_trace(
        gr.Scatter(x=df.index, y=df[price_col], name=price_col, line=dict(color=ACCENT_RED, width=2)),
        secondary_y=False,
    )
    
    fig.add_trace(
        gr.Scatter(x=df.index, y=df[macro_col], name=macro_col, line=dict(color=ACCENT_BLUE, width=2, dash='dot')),
        secondary_y=True,
    )
    
    fig.update_layout(
        title_text=title, height=500, template="plotly_white",
        hovermode="x unified", 
        margin=dict(l=0, r=0, t=80, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1)
    )
    
    fig.update_yaxes(title_text=f"<b>{price_col}</b> Price", secondary_y=False)
    fig.update_yaxes(title_text=f"<b>{macro_col}</b> Value", secondary_y=True)
    
    return fig

def render_data_collection_progress():
    """
    데이터 수집용 범용 프로그레스 바 컴포넌트
    """
    import streamlit as st
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    def update_progress(current, total, name):
        percent = int((current / total) * 100) if total > 0 else 0
        progress_bar.progress(percent)
        if current < total:
            status_text.text(f"🚀 수집 중 ({current}/{total}): {name}...")
        else:
            status_text.empty()
            progress_bar.empty()
            
    return update_progress

def render_ai_message(role, content):
    """
    대화창 스타일의 AI 메시지 컴포넌트 (Streamlit Native 스타일 활용)
    """
    with st.chat_message(role, avatar="🪐" if role == "assistant" else "👤"):
        st.markdown(content)

def create_investor_chart(df, metric_type='Net_Buy_Qty', title="Investor Trend"):
    """
    투자자별 수급 동향 차트 (Individual, Foreign, Institutional)
    metric_type: 'Net_Buy_Qty', 'Net_Buy_Amt', 'Vol', 'Buy_Qty', 'Sell_Qty'
    """
    colors = {
        'Individual': '#4CAF50', # Green
        'Foreign': '#2196F3',    # Blue
        'Institutional': '#FF9800' # Orange
    }
    
    fig = gr.Figure()
    
    investors = ['Individual', 'Foreign', 'Institutional']
    
    # Mapping suffix based on metric_type
    suffix_map = {
        'Net_Buy_Qty': '_Net_Buy_Qty',
        'Net_Buy_Amt': '_Net_Buy_Amt',
        'Vol': '_Vol',
        'Buy_Qty': '_Buy_Qty',
        'Sell_Qty': '_Sell_Qty'
    }
    suffix = suffix_map.get(metric_type, '_Net_Buy_Qty')
    
    for inv in investors:
        col_name = f"{inv}{suffix}"
        if col_name in df.columns:
            fig.add_trace(gr.Scatter(
                x=df.index, y=df[col_name], name=inv,
                mode='lines', line=dict(width=2, color=colors[inv]),
                fill='tozeroy' if 'Net_Buy' in metric_type else None,
                opacity=0.5
            ))
            
    # Add horizontal zero line for Net Buy
    if 'Net_Buy' in metric_type:
        fig.add_hline(y=0, line_dash="dash", line_color="black", opacity=0.3)
    
    fig.update_layout(
        height=400, template="plotly_white", hovermode='x unified',
        title=f"{title} ({metric_type.replace('_', ' ')})",
        yaxis_title="Quantity" if "Qty" in metric_type or "Vol" in metric_type else "Amount (millions)",
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1),
        margin=dict(l=0, r=0, t=80, b=0)
    )
    
    return fig

def sync_date_picker(source_key, target_key, state_key, min_date, max_date):
    val = st.session_state[source_key]
    if isinstance(val, tuple) and len(val) == 2:
        valid_val = (max(min_date, val[0]), min(max_date, val[1]))
        st.session_state[state_key] = valid_val
        st.session_state[target_key] = valid_val

@st.dialog("🗓️ 상세 기간 설정", width="medium")
def date_selection_dialog(min_date, max_date, global_state_key, picker_key, slider_key):
    st.markdown("#### :material/event_available: 기간 프리셋 선택")
    import datetime
    today = datetime.date.today()
    c1, c2, c3 = st.columns(3)
    
    def set_preset(days):
        new_start = max(min_date, today - datetime.timedelta(days=days))
        st.session_state[global_state_key] = (new_start, today)
        st.session_state[picker_key] = (new_start, today)
        st.session_state[slider_key] = (new_start, today)
        st.rerun()

    if c1.button("최근 1년", use_container_width=True): set_preset(365)
    if c2.button("최근 3년", use_container_width=True): set_preset(365*3)
    if c3.button("전체 기간", use_container_width=True):
        st.session_state[global_state_key] = (min_date, max_date)
        st.session_state[picker_key] = (min_date, max_date)
        st.session_state[slider_key] = (min_date, max_date)
        st.rerun()

    st.divider()
    st.markdown("#### :material/calendar_month: 날짜 직접 지정")
    
    # Range sync logic
    st.date_input(
        "날짜 범위",
        value=st.session_state[global_state_key],
        min_value=min_date,
        max_value=max_date,
        key=picker_key,
        on_change=sync_date_picker,
        args=(picker_key, slider_key, global_state_key, min_date, max_date)
    )
    
    st.slider(
        "슬라이더로 조절",
        min_value=min_date,
        max_value=max_date,
        value=st.session_state[global_state_key],
        format="YYYY-MM-DD",
        key=slider_key,
        on_change=sync_date_picker,
        args=(slider_key, picker_key, global_state_key, min_date, max_date)
    )
    
    if st.button("설정 완료", type="primary", use_container_width=True):
        st.rerun()

def render_date_range_picker(min_date, max_date, key_prefix, default_days=250):
    """
    사이드바에 콤팩트한 날짜 표시 버튼을 렌더링하고, 클릭 시 상세 설정 팝업을 띄움
    """
    global_state_key = "global_shared_date_range"
    picker_key = f"{key_prefix}_picker_widget"
    slider_key = f"{key_prefix}_slider_widget"
    
    import datetime
    
    # 1. 전역 세션 상태 초기화
    if global_state_key not in st.session_state:
        default_range = (max_date - datetime.timedelta(days=default_days), max_date)
        default_range = (max(min_date, default_range[0]), max_date)
        st.session_state[global_state_key] = default_range
        
    curr_range = st.session_state[global_state_key]
    
    # 사이드바 버튼 표시
    start_str = curr_range[0].strftime('%Y-%m-%d')
    end_str = curr_range[1].strftime('%Y-%m-%d')
    
    st.sidebar.markdown("#### :material/calendar_today: 데이터 조회 기간")
    st.sidebar.info(f"{start_str} ~ {end_str}")
    if st.sidebar.button("기간 변경", icon=":material/calendar_today:", use_container_width=True):
        date_selection_dialog(min_date, max_date, global_state_key, picker_key, slider_key)
    
    return curr_range
