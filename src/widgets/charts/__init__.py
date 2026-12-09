"""
Chart widget functions — Plotly chart builders for the dashboard.
Moved from src/ui/components.py.
"""

import plotly.graph_objects as gr
from plotly.subplots import make_subplots
import pandas as pd
import streamlit as st

from src.shared.constants.colors import ACCENT_BLUE, ACCENT_RED


def create_ohlcv_chart(df, title, use_log_scale=False, indicator_visibility=None,
                       indicator_config=None, investor_df=None, active_subplots=None,
                       hide_empty_dates=True):
    """
    OHLCV 캔들스틱, 동적 지표 및 투자자 수급 서브플롯 통합 차트 (고도화 버전)
    """
    if indicator_visibility is None: indicator_visibility = {}
    if indicator_config is None: indicator_config = []
    if active_subplots is None: active_subplots = []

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

    fig.add_trace(gr.Candlestick(
        x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'],
        name='OHLC', increasing_line_color=ACCENT_RED, decreasing_line_color=ACCENT_BLUE
    ), row=1, col=1)

    for ind in overlays:
        col_name = ind['id']
        is_bollinger = ind['type'] == 'Bollinger'
        if is_bollinger or col_name in df.columns:
            if is_bollinger:
                for suffix, color_adj in [('_upper', 0.8), ('_lower', 0.8), ('_mid', 1)]:
                    full_col = f"{col_name}{suffix}"
                    if full_col in df.columns:
                        fig.add_trace(gr.Scatter(
                            x=df.index, y=df[full_col], name=f"{ind['name']}{suffix}",
                            line=dict(color=ind.get('color', '#000000'), width=1 if suffix != '_mid' else 2,
                                      dash='dash' if suffix != '_mid' else None),
                            opacity=color_adj
                        ), row=1, col=1)
            else:
                fig.add_trace(gr.Scatter(
                    x=df.index, y=df[col_name], name=ind['name'],
                    line=dict(color=ind.get('color', '#000000'), width=1.5)
                ), row=1, col=1)

    fig.add_trace(gr.Bar(
        x=df.index, y=df['Volume'], name='Volume',
        marker_color=ACCENT_BLUE, opacity=0.4, showlegend=False
    ), row=2, col=1)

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

    yaxis_type = "log" if use_log_scale else "linear"
    total_height = 500 + (total_rows - 1) * 150

    fig.update_layout(
        height=total_height, showlegend=True,
        xaxis_rangeslider_visible=False,
        template="plotly_white", margin=dict(l=0, r=0, t=80, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1)
    )
    fig.update_yaxes(type=yaxis_type, row=1, col=1)
    if hide_empty_dates and not df.empty:
        dt_all = pd.date_range(start=df.index.min(), end=df.index.max(), freq='D')
        obs_dates = set(df.index.normalize())
        dt_breaks = [d.strftime('%Y-%m-%d') for d in dt_all if d not in obs_dates]
        if dt_breaks:
            fig.update_xaxes(rangebreaks=[dict(values=dt_breaks)])
        else:
            fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])

    return fig


def create_sector_comparison_chart(df, title="Sector Performance Comparison"):
    """섹터별 지수 비교 차트"""
    fig = gr.Figure()
    for col in df.columns:
        fig.add_trace(gr.Scatter(x=df.index, y=df[col], name=col, mode='lines', line=dict(width=2)))
    fig.update_layout(
        height=500, template="plotly_white", hovermode='x unified',
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1),
        margin=dict(l=0, r=0, t=80, b=0), title=title, yaxis_title="Index (Normalized)"
    )
    return fig


def create_price_distribution_chart(series):
    """가격 분포 (Box Plot) 컴포넌트"""
    fig = gr.Figure()
    fig.add_trace(gr.Box(y=series, name='Price Dist', marker_color=ACCENT_BLUE, boxmean='sd'))
    fig.update_layout(height=400, template="plotly_white", margin=dict(l=0, r=0, t=20, b=0))
    return fig


def create_comparison_chart(df, title="Relative Return Comparison"):
    """다중 종목/섹터 수익률 비교 차트 (Base=100 정규화)"""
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
    """시차(Lag)에 따른 상관계수 변화 차트"""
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
    """주가와 매크로 지표를 동시에 보여주는 이중 축 차트"""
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


def create_investor_chart(df, metric_type='Net_Buy_Qty', title="Investor Trend"):
    """투자자별 수급 동향 차트"""
    colors = {
        'Individual': '#4CAF50',
        'Foreign': '#2196F3',
        'Institutional': '#FF9800'
    }
    fig = gr.Figure()
    suffix_map = {
        'Net_Buy_Qty': '_Net_Buy_Qty',
        'Net_Buy_Amt': '_Net_Buy_Amt',
        'Vol': '_Vol',
        'Buy_Qty': '_Buy_Qty',
        'Sell_Qty': '_Sell_Qty'
    }
    suffix = suffix_map.get(metric_type, '_Net_Buy_Qty')

    for inv in ['Individual', 'Foreign', 'Institutional']:
        col_name = f"{inv}{suffix}"
        if col_name in df.columns:
            fig.add_trace(gr.Scatter(
                x=df.index, y=df[col_name], name=inv,
                mode='lines', line=dict(width=2, color=colors[inv]),
                fill='tozeroy' if 'Net_Buy' in metric_type else None,
                opacity=0.5
            ))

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
