"""
Strategy Visualization — Plotly chart builders for backtest results.
"""

import pandas as pd
import plotly.graph_objects as go
from typing import List, Optional

def build_strategy_chart(df: pd.DataFrame, result: dict, ticker_name: str) -> go.Figure:
    """Candlestick + signal markers."""
    fig = go.Figure()

    # Candlestick
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"],
        name=ticker_name,
        increasing_line_color="#26a69a",
        decreasing_line_color="#ef5350",
        showlegend=False
    ))

    buy_dates  = result["buy_signal"][result["buy_signal"]].index
    sell_dates = result["sell_signal"][result["sell_signal"]].index
    dca_dates  = result.get("dca_signal", pd.Series(dtype=bool))
    dca_dates  = dca_dates[dca_dates].index if not dca_dates.empty else []

    if len(buy_dates):
        prices = df.loc[buy_dates, "Low"].values * 0.98
        fig.add_trace(go.Scatter(
            x=buy_dates, y=prices, mode="markers",
            marker=dict(symbol="triangle-up", size=12, color="#FFD700"), # Gold
            name="매수 시그널"
        ))
    if len(dca_dates):
        prices = df.loc[dca_dates, "Low"].values * 0.96
        fig.add_trace(go.Scatter(
            x=dca_dates, y=prices, mode="markers",
            marker=dict(symbol="circle", size=8, color="#FF9800"), # Orange
            name="DCA 매수"
        ))
    if len(sell_dates):
        prices = df.loc[sell_dates, "High"].values * 1.02
        fig.add_trace(go.Scatter(
            x=sell_dates, y=prices, mode="markers",
            marker=dict(symbol="triangle-down", size=12, color="#9C27B0"), # Purple
            name="매도 시그널"
        ))

    fig.update_layout(
        height=400, margin=dict(l=0, r=0, t=20, b=0),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02)
    )
    return fig


def build_pnl_chart(pv_df: pd.DataFrame, initial_cash: float) -> go.Figure:
    """Cumulative return + individual trade P&L timeline + Daily % Delta."""
    if pv_df.empty:
        return go.Figure()

    pv = pv_df["portfolio_value"]
    cum_return = (pv / initial_cash - 1) * 100
    daily_delta = pv.pct_change().fillna(0) * 100

    fig = go.Figure()
    # 1. Cumulative Return Line
    fig.add_trace(go.Scatter(
        x=pv.index, y=cum_return,
        mode="lines", name="누적 수익률 (%)",
        line=dict(color="#42a5f5", width=2.5),
        fill="tozeroy",
        fillcolor="rgba(66,165,245,0.05)"
    ))

    # 2. Daily Delta (%) - New secondary axis
    fig.add_trace(go.Scatter(
        x=daily_delta.index, y=daily_delta,
        mode="lines", name="일별 변동(%)",
        line=dict(color="#9e9e9e", width=1, dash="dot"),
        yaxis="y3",
        opacity=0.6
    ))

    # 3. Daily P&L bars (absolute currency)
    daily_pnl = pv.diff().fillna(0)
    colors = ["#26a69a" if v >= 0 else "#ef5350" for v in daily_pnl]
    fig.add_trace(go.Bar(
        x=daily_pnl.index, y=daily_pnl,
        name="일별 손익(원)",
        marker_color=colors,
        yaxis="y2",
        opacity=0.3
    ))

    fig.update_layout(
        height=350,
        margin={"l": 0, "r": 0, "t": 30, "b": 0},
        yaxis={"title": "누적 수익률 (%)", "titlefont": {"color": "#42a5f5"}, "tickfont": {"color": "#42a5f5"}},
        yaxis2={"title": "일별 손익(원)", "overlaying": "y", "side": "right", "showgrid": False},
        yaxis3={"title": "변동(%)", "overlaying": "y", "side": "right", "anchor": "free", "position": 1.0, "showgrid": False, "tickfont": {"size": 10}},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.05, "font": {"size": 10}},
        barmode="relative",
        template="plotly_white",
        hovermode="x unified"
    )
    return fig


def build_trade_step_chart(trades_df: pd.DataFrame, initial_cash: float) -> go.Figure:
    """Asset growth plotted by trade sequence index."""
    if trades_df.empty:
        return go.Figure()

    vals = [initial_cash] + trades_df["portfolio_value"].tolist()
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(range(len(vals))), y=vals,
        mode="lines+markers",
        line=dict(color="#FFD700", width=3, shape="hv"),
        name="자산 변화 (거래별)",
        marker=dict(size=6)
    ))

    fig.update_layout(
        height=300, 
        margin={"l": 0, "r": 0, "t": 30, "b": 0},
        title={"text": "거래회차별 자산 추이", "font": {"size": 14}},
        xaxis={"title": "거래 회차"},
        yaxis={"title": "자산 총액 (원)"}
    )
    return fig


def build_return_dist_chart(trade_returns: List[float]) -> go.Figure:
    """Histogram of individual trade returns."""
    if not trade_returns:
        return go.Figure()

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=trade_returns,
        nbinsx=20,
        marker_color="#26a69a",
        opacity=0.7,
        name="수익률 분포"
    ))

    # Add a vertical line at 0
    fig.add_vline(x=0, line_dash="dash", line_color="white", opacity=0.5)

    fig.update_layout(
        height=300,
        margin={"l": 0, "r": 0, "t": 30, "b": 0},
        title={"text": "개별 거래 수익률 분포 (%)", "font": {"size": 14}},
        xaxis={"title": "수익률 (%)"},
        yaxis={"title": "빈도 (건)"}
    )
    return fig
