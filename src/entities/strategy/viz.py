"""
Backtest result charts for the Strategy Builder (and comparison drill-downs).
Same visual language as the robustness report: blue = strategy, orange = sells,
gray = buy & hold reference, white background, hairline grid, one y-axis per panel.
"""

from typing import List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.shared.palette import CATEGORICAL, GRID, INK, REFERENCE

BLUE, ORANGE = CATEGORICAL[0], CATEGORICAL[1]


def _style(fig: go.Figure, height: int, legend: bool = True) -> go.Figure:
    fig.update_layout(template="plotly_white", height=height, font=dict(size=12, color=INK), showlegend=legend,
                      margin=dict(l=10, r=10, t=30 if legend else 10, b=10),
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title=None))
    fig.update_xaxes(showgrid=False, linecolor="#cfcfcf")
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def build_strategy_chart(df: pd.DataFrame, result: dict, ticker_name: str) -> go.Figure:
    """Close price with the trades that were actually filled (not raw signal days)."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["Close"], name=f"{ticker_name} 종가", line=dict(color=REFERENCE, width=1.2),
                             hovertemplate="%{x|%Y-%m-%d}  %{y:,.0f}원<extra></extra>"))
    trades = result.get("trades", pd.DataFrame())
    if trades is not None and not trades.empty:
        act = trades["action"].astype(str)
        groups = [
            ("매수", act.str.startswith("BUY") & ~act.str.contains("DCA"), "triangle-up", BLUE),
            ("적립 매수", act.str.contains("DCA"), "circle", BLUE),
            ("매도", act.str.startswith("SELL") | act.str.startswith("COVER"), "triangle-down", ORANGE),
            ("공매도", act.str.startswith("SHORT"), "triangle-down", INK),
        ]
        for name, mask, symbol, color in groups:
            t = trades[mask]
            if t.empty:
                continue
            fig.add_trace(go.Scatter(
                x=t.index, y=t["price"], mode="markers", name=f"{name} ({len(t)})",
                marker=dict(symbol=symbol, size=10 if symbol != "circle" else 7, color=color,
                            line=dict(color="white", width=1)),
                customdata=np.stack([t["qty"], act[mask]], axis=-1),
                hovertemplate="%{x|%Y-%m-%d}  %{customdata[1]} %{customdata[0]}주 @ %{y:,.0f}원<extra></extra>"))
    fig.update_yaxes(title_text="원", tickformat=",")
    return _style(fig, 400)


def build_pnl_chart(pv_df: pd.DataFrame, initial_cash: float, price: pd.Series = None) -> go.Figure:
    """Cumulative return (strategy vs buy & hold of the same stock) with drawdowns below."""
    if pv_df is None or pv_df.empty:
        return go.Figure()
    pv = pv_df["portfolio_value"]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.05)
    series = [("전략", pv / initial_cash, BLUE, 2)]
    if price is not None and len(price.dropna()):
        p = price.reindex(pv.index).ffill().dropna()
        series.append(("전액 보유 (비용 제외)", p / p.iloc[0], REFERENCE, 1.2))
    for name, growth, color, width in series:
        ret = (growth - 1) * 100
        dd = (growth / growth.cummax() - 1) * 100
        fig.add_trace(go.Scatter(x=ret.index, y=ret, name=name, line=dict(color=color, width=width),
                                 hovertemplate="%{x|%Y-%m-%d}  %{y:+.1f}%<extra>" + name + "</extra>"), 1, 1)
        fig.add_trace(go.Scatter(x=dd.index, y=dd, name=name, showlegend=False, line=dict(color=color, width=1.2),
                                 hovertemplate="%{x|%Y-%m-%d}  낙폭 %{y:.1f}%<extra>" + name + "</extra>"), 2, 1)
    fig.add_hline(y=0, line=dict(color="#bdbdbd", width=1), row=1, col=1)
    fig.update_yaxes(title_text="누적 수익률", ticksuffix="%", row=1, col=1)
    fig.update_yaxes(title_text="낙폭", ticksuffix="%", row=2, col=1)
    fig = _style(fig, 420)
    fig.update_layout(hovermode="x unified")
    return fig


def build_trade_step_chart(trades_df: pd.DataFrame, initial_cash: float) -> go.Figure:
    """Account value after each fill, by fill number."""
    if trades_df is None or trades_df.empty:
        return go.Figure()
    vals = [initial_cash] + trades_df["portfolio_value"].tolist()
    fig = go.Figure(go.Scatter(x=list(range(len(vals))), y=vals, mode="lines+markers", name="자산",
                               line=dict(color=BLUE, width=2, shape="hv"), marker=dict(size=6, color=BLUE),
                               hovertemplate="%{x}번째 체결 후  %{y:,.0f}원<extra></extra>"))
    fig.add_hline(y=initial_cash, line=dict(color=REFERENCE, width=1))
    fig.update_xaxes(title_text="체결 순번")
    fig.update_yaxes(title_text="자산 (원)", tickformat=",")
    return _style(fig, 300, legend=False)


def build_return_dist_chart(trade_returns: List[float]) -> go.Figure:
    """Histogram of exit returns after costs (against average cost)."""
    if not trade_returns:
        return go.Figure()
    fig = go.Figure(go.Histogram(x=trade_returns, nbinsx=20, marker=dict(color=BLUE, line=dict(color="white", width=1)),
                                 hovertemplate="%{x}%: %{y}건<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=INK, width=1))
    fig.update_xaxes(title_text="청산 수익률 (비용 반영, 평균 단가 대비)", ticksuffix="%")
    fig.update_yaxes(title_text="건수")
    return _style(fig, 300, legend=False)
