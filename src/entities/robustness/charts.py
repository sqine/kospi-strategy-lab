"""
Charts for the robustness report. One chart per section, same visual language:
blue = strategy, orange = same-exposure buy-and-hold, thin gray = full buy-and-hold
(reference only). White background, hairline grid, no decoration. Every chart sits
next to a table with the same numbers.
"""

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.shared.palette import CATEGORICAL, GRID, INK, REFERENCE

STRATEGY, BENCH = CATEGORICAL[0], CATEGORICAL[1]
FONT = dict(size=12, color=INK)


def _style(fig: go.Figure, height: int, legend: bool = True, top: int = 0) -> go.Figure:
    fig.update_layout(template="plotly_white", height=height, font=FONT, showlegend=legend,
                      margin=dict(l=10, r=10, t=top or (30 if legend else 10), b=10), hovermode="closest",
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title=None),
                      bargap=0.35, bargroupgap=0.08)
    fig.update_xaxes(showgrid=False, linecolor="#cfcfcf", ticks="")
    fig.update_yaxes(gridcolor=GRID, gridwidth=1, zeroline=True, zerolinecolor="#bdbdbd", zerolinewidth=1)
    return fig


def equity_chart(equity: pd.DataFrame) -> go.Figure:
    """Growth of 100 (top) and drawdown (bottom), shared dates."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.05)
    grown = equity.apply(lambda s: s.dropna() / s.dropna().iloc[0] * 100)
    lo, hi = float(grown.min().min()), float(grown.max().max())
    ticks = [v for v in (10, 25, 50, 75, 100, 150, 200, 300, 500, 800, 1000, 1500, 2000, 3000, 5000, 10000)
             if lo * 0.9 <= v <= hi * 1.1]
    colors = [STRATEGY, BENCH, REFERENCE]
    widths = [2, 2, 1.2]
    for col, color, w in zip(equity.columns, colors, widths):
        s = equity[col].dropna()
        idx = s / s.iloc[0] * 100
        dd = (s / s.cummax() - 1) * 100
        fig.add_trace(go.Scatter(x=idx.index, y=idx, name=col, line=dict(color=color, width=w),
                                 hovertemplate="%{x|%Y-%m-%d}  %{y:.1f}<extra>" + col + "</extra>"), 1, 1)
        if color != REFERENCE:
            fig.add_trace(go.Scatter(x=dd.index, y=dd, name=col, showlegend=False, line=dict(color=color, width=1.5),
                                     hovertemplate="%{x|%Y-%m-%d}  낙폭 %{y:.1f}%<extra>" + col + "</extra>"), 2, 1)
    # log scale: full buy-and-hold can grow 8x while the strategy is near 100
    fig.update_yaxes(title_text="시작 = 100 (로그)", type="log", tickvals=ticks, minor=dict(showgrid=False),
                     row=1, col=1)
    fig.update_yaxes(title_text="낙폭 (%)", row=2, col=1)
    fig = _style(fig, 430)
    fig.update_layout(hovermode="x unified")
    return fig


def ci_chart(data: Dict[str, Any]) -> Optional[go.Figure]:
    """Bootstrap distribution of excess annual return, with the interval and zero marked."""
    samples = data.get("samples")
    if samples is None or len(samples) == 0:
        return None
    x = np.asarray(samples) * 100
    lo, hi, est = data["low"] * 100, data["high"] * 100, data["estimate"] * 100
    fig = go.Figure()
    fig.add_vrect(x0=lo, x1=hi, fillcolor=STRATEGY, opacity=0.08, line_width=0)
    fig.add_trace(go.Histogram(x=x, nbinsx=50, marker=dict(color=STRATEGY, line=dict(color="white", width=1)),
                               name="재표본", hovertemplate="%{x}%: %{y}회<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=INK, width=1))
    fig.add_vline(x=est, line=dict(color=INK, width=1.5, dash="dot"))
    level = f"{data.get('level', 0.9) * 100:.0f}% 구간"
    fig.add_annotation(x=est, y=1, yref="paper", yanchor="bottom", showarrow=False,
                       text=f"추정치 {est:+.1f}% (점선) · {level} {lo:+.1f}% ~ {hi:+.1f}% (음영) · 0 (실선)",
                       font=dict(size=11, color=INK))
    fig.update_xaxes(title_text="같은 비중 보유 대비 초과 연수익률 (%)", ticksuffix="%")
    fig.update_yaxes(title_text="재표본 수")
    return _style(fig, 300, legend=False, top=34)


def regime_chart(reg: pd.DataFrame) -> go.Figure:
    """Annual return by market regime, strategy vs same-exposure buy-and-hold."""
    labels = [f"{r} ({s * 100:.0f}%)" for r, s in zip(reg["regime"], reg["share"])]
    fig = go.Figure()
    for col, name, color in [("strategy_ann_return", "전략", STRATEGY), ("bench_ann_return", "같은 비중 보유", BENCH)]:
        fig.add_trace(go.Bar(x=labels, y=reg[col] * 100, name=name, marker=dict(color=color, cornerradius=4),
                             hovertemplate="%{x}<br>" + name + " %{y:+.1f}%<extra></extra>"))
    fig.update_yaxes(title_text="연수익률 (%)", ticksuffix="%")
    fig.update_xaxes(title_text="국면 (전체 기간 중 비중)")
    return _style(fig, 320)


def sensitivity_chart(detail: pd.DataFrame) -> Optional[go.Figure]:
    """Total return as each threshold moves; the current value is the hollow marker."""
    if detail is None or detail.empty:
        return None
    params = list(dict.fromkeys(detail["parameter"]))[:8]
    ncols = min(len(params), 4)
    nrows = int(np.ceil(len(params) / ncols))
    fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=params, shared_yaxes=True,
                        horizontal_spacing=0.04, vertical_spacing=0.18)
    for i, p in enumerate(params):
        g = detail[detail["parameter"] == p].sort_values("value")
        r, c = i // ncols + 1, i % ncols + 1
        fig.add_trace(go.Scatter(x=g["value"], y=g["total_return"], mode="lines+markers", showlegend=False,
                                 line=dict(color=STRATEGY, width=2), marker=dict(size=8, color=STRATEGY),
                                 hovertemplate=p + " = %{x:g}<br>총수익률 %{y:+.1f}%<extra></extra>"), r, c)
        b = g[g["is_base"]]
        fig.add_trace(go.Scatter(x=b["value"], y=b["total_return"], mode="markers", showlegend=False,
                                 marker=dict(size=13, color="white", line=dict(color=INK, width=2)),
                                 hovertemplate="현재 값 %{x:g}<br>총수익률 %{y:+.1f}%<extra></extra>"), r, c)
    fig.update_annotations(font=dict(size=11, color=INK))
    fig.update_yaxes(ticksuffix="%")
    fig.update_yaxes(title_text="총수익률", col=1)
    return _style(fig, 260 * nrows, legend=False, top=40)


def walk_forward_chart(folds: pd.DataFrame) -> go.Figure:
    """Sharpe on each training window vs the following test window."""
    labels = [str(t)[:7] for t in folds["test_start"]]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels, y=folds["is_sharpe"], name="학습 구간", marker=dict(color=REFERENCE, cornerradius=4),
                         hovertemplate="%{x}<br>학습 샤프 %{y:.2f}<extra></extra>"))
    fig.add_trace(go.Bar(x=labels, y=folds["oos_sharpe"], name="검증 구간", marker=dict(color=STRATEGY, cornerradius=4),
                         hovertemplate="%{x}<br>검증 샤프 %{y:.2f}<extra></extra>"))
    fig.update_yaxes(title_text="샤프")
    fig.update_xaxes(title_text="검증 구간 시작")
    return _style(fig, 320)


def section_chart(section: Dict[str, Any]) -> Optional[go.Figure]:
    key, data = section.get("key"), section.get("data")
    if key == "ci" and data:
        return ci_chart(data)
    if key == "regime" and data is not None:
        return regime_chart(data)
    if key == "sensitivity" and section.get("detail") is not None:
        return sensitivity_chart(section["detail"])
    if key == "walk_forward" and data is not None:
        return walk_forward_chart(data)
    return None


BOX_CSS = (
    ".rb-concl{border:1px solid #d6e4f5;background:#f5f9fe;border-radius:6px;padding:14px 18px;margin:8px 0 20px}"
    ".rb-concl b{display:block;font-size:14px;margin-bottom:6px;color:#1f3b5c}"
    ".rb-concl ul{margin:0;padding-left:18px}.rb-concl li{margin:3px 0;line-height:1.6}"
    ".rb-boxes{display:flex;flex-wrap:wrap;gap:10px;margin:8px 0 14px}"
    ".rb-box{flex:1 1 150px;border:1px solid #e3e3e3;border-radius:6px;padding:10px 14px;background:#fff}"
    ".rb-box .l{font-size:12px;color:#6b6b6b}.rb-box .v{font-size:20px;font-weight:600;color:#262626;margin:2px 0}"
    ".rb-box .n{font-size:12px;color:#8a8a8a}"
)


def conclusion_html(lines) -> str:
    import html
    if not lines:
        return ""
    items = "".join(f"<li>{html.escape(x)}</li>" for x in lines)
    return f"<div class='rb-concl'><b>결론</b><ul>{items}</ul></div>"


def highlights_html(highlights) -> str:
    """Key figures of a section as a row of boxes."""
    import html
    if not highlights:
        return ""
    boxes = "".join(
        f"<div class='rb-box'><div class='l'>{html.escape(h['label'])}</div>"
        f"<div class='v'>{html.escape(str(h['value']))}</div>"
        f"<div class='n'>{html.escape(h.get('note') or '')}&nbsp;</div></div>" for h in highlights)
    return f"<div class='rb-boxes'>{boxes}</div>"


def report_html(report: Dict[str, Any]) -> str:
    """Standalone HTML report: the same text, tables and charts as the page."""
    import html
    from src.entities.robustness.report import formatted_table

    def table(df: pd.DataFrame) -> str:
        return df.to_html(index=False, border=0, classes="t", escape=True)

    from plotly.offline import get_plotlyjs_version
    # jsDelivr instead of cdn.plot.ly: also allowed in sandboxed previews
    plotly_src = f"https://cdn.jsdelivr.net/npm/plotly.js-dist-min@{get_plotlyjs_version()}/plotly.min.js"

    def figure(fig, first):
        return fig.to_html(full_html=False, include_plotlyjs=plotly_src if first else False,
                           config={"displaylogo": False, "responsive": True})

    parts = [f"<h1>{html.escape(report['title'])}</h1>",
             f"<p class='m'>기간 {report['period'][0]} ~ {report['period'][1]} ({report['days']}거래일)</p>",
             conclusion_html(report.get("conclusion")),
             "<h2>전략</h2>", "<pre>" + html.escape(report["rules"].replace("**", "")) + "</pre>",
             "<h2>설정</h2>", table(pd.DataFrame({"항목": list(report["settings"]),
                                               "값": [str(v) for v in report["settings"].values()]}))]
    first = True
    for s in report["sections"]:
        parts += [f"<h2>{html.escape(s['title'])}</h2>", highlights_html(s.get("highlights")),
                  f"<p>{html.escape(s['text'])}</p>"]
        fig = equity_chart(report["equity"]) if s["key"] == "summary" else section_chart(s)
        if fig is not None:
            parts.append(figure(fig, first))
            first = False
        if "table" in s:
            parts.append(table(formatted_table(s)))
    parts += ["<h2>참고</h2>", "<ul>" + "".join(f"<li>{html.escape(n)}</li>" for n in report["notes"]) + "</ul>"]
    css = ("body{font-family:-apple-system,'Apple SD Gothic Neo','Noto Sans KR',sans-serif;color:#3c3c3c;"
           "max-width:960px;margin:40px auto;padding:0 20px;line-height:1.6}h1{font-size:24px;margin-bottom:4px}"
           "h2{font-size:18px;margin-top:36px;border-bottom:1px solid #e5e5e5;padding-bottom:6px}.m{color:#777}"
           "pre{white-space:pre-wrap;font-family:inherit;background:#fafafa;padding:12px;border:1px solid #eee}"
           "table.t{border-collapse:collapse;font-size:13px;margin:12px 0;width:100%}"
           "table.t th,table.t td{border-bottom:1px solid #eee;padding:6px 8px;text-align:left}"
           "table.t th{color:#555;font-weight:600}" + BOX_CSS)
    return (f"<!DOCTYPE html><html lang='ko'><head><meta charset='utf-8'><title>{html.escape(report['title'])}</title>"
            f"<style>{css}</style></head><body>{''.join(parts)}</body></html>")
