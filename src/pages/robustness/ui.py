"""
Robustness report page: one strategy on one stock, checked against a same-exposure
benchmark, bootstrap intervals, market regimes, parameter sensitivity and walk-forward.
Plain report layout: headings, short text, tables.
"""

from datetime import timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_pipeline.loader import load_macro_data, load_ohlcv, get_macro_col
from src.entities.robustness.report import formatted_table, run_report, to_markdown
from src.entities.strategy.engine import (
    DEFAULT_COMMISSION_RATE, DEFAULT_SELL_TAX_RATE, backtest_kwargs_from_strategy, prepare_strategy_data,
)
from src.entities.strategy.repository import list_strategies_with_defs
from src.shared.constants.stocks import MAJOR_KOSPI_STOCKS


def _sidebar():
    st.sidebar.markdown("### 보고서 설정")
    strategies = list_strategies_with_defs()
    if not strategies:
        st.sidebar.warning("저장된 전략이 없습니다. 전략 수립 페이지에서 먼저 저장하세요.")
        return None
    names = [s["name"] for s in strategies]
    strat = strategies[names.index(st.sidebar.selectbox("전략", names, key="rb_strategy"))]
    labels = [f"{s['Name']} ({s['Code']})" for s in MAJOR_KOSPI_STOCKS]
    stock = MAJOR_KOSPI_STOCKS[labels.index(st.sidebar.selectbox("종목", labels, key="rb_stock"))]

    px = load_ohlcv(stock["Code"])
    if px is None or px.empty:
        st.sidebar.error("이 종목의 가격 데이터가 없습니다.")
        return None
    first, last = px.index.min().date(), px.index.max().date()
    c1, c2 = st.sidebar.columns(2)
    start = c1.date_input("시작", value=max(first, last - timedelta(days=365 * 10)), min_value=first, max_value=last,
                          key="rb_start")
    end = c2.date_input("끝", value=last, min_value=first, max_value=last, key="rb_end")

    with st.sidebar.expander("세부 설정", expanded=False):
        cash = st.number_input("초기 자금(원)", value=10_000_000, step=1_000_000, key="rb_cash")
        execution = st.selectbox("체결 시점", ["next_open", "close"], key="rb_exec",
                                 format_func=lambda e: {"next_open": "다음 날 시가", "close": "신호 당일 종가"}[e])
        fee = st.number_input("수수료(%)", value=DEFAULT_COMMISSION_RATE * 100, step=0.005, format="%.3f", key="rb_fee") / 100
        tax = st.number_input("매도세(%)", value=DEFAULT_SELL_TAX_RATE * 100, step=0.01, format="%.2f", key="rb_tax") / 100
        cash_rate = st.number_input("현금 이자(연 %)", value=0.0, step=0.25, format="%.2f", key="rb_cash_rate",
                                    help="전략과 같은 비중 보유 기준선의 현금에 모두 적용합니다.") / 100
        train = st.number_input("워크포워드 학습 기간(거래일)", value=504, min_value=120, step=21, key="rb_train")
        test = st.number_input("워크포워드 검증 기간(거래일)", value=126, min_value=21, step=21, key="rb_test")
        level = st.selectbox("신뢰구간", [0.90, 0.95, 0.80], key="rb_level", format_func=lambda x: f"{x * 100:.0f}%")
    return dict(strategy=strat, stock=stock, start=start, end=end, cash=cash, execution=execution, fee=fee, tax=tax,
                cash_rate=cash_rate, train=int(train), test=int(test), level=float(level))


def _equity_chart(equity: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    styles = [dict(color="#1f4e79", width=2), dict(color="#7f7f7f", width=1.5, dash="dash"),
              dict(color="#bfbfbf", width=1.2)]
    base = equity.iloc[0]
    for col, style in zip(equity.columns, styles):
        fig.add_trace(go.Scatter(x=equity.index, y=equity[col] / base[col] * 100, name=col, line=style))
    fig.update_layout(template="plotly_white", height=360, margin=dict(l=10, r=10, t=10, b=10),
                      yaxis_title="시작 = 100", legend=dict(orientation="h", y=1.08, x=0), hovermode="x unified")
    return fig


def render_robustness_page():
    cfg = _sidebar()
    st.markdown("## 강건성 보고서")
    st.caption("한 전략을 한 종목에서 여러 방법으로 점검합니다: 같은 비중 보유와의 비교, 신뢰구간, 시장 국면별 성과, "
               "파라미터 민감도, 워크포워드 검증.")
    if cfg is None:
        return
    if st.button("보고서 생성", type="primary", key="rb_run"):
        s_def = cfg["strategy"]["def"]
        kw = backtest_kwargs_from_strategy(s_def, initial_cash=cfg["cash"], commission_rate=cfg["fee"],
                                           sell_tax_rate=cfg["tax"], execution=cfg["execution"])
        with st.spinner("백테스트와 점검을 실행하는 중입니다 (10~30초)"):
            df, _ = prepare_strategy_data(cfg["stock"]["Code"], cfg["start"], cfg["end"])
            if df is None or len(df) < 60:
                st.error("선택한 기간의 데이터가 부족합니다.")
                return
            kospi = load_macro_data("KOSPI")
            index_close = None
            if kospi is not None and not kospi.empty:
                index_close = kospi[get_macro_col(kospi)].dropna()
            st.session_state["rb_report"] = run_report(
                df, {**s_def, "name": cfg["strategy"]["name"]}, kw,
                stock_label=f"{cfg['stock']['Name']} ({cfg['stock']['Code']})", index_close=index_close,
                train_days=cfg["train"], test_days=cfg["test"], ci_level=cfg["level"], cash_rate=cfg["cash_rate"])

    rep = st.session_state.get("rb_report")
    if not rep:
        st.write("왼쪽에서 전략과 종목을 고른 뒤 '보고서 생성'을 누르세요.")
        return

    st.markdown(f"### {rep['title']}")
    st.write(f"기간 {rep['period'][0]} ~ {rep['period'][1]} ({rep['days']}거래일)")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("**전략**")
        st.markdown(rep["rules"])
    with c2:
        st.markdown("**설정**")
        st.table(pd.DataFrame({"항목": list(rep["settings"]), "값": list(rep["settings"].values())}).set_index("항목"))

    for i, sec in enumerate(rep["sections"]):
        st.markdown(f"#### {sec['title']}")
        st.write(sec["text"])
        if "table" in sec:
            st.dataframe(formatted_table(sec), hide_index=True, use_container_width=True)
        if sec["key"] == "summary":
            st.plotly_chart(_equity_chart(rep["equity"]), use_container_width=True)
        if sec["key"] == "sensitivity" and "detail" in sec:
            with st.expander("민감도 전체 결과"):
                d = sec["detail"].rename(columns={"parameter": "파라미터", "value": "값", "total_return": "총수익률(%)",
                                                  "sharpe": "샤프", "max_drawdown": "최대낙폭(%)", "n_exits": "청산 횟수",
                                                  "exposure_pct": "투자 비중(%)"})
                st.dataframe(d.drop(columns=["base_value", "is_base"]), hide_index=True, use_container_width=True)

    st.markdown("#### 참고")
    for n in rep["notes"]:
        st.write(f"- {n}")
    st.download_button("보고서 내려받기 (Markdown)", to_markdown(rep).encode("utf-8"),
                       file_name="robustness_report.md", mime="text/markdown")
