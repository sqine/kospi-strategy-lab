"""
Strategy Builder UI Page.
Migrated from src/ui/strategy_page.py with updated imports to FSD structure.
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import json
import glob
import plotly.graph_objects as go
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple


from src.entities.strategy.describe import describe_condition
from src.agents.tools.strategy_tools import (
    STRATEGY_READ_ONLY_TOOLS,
    STRATEGY_SYSTEM_RULES,
    build_strategy_tool_declarations,
    create_strategy_tool_executor,
    describe_strategy_action,
    make_strategy_validator,
)
from src.entities.strategy.engine import (
    DEFAULT_COMMISSION_RATE,
    DEFAULT_SELL_TAX_RATE,
    backtest_kwargs_from_strategy,
)
from src.entities.strategy.viz import (
    build_strategy_chart,
    build_pnl_chart,
    build_trade_step_chart,
    build_return_dist_chart
)
from src.entities.strategy.repository import (
    list_strategies,
    load_strategy,
    save_strategy,
    save_result,
    STRATEGY_DIR,
)
from src.shared.constants.stocks import MAJOR_KOSPI_STOCKS
from src.shared.utils.formatting import format_number
from src.widgets.ai_chat.content_blocks import ContentBlock, ContentPage
from src.widgets.ai_chat.section import render_chat_page
from src.widgets.ai_chat.data_interpreter import interpret_strategy


# ─── Signal Rule Definitions (metadata) ─────────────────────────────────────
SIGNAL_TYPE_META = {
    "compare": {
        "label": "일반 비교 (A > B / 값)",
        "scope": ["buy", "sell"],
        "params": [
            ("col_a", "대상 A", "column"),
            ("op", "연산자", "op"),
            ("use_constant", "상수 사용", "bool"),
            ("col_b", "대상 B", "column"),
            ("constant_value", "상수 값", "float")
        ]
    },
    "price_cross_above": {
        "label": "골든크로스 (A > B 상향돌파)",
        "scope": ["buy", "sell"],
        "params": [("col_a", "기준선 A", "column"), ("col_b", "기준선 B", "column")]
    },
    "price_cross_below": {
        "label": "데드크로스 (A < B 하향돌파)",
        "scope": ["buy", "sell"],
        "params": [("col_a", "기준선 A", "column"), ("col_b", "기준선 B", "column")]
    },
    "bb_touch_lower": {
        "label": "볼린저밴드 하단 터치",
        "scope": ["buy", "sell"],
        "params": [("bb_id", "볼린저 ID", "text")]
    },
    "bb_touch_upper": {
        "label": "볼린저밴드 상단 터치",
        "scope": ["buy", "sell"],
        "params": [("bb_id", "볼린저 ID", "text")]
    },
    "holding_days": {
        "label": "보유 기간 (매수 후 n일 경과)",
        "scope": ["sell"],
        "params": [("threshold_days", "최소 일수", "int")]
    },
}


# ─── Helpers ─────────────────────────────────────────────────────────────────

def get_indicator_groups(available_cols: list) -> Dict[str, Dict[str, List[str]]]:
    tech_variants = ['macd', 'signal', 'hist', 'k', 'd', 'upper', 'lower', 'mid', 'pctb',
                     '개인', '외인', '기관']
    stat_variants = ['max', 'min', 'q1', 'q2', 'q3', 'median', 'mean', 'std', 'pct_chg', 'log_chg']
    exclude_cols = {'Date', 'Code', 'Name', 'Market', 'Sector', 'Industry', 'Corp_Code'}

    groups = {}

    for col in available_cols:
        if col in exclude_cols:
            continue

        base = col
        sub_metric = "Value"
        agg = "Value"

        for s in stat_variants:
            if col.endswith(f"_{s}"):
                base = col[:-(len(s)+1)]
                agg = s
                break

        temp_base = base
        for v in tech_variants:
            if temp_base.endswith(f"_{v}"):
                base = temp_base[:-(len(v)+1)]
                sub_metric = v
                break

        if base not in groups:
            groups[base] = {}
        if sub_metric not in groups[base]:
            groups[base][sub_metric] = []
        if agg not in groups[base][sub_metric]:
            groups[base][sub_metric].append(agg)

    if "avg_cost_basis" not in groups:
        groups["기타(Virtual)"] = {"Value": ["avg_cost_basis"]}

    sorted_bases = sorted(groups.keys(), key=lambda x: (x != "Close", x))
    final_groups = {}
    for b in sorted_bases:
        sorted_subs = sorted(groups[b].keys(), key=lambda x: (x != "Value", x))
        sub_dict = {}
        for s in sorted_subs:
            sub_dict[s] = sorted(groups[b][s], key=lambda x: (x != "Value", x))
        final_groups[b] = sub_dict

    return final_groups


def two_tier_col_selector(label: str, prefix: str, groups: Dict[str, Dict[str, List[str]]]) -> str:
    st.write(f"**{label}**")
    bases = list(groups.keys())

    sel_base = st.selectbox("지표", bases, key=f"{prefix}_base")

    subs = list(groups[sel_base].keys())
    has_variants = len(subs) > 1 or (len(subs) == 1 and subs[0] != "Value")

    c_sub, c_agg = st.columns(2)

    sel_sub = "Value"
    if has_variants:
        with c_sub:
            format_sub = lambda x: "기본값" if x == "Value" else x
            sel_sub = st.selectbox("세부(Variant)", subs, format_func=format_sub, key=f"{prefix}_sub")

    curr_col = sel_base if sel_sub == "Value" else f"{sel_base}_{sel_sub}"

    aggs = groups[sel_base][sel_sub]
    sel_agg = "Value"
    if len(aggs) > 1:
        with c_agg if has_variants else st.container():
            format_agg = lambda x: "값(Original)" if x == "Value" else x
            sel_agg = st.selectbox("항목(Calc)", aggs, format_func=format_agg, key=f"{prefix}_agg")
            if sel_agg != "Value":
                curr_col = f"{curr_col}_{sel_agg}"

    return curr_col


def render_compare_row(prefix: str, groups: Dict[str, Dict[str, List[str]]], is_gate: bool = False, show_labels: bool = True) -> dict:
    st.markdown("""
        <style>
        .signal-row div[data-baseweb="select"] { min-width: 90px !important; }
        .signal-row > div:nth-child(1) div[data-baseweb="select"],
        .signal-row > div:nth-child(2) div[data-baseweb="select"],
        .signal-row > div:nth-child(4) div[data-baseweb="select"],
        .signal-row > div:nth-child(5) div[data-baseweb="select"] { min-width: 140px !important; }
        div.stNumberInput { min-width: 90px !important; }
        [data-testid="column"] { padding-left: 0.2rem !important; padding-right: 0.2rem !important; }
        @media screen and (max-width: 1100px) {
            [data-testid="stHorizontalBlock"]:has(> [data-testid="column"]:nth-child(2):last-child) { flex-direction: column !important; }
            [data-testid="stHorizontalBlock"]:has(> [data-testid="column"]:nth-child(2):last-child) > [data-testid="column"] { width: 100% !important; min-width: 100% !important; }
            [data-testid="stHorizontalBlock"]:has(> [data-testid="column"]:nth-child(4)) { flex-direction: row !important; flex-wrap: nowrap !important; overflow-x: auto !important; }
            [data-testid="stHorizontalBlock"]:has(> [data-testid="column"]:nth-child(4)) > [data-testid="column"] { width: auto !important; flex: 1 1 auto !important; }
        }
        </style>
    """, unsafe_allow_html=True)

    st.markdown('<div class="signal-row">', unsafe_allow_html=True)
    if is_gate:
        cols = st.columns([0.22, 0.16, 0.1, 0.22, 0.16, 0.08], vertical_alignment="bottom", gap="xsmall")
    else:
        cols = st.columns([0.25, 0.2, 0.15, 0.25, 0.2], vertical_alignment="bottom", gap="xsmall")

    result = {"type": "compare"}
    v_a = "visible" if show_labels else "collapsed"

    fmt_val = lambda x: "값(Value)" if x == "Value" else x

    with cols[0]:
        lbl_a = "지표 A" if not is_gate else "기준 지표"
        bases = list(groups.keys())
        sel_base_a = st.selectbox(lbl_a, bases, key=f"{prefix}_base_a", label_visibility=v_a)

    with cols[1]:
        sub_metrics_a = list(groups[sel_base_a].keys())
        has_sub_a = len(sub_metrics_a) > 1 or (len(sub_metrics_a) == 1 and sub_metrics_a[0] != "Value")

        if has_sub_a:
            sel_sub_a = st.selectbox("A 상세", sub_metrics_a, format_func=fmt_val, key=f"{prefix}_sub_a", label_visibility=v_a)
        else:
            sel_sub_a = "Value"

        curr_col_a = sel_base_a if sel_sub_a == "Value" else f"{sel_base_a}_{sel_sub_a}"

        aggs_a = groups[sel_base_a][sel_sub_a]
        if len(aggs_a) > 1:
            sel_agg_a = st.selectbox("A 집계", aggs_a, format_func=fmt_val, key=f"{prefix}_agg_a", label_visibility=v_a)
            if sel_agg_a != "Value":
                curr_col_a = f"{curr_col_a}_{sel_agg_a}"

        result["col_a"] = curr_col_a

    with cols[2]:
        result["op"] = st.selectbox("비교", [">", "<", ">=", "<=", "=="], key=f"{prefix}_op", label_visibility=v_a)

    with cols[3]:
        lbl_b = "지표 B" if not is_gate else "대상 지표"
        opts_b = ["(직접 입력)"] + list(groups.keys())
        sel_base_b = st.selectbox(lbl_b, opts_b, key=f"{prefix}_base_b", label_visibility=v_a)

    with cols[4]:
        if sel_base_b == "(직접 입력)":
            result["use_constant"] = True
            result["constant_value"] = st.number_input("값 입력", value=0.0, format="%.4f", key=f"{prefix}_val_b", label_visibility=v_a)
        else:
            result["use_constant"] = False
            sub_metrics_b = list(groups[sel_base_b].keys())
            has_sub_b = len(sub_metrics_b) > 1 or (len(sub_metrics_b) == 1 and sub_metrics_b[0] != "Value")

            if has_sub_b:
                sel_sub_b = st.selectbox("B 상세", sub_metrics_b, format_func=fmt_val, key=f"{prefix}_sub_b", label_visibility=v_a)
            else:
                sel_sub_b = "Value"

            curr_col_b = sel_base_b if sel_sub_b == "Value" else f"{sel_base_b}_{sel_sub_b}"

            aggs_b = groups[sel_base_b][sel_sub_b]
            if len(aggs_b) > 1:
                sel_agg_b = st.selectbox("B 집계", aggs_b, format_func=fmt_val, key=f"{prefix}_agg_b", label_visibility=v_a)
                if sel_agg_b != "Value":
                    curr_col_b = f"{curr_col_b}_{sel_agg_b}"

            result["col_b"] = curr_col_b
            mult = st.number_input("B × 배수", value=1.0, min_value=0.01, max_value=100.0, step=0.01,
                                   format="%.2f", key=f"{prefix}_mult_b", label_visibility=v_a,
                                   help="B에 곱할 값. 예: 평균 단가 × 1.10 = 10% 익절, × 0.95 = 5% 손절")
            if abs(mult - 1.0) > 1e-9:
                result["col_b_mult"] = float(mult)

    if is_gate:
        with cols[5]:
            if cols[5].button(":material/delete:", key=f"{prefix}_del"):
                result["deleted"] = True

    st.markdown('</div>', unsafe_allow_html=True)
    return result


def signal_condition_editor(prefix: str, available_cols: list, scope: str = "buy") -> dict:
    type_keys = [k for k, v in SIGNAL_TYPE_META.items() if scope in v.get("scope", ["buy", "sell"])]
    type_labels = [SIGNAL_TYPE_META[k]["label"] for k in type_keys]

    groups = get_indicator_groups(available_cols)
    result = {}

    c_hdr1, c_hdr2 = st.columns([0.65, 0.35], vertical_alignment="bottom")
    with c_hdr1:
        sel_idx = st.selectbox("조건 유형", range(len(type_keys)),
                               format_func=lambda i: type_labels[i],
                               key=f"{prefix}_type")
        sel_type = type_keys[sel_idx]
    with c_hdr2:
        result["min_consec"] = st.number_input("연속 n일", min_value=1, value=1, key=f"{prefix}_consec")

    result["type"] = sel_type

    if sel_type == "compare":
        res_comp = render_compare_row(prefix, groups, is_gate=False, show_labels=True)
        result.update({k: v for k, v in res_comp.items() if k != "type"})
    else:
        params_meta = SIGNAL_TYPE_META[sel_type]["params"]
        for pkey, plabel, ptype in params_meta:
            if ptype == "column":
                result[pkey] = two_tier_col_selector(plabel, f"{prefix}_{pkey}", groups)
            elif ptype == "text":
                result[pkey] = st.text_input(plabel, key=f"{prefix}_{pkey}")
            elif ptype == "float":
                result[pkey] = st.number_input(plabel, value=0.0, key=f"{prefix}_{pkey}")
            elif ptype == "int":
                result[pkey] = st.number_input(plabel, value=1, step=1, min_value=1, key=f"{prefix}_{pkey}")
                st.caption(f"단위: {result[pkey]}일 (1일 = 24시간 경과 기준)")
            elif ptype == "bool":
                result[pkey] = st.checkbox(plabel, key=f"{prefix}_{pkey}")

    st.markdown("---")

    gate_count_key = f"{prefix}_gate_count"
    if gate_count_key not in st.session_state:
        st.session_state[gate_count_key] = 0

    n_gates = st.session_state[gate_count_key]
    gate_rules = []

    for g_idx in range(n_gates):
        g_prefix = f"{prefix}_gate{g_idx}"
        g_res = render_compare_row(g_prefix, groups, is_gate=True, show_labels=True)

        if g_res.get("_delete"):
            st.session_state[gate_count_key] = max(0, n_gates - 1)
            st.rerun()
        else:
            gate_rules.append(g_res)

    st.write("")
    if st.button("추가 게이트 설정 (AND)", icon=":material/add:", key=f"{prefix}_add_gate"):
        st.session_state[gate_count_key] += 1
        st.rerun()

    result["gate_rules"] = gate_rules
    return result


def signal_group_editor(prefix: str, available_cols: list, label: str, min_conds: int = 0, scope: str = "buy") -> dict:
    n_conds_key = f"{prefix}_n_conds"
    if n_conds_key not in st.session_state:
        st.session_state[n_conds_key] = 1 if min_conds > 0 else 0

    n_conds = st.session_state[n_conds_key]

    col_btn1, col_btn2 = st.columns([0.7, 0.3])
    with col_btn2:
        if st.button("조건 추가", icon=":material/add:", key=f"{prefix}_add_cond", use_container_width=True):
            st.session_state[n_conds_key] += 1
            st.rerun()

    if n_conds == 0:
        st.info("조건이 없습니다. (미사용 또는 전체 보유)", icon="ℹ️")
        return None

    logic = st.radio("조건 간 논리", ["AND (모두)", "OR (하나라도)"], key=f"{prefix}_logic", horizontal=True)
    logic_val = "AND" if "AND" in logic else "OR"

    conditions = []
    for i in range(n_conds):
        with st.container(border=True):
            c_header, c_del = st.columns([0.85, 0.15])
            with c_header:
                st.markdown(f"**조건 {i+1}**")
            with c_del:
                can_delete = (n_conds > min_conds)
                if can_delete:
                    if st.button(":material/delete:", key=f"{prefix}_del_cond{i}", help=f"조건 {i+1} 삭제"):
                        st.session_state[n_conds_key] = max(min_conds, n_conds - 1)
                        st.rerun()
                else:
                    st.button(":material/delete:", key=f"{prefix}_del_cond{i}_disabled", disabled=True,
                              help="최소 1개 이상의 조건이 필요합니다" if min_conds > 0 else "")

            cond = signal_condition_editor(f"{prefix}_cond{i}", available_cols, scope=scope)
            conditions.append(cond)

    return {
        "conditions": conditions,
        "logic": logic_val,
        "consecutive": 1,
        "gate": None
    }


@st.dialog("🎯 시그널 조건 편집", width="large")
def edit_signals_dialog(scope: str, available_cols: list):
    key_prefix = f"current_{scope}_group"

    st.markdown(f"### {'🟢 매수' if scope == 'buy' else '🔴 매도'} 시그널 로직 설정")
    st.caption("조건을 추가하고 연산자와 지표를 선택하세요. 변경사항은 자동으로 임시 저장됩니다.")

    if key_prefix not in st.session_state:
        st.session_state[key_prefix] = st.session_state.current_strat.get(f"{scope}_signal")

    current = st.session_state.current_strat.get(f"{scope}_signal") or {}
    clear_current = False
    if current.get("conditions"):
        lines = "\n".join(f"- {describe_condition(c)}" for c in current["conditions"])
        st.info(f"**현재 조건** ({current.get('logic', 'AND')})\n\n{lines}")
        st.caption("아래에서 조건을 추가하면 현재 조건을 **대체**합니다. "
                   "조건을 추가하지 않고 적용하면 현재 조건이 그대로 유지됩니다.")
        clear_current = st.checkbox("현재 조건 모두 삭제", key=f"{scope}_modal_clear")

    new_group = signal_group_editor(f"{scope}_modal", available_cols, f"{scope} 시그널", min_conds=0, scope=scope)

    col1, col2 = st.columns(2)
    with col1:
        if st.button("적용 및 닫기", type="primary", use_container_width=True):
            if new_group and new_group.get("conditions"):
                st.session_state.current_strat[f"{scope}_signal"] = new_group
            elif clear_current:
                st.session_state.current_strat[f"{scope}_signal"] = None
            # 새 조건도 없고 삭제도 선택하지 않았으면 기존 조건 유지
            st.rerun()
    with col2:
        if st.button("취소", use_container_width=True):
            st.rerun()


def render_strategy_sidebar(available_cols: list, ticker: str, sel_name: str):
    st.sidebar.markdown("### :material/settings: 전략 실행 설정")

    strat_files = list_strategies()
    if strat_files:
        def _on_strat_select():
            sel = st.session_state.sb_load_strat
            if sel != "(새로 만들기)":
                fpath = f"{STRATEGY_DIR}/{sel}"
                loaded = load_strategy(fpath)
                # 예전 형식 값 정리 (예: buy_mode "compare")
                if loaded.get("buy_mode") not in ("signal", "dca", "signal+dca"):
                    loaded["buy_mode"] = "signal"
                if loaded.get("sell_mode") not in ("fixed", "pct"):
                    loaded["sell_mode"] = "fixed"
                loaded.setdefault("initial_cash", st.session_state.current_strat.get("initial_cash", 10_000_000))
                st.session_state.current_strat = loaded
                # 위젯이 이전 값을 들고 있으면 불러온 값이 무시되므로 위젯 값을 직접 맞춘다
                sync_sidebar_widgets(loaded)

        st.sidebar.selectbox(
            "저장된 전략 불러오기",
            ["(새로 만들기)"] + [os.path.basename(f) for f in strat_files],
            key="sb_load_strat",
            on_change=_on_strat_select,
        )

    st.sidebar.divider()

    st.sidebar.markdown("#### :material/payments: 자금 및 수량")
    st.session_state.current_strat["initial_cash"] = st.sidebar.number_input(
        "초기 자금(원)",
        value=st.session_state.current_strat.get("initial_cash", 10_000_000),
        step=1_000_000, key="sb_cash"
    )

    c1, c2 = st.sidebar.columns(2)
    with c1:
        st.session_state.current_strat["buy_mode"] = st.selectbox(
            "매수 모드", ["signal", "dca", "signal+dca"],
            index=["signal", "dca", "signal+dca"].index(st.session_state.current_strat.get("buy_mode", "signal")),
            key="sb_buy_mode"
        )
    with c2:
        allow_short = st.session_state.current_strat.get("allow_short", False)
        if allow_short:
            # 공매도 허용 시 pct 모드 사용 불가 → fixed 강제
            st.session_state.current_strat["sell_mode"] = "fixed"
            st.selectbox(
                "매도 모드", ["fixed"],
                index=0,
                key="sb_sell_mode",
                disabled=True,
                help="공매도 허용 시 비율(pct) 매도는 사용할 수 없습니다.",
            )
        else:
            st.session_state.current_strat["sell_mode"] = st.selectbox(
                "매도 모드", ["fixed", "pct"],
                index=["fixed", "pct"].index(st.session_state.current_strat.get("sell_mode", "fixed")),
                key="sb_sell_mode"
            )

    if st.session_state.current_strat["buy_mode"] in ("signal", "signal+dca"):
        st.session_state.current_strat["signal_buy_qty"] = st.sidebar.number_input(
            "시그널 매수 수량", min_value=1,
            value=st.session_state.current_strat.get("signal_buy_qty", 1),
            key="sb_sig_qty"
        )

    if st.session_state.current_strat["sell_mode"] == "fixed":
        st.session_state.current_strat["sell_qty"] = st.sidebar.number_input(
            "매도 주수", min_value=1,
            value=st.session_state.current_strat.get("sell_qty", 1),
            key="sb_sell_qty"
        )
    else:
        st.session_state.current_strat["sell_pct"] = st.sidebar.slider(
            "매도 비율 (%)", 1, 100,
            int(st.session_state.current_strat.get("sell_pct", 0.5) * 100),
            key="sb_sell_pct"
        ) / 100

    st.sidebar.divider()
    st.session_state.current_strat["allow_short"] = st.sidebar.toggle(
        "공매도 허용 (Short)",
        value=st.session_state.current_strat.get("allow_short", False),
        key="sb_allow_short"
    )

    cs = st.session_state.current_strat
    if cs["buy_mode"] in ("dca", "signal+dca"):
        st.sidebar.markdown("#### :material/event_repeat: 적립식(DCA)")
        freqs = ["weekly", "biweekly", "monthly"]
        cs["dca_freq"] = st.sidebar.selectbox(
            "적립 주기", freqs,
            index=freqs.index(cs.get("dca_freq", "weekly")) if cs.get("dca_freq") in freqs else 0,
            format_func=lambda f: {"weekly": "매주 (첫 거래일)", "biweekly": "2주마다", "monthly": "매월 (첫 거래일)"}[f],
            key="sb_dca_freq",
        )
        cs["dca_use_amount"] = st.sidebar.toggle(
            "금액 기준 적립", value=bool(cs.get("dca_use_amount", False)), key="sb_dca_use_amount",
            help="켜면 회차마다 정해진 금액만큼(살 수 있는 주수), 끄면 정해진 주수만큼 매수",
        )
        if cs["dca_use_amount"]:
            cs["dca_amount"] = st.sidebar.number_input(
                "회차당 금액(원)", min_value=10_000, step=100_000,
                value=int(cs.get("dca_amount", 500_000)), key="sb_dca_amount")
        else:
            cs["dca_qty"] = st.sidebar.number_input(
                "회차당 주수", min_value=1, value=int(cs.get("dca_qty", 1)), key="sb_dca_qty")

    st.sidebar.divider()
    st.sidebar.markdown("#### :material/receipt_long: 체결 및 비용")
    exec_opts = ["next_open", "close"]
    cs["execution"] = st.sidebar.selectbox(
        "체결 시점", exec_opts,
        index=exec_opts.index(cs.get("execution", "next_open")) if cs.get("execution") in exec_opts else 0,
        format_func=lambda e: {"next_open": "다음 날 시가 (권장)", "close": "신호 당일 종가 (낙관적)"}[e],
        key="sb_execution",
        help="신호는 종가로 계산됩니다. 같은 종가에 체결하면 미래 정보를 쓰는 셈이라 결과가 부풀려집니다.",
    )
    c_fee, c_tax = st.sidebar.columns(2)
    with c_fee:
        cs["commission_rate"] = st.number_input(
            "수수료(%)", min_value=0.0, max_value=1.0, step=0.005, format="%.3f",
            value=float(cs.get("commission_rate", DEFAULT_COMMISSION_RATE)) * 100,
            key="sb_commission", help="매수·매도 각각 부과",
        ) / 100
    with c_tax:
        cs["sell_tax_rate"] = st.number_input(
            "매도세(%)", min_value=0.0, max_value=1.0, step=0.01, format="%.2f",
            value=float(cs.get("sell_tax_rate", DEFAULT_SELL_TAX_RATE)) * 100,
            key="sb_sell_tax", help="증권거래세+농특세. 코스피 2026년 0.20% (2025년 0.15%)",
        ) / 100
    cs["cash_rate"] = st.sidebar.number_input(
        "현금 이자(연 %)", min_value=0.0, max_value=20.0, step=0.25, format="%.2f",
        value=float(cs.get("cash_rate", 0.0)) * 100, key="sb_cash_rate",
        help="투자하지 않은 현금에 매일 붙는 이자. 배당은 data/dividends에 데이터가 있으면 자동으로 반영됩니다.",
    ) / 100

    st.sidebar.divider()
    st.sidebar.markdown("#### :material/schema: 시그널 설정")

    with st.sidebar.expander("🟢 매수 시그널", expanded=False):
        buy_group = st.session_state.current_strat.get("buy_signal")
        if not buy_group or not buy_group.get("conditions"):
            st.info("매수 조건 없음")
        else:
            st.markdown(f"논리: **{buy_group['logic']}**")
            for c in buy_group["conditions"]:
                st.caption(f"• {describe_condition(c)}")
        if st.button("매수 조건 편집", key="sb_edit_buy", use_container_width=True):
            edit_signals_dialog("buy", available_cols)

    with st.sidebar.expander("🔴 매도 시그널", expanded=False):
        sell_group = st.session_state.current_strat.get("sell_signal")
        if not sell_group or not sell_group.get("conditions"):
            st.info("매도 조건 없음")
        else:
            st.markdown(f"논리: **{sell_group['logic']}**")
            for c in sell_group["conditions"]:
                st.caption(f"• {describe_condition(c)}")
        if st.button("매도 조건 편집", key="sb_edit_sell", use_container_width=True):
            edit_signals_dialog("sell", available_cols)

    st.sidebar.divider()
    strat_name = st.sidebar.text_input("전략 이름", value=st.session_state.current_strat.get("name", "신규 전략"), key="sb_name")

    return strat_name


def sync_sidebar_widgets(cs: dict):
    """Write a strategy's values into the sidebar widgets (call before they render)."""
    ss = st.session_state
    ss["sb_cash"] = int(cs.get("initial_cash", 10_000_000))
    ss["sb_buy_mode"] = cs.get("buy_mode", "signal") if cs.get("buy_mode") in ("signal", "dca", "signal+dca") else "signal"
    ss["sb_sell_mode"] = "fixed" if cs.get("allow_short") else (cs.get("sell_mode") if cs.get("sell_mode") in ("fixed", "pct") else "fixed")
    ss["sb_sig_qty"] = int(cs.get("signal_buy_qty", 1))
    ss["sb_sell_qty"] = int(cs.get("sell_qty", 1))
    ss["sb_sell_pct"] = int(round(float(cs.get("sell_pct", 0.5)) * 100))
    ss["sb_allow_short"] = bool(cs.get("allow_short", False))
    ss["sb_dca_freq"] = cs.get("dca_freq", "weekly") if cs.get("dca_freq") in ("weekly", "biweekly", "monthly") else "weekly"
    ss["sb_dca_use_amount"] = bool(cs.get("dca_use_amount", False))
    ss["sb_dca_amount"] = int(cs.get("dca_amount", 500_000))
    ss["sb_dca_qty"] = int(cs.get("dca_qty", 1))
    ss["sb_execution"] = cs.get("execution", "next_open") if cs.get("execution") in ("next_open", "close") else "next_open"
    ss["sb_commission"] = float(cs.get("commission_rate", DEFAULT_COMMISSION_RATE)) * 100
    ss["sb_sell_tax"] = float(cs.get("sell_tax_rate", DEFAULT_SELL_TAX_RATE)) * 100
    ss["sb_cash_rate"] = float(cs.get("cash_rate", 0.0)) * 100
    ss["sb_name"] = str(cs.get("name", "신규 전략"))


_SIDEBAR_WIDGET_KEYS = (
    "sb_cash", "sb_buy_mode", "sb_sell_mode", "sb_sig_qty", "sb_sell_qty", "sb_sell_pct",
    "sb_allow_short", "sb_dca_freq", "sb_dca_use_amount", "sb_dca_amount", "sb_dca_qty",
    "sb_execution", "sb_commission", "sb_sell_tax", "sb_cash_rate", "sb_name",
)


def _strategy_chat_kwargs(available_cols: list) -> dict:
    """Tools that let the chat agent write strategies (applied only after the user approves)."""
    cols = available_cols or []
    return {
        "tools": build_strategy_tool_declarations(),
        "tool_executor": create_strategy_tool_executor(cols, st.session_state, _SIDEBAR_WIDGET_KEYS),
        "agent_options": {
            "system_rules": STRATEGY_SYSTEM_RULES,
            "read_only_tools": STRATEGY_READ_ONLY_TOOLS,
            "describe_fn": lambda name, args: describe_strategy_action(name, args, cols),
            "validator": make_strategy_validator(cols),
        },
    }


def _current_strategy_context() -> str:
    from src.entities.strategy.describe import describe_strategy
    return "[현재 전략]\n" + describe_strategy(st.session_state.get("current_strat") or {})


def render_strategy_page():
    from src.analysis.indicators import calculate_indicators
    from src.entities.strategy.engine import backtest, prepare_strategy_data, run_parameter_sweep
    from src.data_pipeline.loader import load_indicator_config, load_ohlcv

    if "current_strat" not in st.session_state:
        st.session_state.current_strat = {
            "name": "신규 전략",
            "buy_mode": "signal",
            "buy_signal": {"conditions": [], "logic": "AND"},
            "sell_signal": {"conditions": [], "logic": "AND"},
            "initial_cash": 10_000_000,
            "signal_buy_qty": 1,
            "sell_mode": "fixed",
            "sell_qty": 1,
            "allow_short": False
        }

    # 채팅 에이전트가 전략을 바꿨으면, 사이드바가 그려지기 전에 위젯 값을 맞춘다
    if st.session_state.pop("strategy_sidebar_sync", False):
        sync_sidebar_widgets(st.session_state.current_strat)

    ticker = st.session_state.get("current_ticker", "005930")
    start_date = st.session_state.get("start_date", datetime.now() - timedelta(days=365*3))
    end_date = st.session_state.get("end_date", datetime.now())
    sel_name = st.session_state.get("current_stock_label", "삼성전자").split(' (')[0]

    df, available_cols = prepare_strategy_data(ticker, start_date, end_date)
    if df is None:
        available_cols = []

    strat_name = render_strategy_sidebar(available_cols, ticker, sel_name)

    # 액션 바에서 트리거
    run_clicked = st.session_state.pop("strategy_run_backtest", False)
    save_clicked = st.session_state.pop("strategy_save_strategy", False)

    if "st_result" not in st.session_state and not run_clicked:
        buy_mode = st.session_state.current_strat.get("buy_mode", "signal")
        sell_mode = st.session_state.current_strat.get("sell_mode", "fixed")
        initial_cash = st.session_state.current_strat.get("initial_cash", 10_000_000)
        period_text = f"{start_date} – {end_date}"
        action_context = (
            f"**{sel_name}** ({ticker})에 대해 **{strat_name}** 전략으로 백테스트를 실행하려고 합니다.\n\n"
            f"분석 기간: `{period_text}`\n\n"
            f"매수 모드: `{buy_mode}` | 매도 모드: `{sell_mode}` | 초기 자금: {initial_cash:,.0f}원"
        )
        render_chat_page(
            page_key="strategy",
            page_label="전략 수립",
            agent_name="StrategyAnalyst",
            agent_role="말로 설명한 전략을 규칙으로 만들고 백테스트 결과를 분석",
            build_context=lambda: (f"종목: {sel_name} ({ticker}), 기간: {start_date} ~ {end_date}, 전략 미실행 상태\n"
                                   + _current_strategy_context()),
            page_content=ContentPage(),
            quick_prompts={},
            actions=[
                {"label": "백테스트 실행", "icon": "rocket_launch", "key": "run_backtest", "type": "primary", "context": action_context},
                {"label": "전략 저장", "icon": "save", "key": "save_strategy", "type": "secondary"},
            ],
            **_strategy_chat_kwargs(available_cols),
        )

    if save_clicked:
        # 저장할 전략 정의: 자금(initial_cash)은 테스트 세팅이므로 제외
        save_def = {k: v for k, v in st.session_state.current_strat.items()
                    if k not in ("initial_cash", "metrics")}
        save_def["name"] = strat_name
        save_def["stock"] = {"code": ticker, "name": sel_name}
        save_def["period"] = {"start": str(start_date), "end": str(end_date)}

        path = save_strategy(strat_name, save_def)
        st.success(f"전략 저장 완료: `{path}`")

    if run_clicked and df is not None:
        cs = st.session_state.current_strat
        run_params = backtest_kwargs_from_strategy(
            cs,
            initial_cash=cs["initial_cash"],
            commission_rate=cs.get("commission_rate", DEFAULT_COMMISSION_RATE),
            sell_tax_rate=cs.get("sell_tax_rate", DEFAULT_SELL_TAX_RATE),
            execution=cs.get("execution", "next_open"),
            cash_rate=cs.get("cash_rate", 0.0),
        )

        with st.spinner("백테스트 실행 중..."):
            result = backtest(
                df=df,
                buy_rule_group=st.session_state.current_strat.get("buy_signal"),
                sell_rule_group=st.session_state.current_strat.get("sell_signal"),
                **run_params,
            )

        st.session_state["st_result"] = result
        st.session_state["st_run_params"] = run_params
        st.session_state["st_df"] = df
        st.session_state["st_initial_cash"] = run_params["initial_cash"]
        st.session_state["st_ticker_name"] = sel_name

        save_result(strat_name, ticker, f"{start_date}_{end_date}", result["metrics"])

    if "st_result" in st.session_state:
        result = st.session_state["st_result"]
        df = st.session_state["st_df"]
        initial_cash = st.session_state["st_initial_cash"]
        ticker_name = st.session_state["st_ticker_name"]
        run_params = st.session_state.get("st_run_params", {})
        metrics = result["metrics"]
        pv_df = result["portfolio_value"]

        # ── 결과를 ContentBlock으로 변환 (채팅 안으로) ──
        buy_sig = result.get("buy_signal")
        n_buy_signals = int(buy_sig.sum()) if buy_sig is not None else 0
        sell_sig = result.get("sell_signal")
        n_sell_signals = int(sell_sig.sum()) if sell_sig is not None else 0

        fig_strategy = build_strategy_chart(df, result, ticker_name)
        fig_pnl = build_pnl_chart(pv_df, initial_cash)
        fig_trade_step = build_trade_step_chart(result["trades"], initial_cash)
        fig_return_dist = build_return_dist_chart(result.get("trade_returns", []))

        content_blocks = [
            ContentBlock(
                kind="metrics",
                data=[
                    {"label": "최종 수익률", "value": f"{metrics.get('total_return', 0):.2f}%"},
                    {"label": "CAGR", "value": f"{metrics.get('cagr', 0):.2f}%"},
                    {"label": "Sharpe", "value": f"{metrics.get('sharpe', 0):.2f}"},
                    {"label": "MDD", "value": f"{metrics.get('max_drawdown', 0):.2f}%"},
                ],
                title="📊 핵심 지표",
            ),
            ContentBlock(
                kind="plotly",
                data=fig_strategy.to_dict(),
                title=f"📈 {ticker_name} 전략 차트",
                comment=f"매수 시그널: {n_buy_signals}회 | 매도 시그널: {n_sell_signals}회",
                collapsible=True,
                expanded=True,
            ),
            ContentBlock(
                kind="plotly",
                data=fig_pnl.to_dict(),
                title="💰 포트폴리오 가치 변화",
                collapsible=True,
                expanded=False,
            ),
            ContentBlock(
                kind="plotly",
                data=fig_trade_step.to_dict(),
                title="📊 거래별 손익",
                collapsible=True,
                expanded=False,
            ),
            ContentBlock(
                kind="plotly",
                data=fig_return_dist.to_dict(),
                title="📊 수익률 분포",
                collapsible=True,
                expanded=False,
            ),
        ]

        # 거래 내역 테이블
        if not result["trades"].empty:
            trades_display = result["trades"].copy()
            trades_display.index = trades_display.index.strftime("%Y-%m-%d")
            trades_display = trades_display.reset_index()
            trades_display["price"] = trades_display["price"].apply(format_number)
            if "portfolio_value" in trades_display.columns:
                trades_display["portfolio_value"] = trades_display["portfolio_value"].apply(format_number)
            if "cash" in trades_display.columns:
                trades_display["cash"] = trades_display["cash"].apply(format_number)
            content_blocks.append(ContentBlock(
                kind="dataframe",
                data=trades_display.to_dict("records"),
                title="📜 거래 내역",
                collapsible=True,
                expanded=False,
            ))

        # ── AI 분석 섹션 ──────────────────────────────────────
        trades_df = result.get("trades", pd.DataFrame())
        recent_trades = ""
        if not trades_df.empty:
            recent = trades_df.tail(5)[["action", "price", "qty"]].to_string()
            recent_trades = recent

        initial_comment = interpret_strategy(
            ticker_name=ticker_name,
            metrics=metrics,
            run_params=run_params,
        )

        def _build_strategy_context():
            return f"""
- 종목: {ticker_name}
- 매수 모드: {run_params.get('buy_mode', '-')}
- 매도 모드: {run_params.get('sell_mode', '-')}
- 공매도: {'허용' if run_params.get('allow_short') else '비허용'}
- 초기 자금: {run_params.get('initial_cash', 0):,.0f}원
- 체결: {'다음 날 시가' if run_params.get('execution') == 'next_open' else '신호 당일 종가'} | 수수료 {run_params.get('commission_rate', 0)*100:.3f}% | 매도세 {run_params.get('sell_tax_rate', 0)*100:.2f}%
- 평균 투자 비중: {metrics.get('exposure_pct', 0):.1f}%
- 거래 비용: 수수료 {metrics.get('total_fees', 0):,.0f}원, 매도세 {metrics.get('total_taxes', 0):,.0f}원
- 총수익률: {metrics.get('total_return', 0):.2f}%
- CAGR: {metrics.get('cagr', 0):.2f}%
- Sharpe: {metrics.get('sharpe', 0):.2f}
- MDD: {metrics.get('max_drawdown', 0):.2f}%
- 승률(청산 기준, 평균단가·비용 반영): {metrics.get('win_rate', 0):.1f}% ({metrics.get('n_exits', 0)}회 청산)
- 매수 횟수: {metrics.get('buy_count', 0)}
- 최종 자산: {metrics.get('final_value', 0):,.0f}원
- 최근 5건 거래:
{recent_trades}
"""

        strategy_prompts = {
            "1. 성과 분석": [
                {"label": "수익 원인 분석", "prompt": "백테스트 결과를 바탕으로, 이 전략이 수익을 낸(또는 손실을 본) 주요 원인을 분석하고, 어떤 시장 구간에서 잘 작동했는지 알려줘."},
                {"label": "MDD 구간 분석", "prompt": "최대 손실 구간(MDD)이 발생한 시기와 원인을 분석하고, MDD를 줄이기 위한 리스크 관리 방안을 제안해줘."},
                {"label": "승률 개선 방안", "prompt": "현재 승률을 개선하기 위해 매수/매도 시그널을 어떻게 조정하면 좋을지 구체적인 방안을 제시해줘."},
            ],
            "2. 전략 최적화": [
                {"label": "과최적화 진단", "prompt": "현재 전략이 과최적화(overfitting)되었을 가능성을 진단하고, 다양한 시장 국면에서도 강건하게 작동할 수 있는지 평가해줘."},
                {"label": "파라미터 민감도", "prompt": "매수/매도 수량, 초기 자금 등 주요 파라미터 변경이 성과에 미치는 영향을 분석하고, 최적 파라미터 조합을 추천해줘."},
            ],
        }

        # ── 채팅 = 메인 UI (모든 차트/테이블이 채팅 안으로) ──
        page_content = ContentPage(
            blocks=content_blocks,
            summary=initial_comment,
        )
        render_chat_page(
            page_key="strategy",
            page_label="전략 수립",
            agent_name="StrategyAnalyst",
            agent_role="말로 설명한 전략을 규칙으로 만들고 백테스트 결과를 분석",
            build_context=lambda: _build_strategy_context() + "\n" + _current_strategy_context(),
            page_content=page_content,
            quick_prompts=strategy_prompts,
            actions=[
                {"label": "백테스트 재실행", "icon": "refresh", "key": "run_backtest", "type": "secondary"},
                {"label": "전략 저장", "icon": "save", "key": "save_strategy", "type": "secondary"},
            ],
            **_strategy_chat_kwargs(available_cols),
        )
