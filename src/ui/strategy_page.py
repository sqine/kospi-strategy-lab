"""
Strategy Builder UI Page.
Renders the :material/architecture: 전략 수립 tab.
Depends on: strategy_engine.py, dashboard utilities (format_number, format_ratio, load_indicator_config, etc.)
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

from src.analysis.strategy_viz import (
    build_strategy_chart,
    build_pnl_chart,
    build_trade_step_chart,
    build_return_dist_chart
)

# ─── Storage paths ───────────────────────────────────────────────────────────
STRATEGY_DIR = "data/config/strategies"
RESULTS_DIR  = "data/results/strategy_results"

os.makedirs(STRATEGY_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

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

def list_strategies() -> list:
    files = sorted(glob.glob(f"{STRATEGY_DIR}/*.json"), reverse=True)
    return files

def load_strategy(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_strategy(name: str, strategy_def: dict):
    safe_name = name.replace(" ", "_").replace("/", "_")
    path = f"{STRATEGY_DIR}/{safe_name}.json"
    strategy_def["name"] = name
    strategy_def["saved_at"] = datetime.now().isoformat()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(strategy_def, f, indent=2, ensure_ascii=False)
    return path

def save_result(strategy_name: str, ticker: str, period: str, metrics: dict):
    safe = strategy_name.replace(" ", "_").replace("/", "_")
    path = f"{RESULTS_DIR}/{safe}_{ticker}_{period}.json"
    payload = {
        "strategy": strategy_name,
        "ticker": ticker,
        "period": period,
        "saved_at": datetime.now().isoformat(),
        "metrics": metrics
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

def list_results() -> list:
    return sorted(glob.glob(f"{RESULTS_DIR}/*.json"), reverse=True)

def get_indicator_groups(available_cols: list) -> Dict[str, Dict[str, List[str]]]:
    """
    Groups available columns into {BaseIndicator: {SubMetric: [Aggregators]}}.
    Example: {'MACD': {'signal': ['Original', 'max'], 'hist': ['Original']}, 'Close': {'Original': ['Original', 'min', 'max']}}
    """
    tech_variants = ['macd', 'signal', 'hist', 'k', 'd', 'upper', 'lower', 'mid', 'pctb', 
                     '개인', '외인', '기관']
    stat_variants = ['max', 'min', 'q1', 'q2', 'q3', 'median', 'mean', 'std', 'pct_chg', 'log_chg']
    exclude_cols = {'Date', 'Code', 'Name', 'Market', 'Sector', 'Industry', 'Corp_Code'}
    
    # groups[base][sub_metric] = [aggregators]
    groups = {}

    for col in available_cols:
        if col in exclude_cols:
            continue
            
        base = col
        sub_metric = "Value"
        agg = "Value"
        
        # 1. Identify Stat/Calc Aggregator (Suffix)
        for s in stat_variants:
            if col.endswith(f"_{s}"):
                base = col[:-(len(s)+1)]
                agg = s
                break
        
        # 2. Identify Tech Variant (Remaining base might still have tech suffix)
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
            
    # Add virtual columns (for Buy/Sell logic only)
    if "avg_cost_basis" not in groups:
        groups["기타(Virtual)"] = {"Value": ["avg_cost_basis"]}
    
    # Sort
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
    """Renders multi-tier selectboxes to pick a Base, Variant, and Aggregator."""
    st.write(f"**{label}**")
    bases = list(groups.keys())
    
    # ─── 1단계: 지표 (Base) ───
    sel_base = st.selectbox("지표", bases, key=f"{prefix}_base")
    
    subs = list(groups[sel_base].keys())
    # 'Value' is a internal key for 'no variant'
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
    """Renders a single row for comparing A and B (or constant). Returns a condition dict."""
    
    # Inject CSS for selectbox min-width to prevent truncation on indicators, but keep operators narrow
    st.markdown("""
        <style>
        /* Base styles for all selectboxes in signal rows */
        .signal-row div[data-baseweb="select"] {
            min-width: 90px !important;
        }
        /* Specific wide columns for indicators A and B */
        .signal-row > div:nth-child(1) div[data-baseweb="select"],
        .signal-row > div:nth-child(2) div[data-baseweb="select"],
        .signal-row > div:nth-child(4) div[data-baseweb="select"],
        .signal-row > div:nth-child(5) div[data-baseweb="select"] {
            min-width: 140px !important;
        }

        /* Ensure number inputs also have reasonable width */
        div.stNumberInput {
            min-width: 90px !important;
        }
        /* Reduce gap for columns */
        [data-testid="column"] {
            padding-left: 0.2rem !important;
            padding-right: 0.2rem !important;
        }

        /* [NEW] Responsive stacking for 2-column layouts.
           Force main sections (Stock/Period, Signals) to stack vertically below 1100px.
           Explicitly keep signal rows (4-6 columns) horizontal. */
        @media screen and (max-width: 1100px) {
            /* Target stHorizontalBlock that has a 2nd child but NO 3rd child (exactly 2 columns) */
            [data-testid="stHorizontalBlock"]:has(> [data-testid="column"]:nth-child(2):last-child) {
                flex-direction: column !important;
            }
            [data-testid="stHorizontalBlock"]:has(> [data-testid="column"]:nth-child(2):last-child) > [data-testid="column"] {
                width: 100% !important;
                min-width: 100% !important;
            }

            /* Protection: Force signal rows (4-6 columns) to stay horizontal */
            [data-testid="stHorizontalBlock"]:has(> [data-testid="column"]:nth-child(4)) {
                flex-direction: row !important;
                flex-wrap: nowrap !important;
                overflow-x: auto !important; /* Allow scroll if extreme */
            }
            [data-testid="stHorizontalBlock"]:has(> [data-testid="column"]:nth-child(4)) > [data-testid="column"] {
                width: auto !important;
                flex: 1 1 auto !important;
            }
        }
        </style>
    """, unsafe_allow_html=True)

    st.markdown('<div class="signal-row">', unsafe_allow_html=True)
    if is_gate:
        # Indicator A Base (0.22), Detail/Agg (0.2), Operator (0.08), Indicator B Base (0.22), Detail/Agg (0.2), Remove (0.08)
        cols = st.columns([0.22, 0.16, 0.1, 0.22, 0.16, 0.08], vertical_alignment="bottom", gap="xsmall")
    else:
        # Indicator A Base (0.25), Detail/Agg (0.2), Operator (0.1), Indicator B Base (0.25), Detail/Agg (0.2)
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
        opts_b = ["(직접 입력)"] + bases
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
            
    if is_gate:
        with cols[5]:
            if is_gate and cols[5].button(":material/delete:", key=f"{prefix}_del"):
                result["deleted"] = True
            
    st.markdown('</div>', unsafe_allow_html=True)
    return result

# ─── Signal Builder Widget ────────────────────────────────────────────────────

def signal_condition_editor(prefix: str, available_cols: list, scope: str = "buy") -> dict:
    """Renders a single condition row. Returns a condition dict."""
    # Filter types by scope
    type_keys = [k for k, v in SIGNAL_TYPE_META.items() if scope in v.get("scope", ["buy", "sell"])]
    type_labels = [SIGNAL_TYPE_META[k]["label"] for k in type_keys]

    # Pre-process groups
    groups = get_indicator_groups(available_cols)
    result = {}

    # --- Row 1: Header (Type + Consecutive) ---
    c_hdr1, c_hdr2 = st.columns([0.65, 0.35], vertical_alignment="bottom")
    with c_hdr1:
        # Default index should handle cases where previous index is out of bounds due to filtering
        sel_idx = st.selectbox("조건 유형", range(len(type_keys)),
                               format_func=lambda i: type_labels[i],
                               key=f"{prefix}_type")
        sel_type = type_keys[sel_idx]
    with c_hdr2:
        result["min_consec"] = st.number_input("연속 n일", min_value=1, value=1, key=f"{prefix}_consec")

    result["type"] = sel_type

    # --- Row 2+: Targets & Params ---
    if sel_type == "compare":
        res_comp = render_compare_row(prefix, groups, is_gate=False, show_labels=True)
        result.update({k: v for k, v in res_comp.items() if k != "type"})
    else:
        # Standard layout for others (Golden Cross etc)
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

    # ─── Multi-Gate Section ───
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
    """Full signal group editor (conditions + consecutive + gate)."""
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
                # Buy side cannot delete the last condition
                can_delete = (n_conds > min_conds)
                if can_delete:
                    if st.button(":material/delete:", key=f"{prefix}_del_cond{i}", help=f"조건 {i+1} 삭제"):
                        st.session_state[n_conds_key] = max(min_conds, n_conds - 1)
                        st.rerun()
                else:
                    st.button(":material/delete:", key=f"{prefix}_del_cond{i}_disabled", disabled=True, help="최소 1개 이상의 조건이 필요합니다" if min_conds > 0 else "")

            cond = signal_condition_editor(f"{prefix}_cond{i}", available_cols, scope=scope)
            conditions.append(cond)

    return {
        "conditions": conditions,
        "logic": logic_val,
        "consecutive": 1,
        "gate": None # Group-level gate removed in favor of per-condition gates
    }

# Chart helpers moved to src/analysis/strategy_viz.py
from src.analysis.strategy_viz import (
    build_strategy_chart, 
    build_pnl_chart, 
    build_trade_step_chart, 
    build_return_dist_chart
)

# ─── Modal Dialogs ────────────────────────────────────────────────────────────

@st.dialog("🎯 시그널 조건 편집", width="large")
def edit_signals_dialog(scope: str, available_cols: list):
    """
    scope: 'buy' or 'sell'
    """
    key_prefix = f"current_{scope}_group"
    
    st.markdown(f"### {'🟢 매수' if scope == 'buy' else '🔴 매도'} 시그널 로직 설정")
    st.caption("조건을 추가하고 연산자와 지표를 선택하세요. 변경사항은 자동으로 임시 저장됩니다.")
    
    # We use a temporary session state for the editor
    # But we should sync it back to the main strategy def
    if key_prefix not in st.session_state:
        # Load from current strategy if exists
        st.session_state[key_prefix] = st.session_state.current_strat.get(f"{scope}_signal")
    
    # Render the editor
    # Using 'buy_modal'/'sell_modal' as prefix to avoid conflicts with background state
    new_group = signal_group_editor(f"{scope}_modal", available_cols, f"{scope} 시그널", min_conds=0, scope=scope)
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("적용 및 닫기", type="primary", use_container_width=True):
            st.session_state.current_strat[f"{scope}_signal"] = new_group
            st.rerun()
    with col2:
        if st.button("취소", use_container_width=True):
            st.rerun()

# ─── Sidebar Render ───────────────────────────────────────────────────────────

def render_strategy_sidebar(available_cols: list, ticker: str, sel_name: str):
    st.sidebar.markdown("### :material/settings: 전략 실행 설정")
    
    # Strategy Loading
    strat_files = list_strategies()
    if strat_files:
        selected_file = st.sidebar.selectbox(
            "저장된 전략 불러오기",
            ["(새로 만들기)"] + [os.path.basename(f) for f in strat_files],
            key="sb_load_strat"
        )
        if selected_file != "(새로 만들기)":
            fpath = f"{STRATEGY_DIR}/{selected_file}"
            if st.sidebar.button("전략 로드", use_container_width=True):
                st.session_state.current_strat = load_strategy(fpath)
                st.rerun()

    st.sidebar.divider()
    
    # Backtest Params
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
            int(st.session_state.current_strat.get("sell_pct", 0.5)*100), 
            key="sb_sell_pct"
        ) / 100

    st.sidebar.divider()
    st.session_state.current_strat["allow_short"] = st.sidebar.toggle(
        "공매도 허용 (Short)", 
        value=st.session_state.current_strat.get("allow_short", False),
        key="sb_allow_short"
    )
    
    st.sidebar.divider()
    st.sidebar.markdown("#### :material/schema: 시그널 설정")
    
    # Buy Signal
    with st.sidebar.expander("🟢 매수 시그널", expanded=False):
        buy_group = st.session_state.current_strat.get("buy_signal")
        if not buy_group or not buy_group.get("conditions"):
            st.info("매수 조건 없음")
        else:
            st.markdown(f"논리: **{buy_group['logic']}**")
            for c in buy_group["conditions"]:
                st.caption(f"• {c['type']}: {c.get('col_a', '')} {c.get('op', '')} {c.get('col_b', c.get('constant_value', ''))}")
        if st.button("매수 조건 편집", key="sb_edit_buy", use_container_width=True):
            edit_signals_dialog("buy", available_cols)

    # Sell Signal
    with st.sidebar.expander("🔴 매도 시그널", expanded=False):
        sell_group = st.session_state.current_strat.get("sell_signal")
        if not sell_group or not sell_group.get("conditions"):
            st.info("매도 조건 없음")
        else:
            st.markdown(f"논리: **{sell_group['logic']}**")
            for c in sell_group["conditions"]:
                st.caption(f"• {c['type']}: {c.get('col_a', '')} {c.get('op', '')} {c.get('col_b', c.get('constant_value', ''))}")
        if st.button("매도 조건 편집", key="sb_edit_sell", use_container_width=True):
            edit_signals_dialog("sell", available_cols)

    # Save/Run
    st.sidebar.divider()
    strat_name = st.sidebar.text_input("전략 이름", value=st.session_state.current_strat.get("name", "신규 전략"), key="sb_name")
    
    col_run, col_save = st.sidebar.columns(2)
    run_clicked = col_run.button("🚀 실행", type="primary", use_container_width=True)
    save_clicked = col_save.button("💾 저장", type="primary", use_container_width=True)
    
    return run_clicked, save_clicked, strat_name

# ─── Main Page Renderer ───────────────────────────────────────────────────────

def render_strategy_page():
    from src.analysis.indicators import calculate_indicators
    from src.analysis.strategy_engine import backtest, prepare_strategy_data
    from src.data_pipeline.loader import load_indicator_config, MAJOR_KOSPI_STOCKS, format_number, load_ohlcv

    # Initialize current strategy in session state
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

    # Get data from dashboard-level session state
    ticker = st.session_state.get("current_ticker", "005930")
    start_date = st.session_state.get("start_date", datetime.now() - timedelta(days=365*3))
    end_date = st.session_state.get("end_date", datetime.now())
    sel_name = st.session_state.get("current_stock_label", "삼성전자").split(' (')[0]

    # Load data for indicators
    df, available_cols = prepare_strategy_data(ticker, start_date, end_date)
    if df is None:
        available_cols = []

    # 1. Sidebar
    run_clicked, save_clicked, strat_name = render_strategy_sidebar(available_cols, ticker, sel_name)

    # 2. Main Content
    # Main Content Header
    st.markdown(f"## :material/architecture: {strat_name}")
    
    if "st_result" not in st.session_state:
        st.info("왼쪽 사이드바에서 전략을 설정하고 '🚀 실행' 버튼을 클릭하세요.", icon="👈")

    # Execution & Save Logic
    if save_clicked:
        st.session_state.current_strat["name"] = strat_name
        st.session_state.current_strat["stock"] = {"code": ticker, "name": sel_name}
        st.session_state.current_strat["period"] = {"start": str(start_date), "end": str(end_date)}
        
        # Add basic metrics if available
        if "st_result" in st.session_state:
            st.session_state.current_strat["metrics"] = st.session_state.st_result.get("metrics", {})
            
        path = save_strategy(strat_name, st.session_state.current_strat)
        st.success(f"전략 저장 완료: `{path}`")

    if run_clicked and df is not None:
        with st.spinner("백테스트 실행 중..."):
            result = backtest(
                df=df,
                buy_rule_group=st.session_state.current_strat.get("buy_signal"),
                sell_rule_group=st.session_state.current_strat.get("sell_signal"),
                initial_cash=st.session_state.current_strat["initial_cash"],
                signal_buy_qty=int(st.session_state.current_strat.get("signal_buy_qty", 1)),
                sell_mode=st.session_state.current_strat["sell_mode"],
                sell_qty=int(st.session_state.current_strat.get("sell_qty", 1)),
                sell_pct=float(st.session_state.current_strat.get("sell_pct", 0.5)),
                buy_mode=st.session_state.current_strat["buy_mode"],
                allow_short=st.session_state.current_strat["allow_short"]
                # Add DCA params if needed (optional for now)
            )

        st.session_state["st_result"] = result
        st.session_state["st_df"] = df
        st.session_state["st_initial_cash"] = st.session_state.current_strat["initial_cash"]
        st.session_state["st_ticker_name"] = sel_name
        
        save_result(strat_name, ticker, f"{start_date}_{end_date}", result["metrics"])

    # Results Display (Main Area)
    if "st_result" in st.session_state:
        result = st.session_state["st_result"]
        df = st.session_state["st_df"]
        initial_cash = st.session_state["st_initial_cash"]
        ticker_name = st.session_state["st_ticker_name"]
        metrics = result["metrics"]
        pv_df = result["portfolio_value"]

        # Metrics & Charts same as before but in main content
        st.markdown("#### :material/analytics: 분석 결과")
        mcols1 = st.columns(4)
        mcols1[0].metric("최종 수익률", f"{metrics.get('total_return', 0):.2f}%")
        mcols1[1].metric("CAGR", f"{metrics.get('cagr', 0):.2f}%")
        mcols1[2].metric("Sharpe", f"{metrics.get('sharpe', 0):.2f}")
        mcols1[3].metric("MDD", f"{metrics.get('max_drawdown', 0):.2f}%")
        
        st.plotly_chart(build_strategy_chart(df, result, ticker_name), use_container_width=True)
        st.plotly_chart(build_pnl_chart(pv_df, initial_cash), use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(build_trade_step_chart(result["trades"], initial_cash), use_container_width=True)
        with c2:
            st.plotly_chart(build_return_dist_chart(result.get("trade_returns", [])), use_container_width=True)

            # ── Trade log ──
            if not result["trades"].empty:
                with st.expander(":material/list: 거래 내역"):
                    trades_display = result["trades"].copy()
                    trades_display["price"] = trades_display["price"].apply(format_number)
                    st.dataframe(trades_display, use_container_width=True)

            # ── Parameter Sweep (Sensitivity Analysis) ──
            st.divider()
            st.subheader(":material/tune: 민감도 분석 (Parameter Sweep)")
            with st.expander("민감도 분석 설정"):
                st.info("비교하려는 파라미터 범위를 설정하세요. 조합별 백테스트가 자동으로 수행됩니다.")
                sweep_col1, sweep_col2 = st.columns(2)
                with sweep_col1:
                    sweep_param_x = st.selectbox("X축 파라미터", ["signal_buy_qty", "sell_qty", "sell_pct", "initial_cash"], index=0, key="sweep_x")
                    sweep_range_x = st.text_input("X 범위 (예: 1,2,3,4,5)", value="1,2,3,4,5", key="sweep_range_x")
                with sweep_col2:
                    sweep_param_y = st.selectbox("Y축 파라미터", ["signal_buy_qty", "sell_qty", "sell_pct", "initial_cash"], index=1, key="sweep_y")
                    sweep_range_y = st.text_input("Y 범위 (예: 0.2, 0.4, 0.6, 0.8, 1.0)", value="0.2, 0.5, 0.8", key="sweep_range_y")
                
                sweep_metric = st.selectbox("최적화 지표", ["total_return", "sharpe", "max_drawdown", "win_rate"], index=0, key="sweep_metric")
                
                if st.button("분석 실행", use_container_width=True, type="secondary", key="btn_run_sweep"):
                    try:
                        rx = [float(i.strip()) for i in sweep_range_x.split(",")]
                        ry = [float(i.strip()) for i in sweep_range_y.split(",")]
                        param_ranges = {sweep_param_x: rx, sweep_param_y: ry}
                        
                        from src.analysis.strategy_engine import run_parameter_sweep
                        # Use values from current_strat
                        cs = st.session_state.current_strat
                        sweep_base_params = {
                            "buy_rule_group": cs.get("buy_signal"),
                            "sell_rule_group": cs.get("sell_signal"),
                            "initial_cash": cs.get("initial_cash", 10_000_000),
                            "signal_buy_qty": cs.get("signal_buy_qty", 1),
                            "sell_mode": cs.get("sell_mode", "fixed"),
                            "sell_qty": cs.get("sell_qty", 1),
                            "sell_pct": cs.get("sell_pct", 0.5),
                            "buy_mode": cs.get("buy_mode", "signal"),
                            "allow_short": cs.get("allow_short", False)
                        }
                        
                        with st.spinner("파라미터 조합 분석 중..."):
                            sweep_results = run_parameter_sweep(df, param_ranges, sweep_base_params)
                            
                        if not sweep_results.empty:
                            pivot_df = sweep_results.pivot(index=sweep_param_y, columns=sweep_param_x, values=sweep_metric)
                            fig_sweep = go.Figure(data=go.Heatmap(
                                z=pivot_df.values,
                                x=pivot_df.columns,
                                y=pivot_df.index,
                                colorscale='Viridis',
                                text=pivot_df.values,
                                texttemplate="%{text:.2f}"
                            ))
                            fig_sweep.update_layout(title=f"민감도 분석: {sweep_metric}", xaxis_title=sweep_param_x, yaxis_title=sweep_param_y)
                            st.plotly_chart(fig_sweep, use_container_width=True)
                            st.dataframe(sweep_results.sort_values(sweep_metric, ascending=False), use_container_width=True)
                    except Exception as e:
                        st.error(f"분석 도중 오류 발생: {e}")
