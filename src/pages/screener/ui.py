"""
Market Screener page.
코스피 전종목 스크리닝 + 로컬 캐시 + 지표 기반 자동 기간 설정.
"""

import streamlit as st
import pandas as pd
import os
import json
import datetime

from src.shared.constants.paths import (
    SCREENER_SNAPSHOT_PATH,
    SCREENER_FILTERS_PATH,
    WATCHLISTS_PATH,
)
from src.shared.utils.formatting import format_number, format_ratio
from src.widgets.ai_chat.content_blocks import ContentBlock, ContentPage
from src.widgets.ai_chat.section import render_chat_page
from src.widgets.ai_chat.data_interpreter import interpret_screener


# ─── 관심 목록 (Watchlist) 관리 ─────────────────────────────────────────────────

def _load_watchlists() -> dict[str, list[dict]]:
    """관심 목록 로드. {name: [{"Code": ..., "Name": ...}, ...]}"""
    if os.path.exists(WATCHLISTS_PATH):
        try:
            with open(WATCHLISTS_PATH, "r") as fp:
                return json.load(fp)
        except Exception:
            pass
    return {}


def _save_watchlists(watchlists: dict):
    os.makedirs(os.path.dirname(WATCHLISTS_PATH), exist_ok=True)
    with open(WATCHLISTS_PATH, "w") as fp:
        json.dump(watchlists, fp, indent=2, ensure_ascii=False)


# ─── 스냅샷 갱신 다이얼로그 ───────────────────────────────────────────────────

@st.dialog("📊 스냅샷 갱신", width="large")
def _snapshot_refresh_dialog():
    """스냅샷 갱신 팝업: 종목 범위 선택 → 기간 입력 → 실행."""

    # 종목 범위 선택
    mode = st.radio(
        "종목 범위",
        ["로컬 보유 종목", "코스피 전종목", "관심 목록"],
        horizontal=True,
        key="dlg_stock_mode",
        help="로컬: 이미 다운된 종목 / 전종목: KOSPI 전체 / 관심 목록: 저장된 그룹",
    )

    # 관심 목록 선택 (모드가 관심 목록일 때)
    selected_watchlist = None
    if mode == "관심 목록":
        wl = _load_watchlists()
        if not wl:
            st.warning("저장된 관심 목록이 없습니다. 먼저 관심 목록을 만들어 주세요.")
            return
        selected_watchlist = st.selectbox(
            "관심 목록 선택", list(wl.keys()), key="dlg_watchlist_select"
        )

    col1, col2 = st.columns(2)
    with col1:
        analysis_days = st.number_input(
            "분석 기간 (일)",
            value=7,
            min_value=1,
            max_value=3650,
            step=7,
            key="dlg_analysis_days",
            help="OHLCV 데이터 분석 기간. 지표 계산용 warm-up은 자동 추가됩니다.",
        )
    with col2:
        from src.features.screener.engine import get_warmup_for_indicators
        warmup = get_warmup_for_indicators()
        st.metric("지표 Warm-up", f"{warmup}일", help="MA(60) 등 지표 계산에 필요한 추가 기간")

    st.info(
        "💡 이미 로컬에 캐시된 OHLCV 데이터는 다시 다운로드하지 않습니다.",
        icon=":material/info:",
    )

    if st.button(
        "🚀 갱신 시작", type="primary", use_container_width=True, key="dlg_run_btn"
    ):
        _run_snapshot_update(mode, analysis_days, selected_watchlist)


def _run_snapshot_update(mode: str, analysis_days: int, watchlist_name: str | None = None):
    """스냅샷 갱신 실행 (progress bar 포함)."""
    from src.features.screener.engine import update_screener_snapshot

    stock_list = None
    if mode == "코스피 전종목":
        from src.data_pipeline.stock_universe import load_kospi_stocks
        stocks_df = load_kospi_stocks()
        if stocks_df.empty:
            st.error("종목 목록을 가져올 수 없습니다.")
            return
        stock_list = stocks_df.to_dict("records")
        st.info(f"코스피 {len(stock_list)}종목 대상 스냅샷 생성...")
    elif mode == "관심 목록" and watchlist_name:
        wl = _load_watchlists()
        stock_list = wl.get(watchlist_name, [])
        if not stock_list:
            st.error(f"'{watchlist_name}' 관심 목록이 비어 있습니다.")
            return
        st.info(f"관심 목록 '{watchlist_name}' ({len(stock_list)}종목) 스냅샷 생성...")
    else:
        st.info("로컬 보유 종목 대상 스냅샷 생성...")

    progress_bar = st.progress(0)
    status_text = st.empty()

    def _progress(current, total, symbol, name, status):
        pct = current / total
        progress_bar.progress(pct, text=f"{current}/{total}")
        status_text.caption(f"{name} ({symbol}) — {status}")

    success = update_screener_snapshot(
        stock_list=stock_list,
        analysis_days=analysis_days,
        progress_callback=_progress,
    )

    progress_bar.empty()
    status_text.empty()

    if success:
        st.success("스냅샷 갱신 완료!")
        st.rerun()
    else:
        st.error("스냅샷 생성 실패. 데이터를 확인해 주세요.")


# ─── 관심 목록 관리 다이얼로그 ─────────────────────────────────────────────────

@st.dialog("⭐ 관심 목록 관리", width="large")
def _watchlist_manage_dialog():
    """관심 목록 생성/편집/삭제 다이얼로그."""
    watchlists = _load_watchlists()

    tab_create, tab_edit = st.tabs(["새로 만들기", "편집 / 삭제"])

    # ── 탭1: 새로 만들기 ──
    with tab_create:
        new_name = st.text_input("목록 이름", placeholder="예: 방산/에너지", key="wl_new_name")

        st.markdown("##### 종목 추가 방식")
        add_mode = st.radio(
            "방식 선택", ["전종목에서 검색", "섹터로 추가", "직접 입력"],
            horizontal=True, key="wl_add_mode", label_visibility="collapsed",
        )

        selected_stocks = []

        if add_mode == "전종목에서 검색":
            from src.data_pipeline.stock_universe import load_kospi_stocks
            all_stocks = load_kospi_stocks()
            if not all_stocks.empty:
                options = [
                    f"{r['Name']} ({r['Code']})"
                    for _, r in all_stocks.iterrows()
                ]
                picked = st.multiselect(
                    "종목 검색", options, key="wl_search_pick",
                    placeholder="종목명 또는 코드로 검색...",
                )
                for p in picked:
                    # "삼성전자 (005930)" → Code, Name
                    name_part = p.rsplit(" (", 1)[0]
                    code_part = p.rsplit("(", 1)[1].rstrip(")")
                    selected_stocks.append({"Code": code_part, "Name": name_part})

        elif add_mode == "섹터로 추가":
            from src.data_pipeline.stock_universe import load_kospi_stocks
            all_stocks = load_kospi_stocks()
            if not all_stocks.empty and "Sector" in all_stocks.columns:
                sectors = sorted(all_stocks["Sector"].dropna().unique())
                sectors = [s for s in sectors if s.strip()]
                if sectors:
                    picked_sectors = st.multiselect(
                        "섹터 선택", sectors, key="wl_sector_pick",
                    )
                    if picked_sectors:
                        filtered = all_stocks[all_stocks["Sector"].isin(picked_sectors)]
                        selected_stocks = filtered[["Code", "Name"]].to_dict("records")
                        st.caption(f"{len(selected_stocks)}개 종목이 선택됩니다.")
                else:
                    st.caption("섹터 정보가 없습니다. '전종목에서 검색'을 이용하세요.")

        elif add_mode == "직접 입력":
            raw = st.text_area(
                "종목 코드 입력 (쉼표 또는 줄바꿈 구분)",
                placeholder="005930, 000660, 035420\n또는 한 줄에 하나씩",
                key="wl_raw_input",
            )
            if raw.strip():
                codes = [c.strip() for c in raw.replace("\n", ",").split(",") if c.strip()]
                for c in codes:
                    selected_stocks.append({"Code": c, "Name": c})

        if selected_stocks:
            st.caption(f"선택된 종목: {len(selected_stocks)}개")

        if st.button(
            "✅ 목록 저장", type="primary", use_container_width=True,
            disabled=not (new_name and selected_stocks),
            key="wl_save_btn",
        ):
            watchlists[new_name.strip()] = selected_stocks
            _save_watchlists(watchlists)
            st.success(f"'{new_name}' 목록 저장 완료! ({len(selected_stocks)}종목)")
            st.rerun()

    # ── 탭2: 편집/삭제 ──
    with tab_edit:
        if not watchlists:
            st.info("저장된 관심 목록이 없습니다.")
        else:
            for wl_name, wl_stocks in watchlists.items():
                with st.expander(f"**{wl_name}** ({len(wl_stocks)}종목)"):
                    if wl_stocks:
                        display = pd.DataFrame(wl_stocks)
                        st.dataframe(display, use_container_width=True, hide_index=True, height=200)

                    if st.button(
                        f"🗑 '{wl_name}' 삭제",
                        key=f"wl_del_{wl_name}",
                        type="secondary",
                    ):
                        del watchlists[wl_name]
                        _save_watchlists(watchlists)
                        st.success(f"'{wl_name}' 삭제됨")
                        st.rerun()


# ─── 스크리너 사이드바 ─────────────────────────────────────────────────────────

def _render_screener_sidebar(df: pd.DataFrame | None):
    """스크리너 사이드바: 스냅샷 갱신 + 관심 목록 + 필터 관리."""
    with st.sidebar:
        # ── 스냅샷 갱신 버튼 ──
        if st.button(
            "스냅샷 갱신",
            icon=":material/refresh:",
            type="primary",
            use_container_width=True,
            key="screener_refresh_btn",
        ):
            _snapshot_refresh_dialog()

        if df is not None:
            snap_date = ""
            if "Snapshot_Date" in df.columns:
                snap_date = pd.to_datetime(df["Snapshot_Date"]).max()
                snap_date = snap_date.strftime("%Y-%m-%d %H:%M") if pd.notna(snap_date) else ""
            st.caption(f"📸 {len(df)}종목 | {snap_date}")

        # ── 관심 목록 선택/관리 ──
        st.markdown("### :material/star: 관심 목록")
        watchlists = _load_watchlists()
        wl_names = list(watchlists.keys())

        if wl_names:
            # 현재 선택된 관심 목록
            active_wl = st.selectbox(
                "목록 선택",
                ["전체"] + wl_names,
                key="screener_active_watchlist",
                label_visibility="collapsed",
            )
            # 관심 목록으로 필터링할 경우 session_state에 저장
            st.session_state["screener_watchlist_filter"] = (
                None if active_wl == "전체" else active_wl
            )
        else:
            st.session_state["screener_watchlist_filter"] = None

        if st.button(
            "관심 목록 관리",
            icon=":material/edit:",
            use_container_width=True,
            key="screener_watchlist_manage_btn",
        ):
            _watchlist_manage_dialog()

        st.divider()

        # ── 필터 관리 섹션 ──
        if df is not None and not df.empty:
            _render_filter_management(df)


def _render_filter_management(df: pd.DataFrame):
    """사이드바 필터 관리 UI."""
    st.markdown("### :material/filter_alt: 필터 관리")

    if st.session_state.screener_filters:
        for i, f in enumerate(st.session_state.screener_filters):
            f_key = f"filter_{i}_{f['id']}"
            min_key = f"filter_{i}_min"
            max_key = f"filter_{i}_max"

            low_bound, high_bound = _get_filter_bounds(f, df)

            # inf 값은 clamping 하지 않음
            cur_min = st.session_state.get(min_key, f["min"])
            cur_max = st.session_state.get(max_key, f["max"])
            if cur_min != float('-inf'):
                cur_min = max(low_bound, min(cur_min, high_bound))
            if cur_max != float('inf'):
                cur_max = max(low_bound, min(cur_max, high_bound))
            st.session_state[min_key] = cur_min
            st.session_state[max_key] = cur_max

            with st.expander(f"**{f['label']}**", expanded=st.session_state.get(f"{f_key}_editing", False)):
                col_act, col_del = st.columns([0.8, 0.2])
                active_val = col_act.checkbox("활성화", value=f.get("active", True), key=f"{f_key}_act_sb")
                if active_val != f.get("active"):
                    f["active"] = active_val
                    _save_screener_filters()

                if col_del.button(" ", icon=":material/delete:", key=f"{f_key}_del_sb", help="필터 삭제"):
                    for k in [min_key, max_key, f"{f_key}_editing"]:
                        st.session_state.pop(k, None)
                    st.session_state.screener_filters.pop(i)
                    _save_screener_filters()
                    st.rerun()

                # ── 제한 없음 체크박스 ──
                c_nolim_min, c_nolim_max = st.columns(2)
                no_min = c_nolim_min.checkbox(
                    "하한 없음 (-∞)", value=(f.get("min") == float('-inf')),
                    key=f"{f_key}_no_min",
                )
                no_max = c_nolim_max.checkbox(
                    "상한 없음 (+∞)", value=(f.get("max") == float('inf')),
                    key=f"{f_key}_no_max",
                )

                # ── 슬라이더 (양쪽 다 제한 없음이면 숨김) ──
                if not (no_min and no_max):
                    slider_lo = float(low_bound)
                    slider_hi = float(high_bound)
                    slider_val_lo = slider_lo if no_min else float(st.session_state[min_key])
                    slider_val_hi = slider_hi if no_max else float(st.session_state[max_key])
                    # clamp to bounds
                    slider_val_lo = max(slider_lo, min(slider_val_lo, slider_hi))
                    slider_val_hi = max(slider_lo, min(slider_val_hi, slider_hi))
                    if slider_val_lo > slider_val_hi:
                        slider_val_lo, slider_val_hi = slider_val_hi, slider_val_lo

                    def _on_slider(mk=min_key, xk=max_key, sk=f"{f_key}_slider_sb",
                                   _no_min=no_min, _no_max=no_max):
                        lo, hi = st.session_state[sk]
                        if not _no_min:
                            st.session_state[mk] = float(lo)
                        if not _no_max:
                            st.session_state[xk] = float(hi)

                    st.slider(
                        "범위", slider_lo, slider_hi,
                        value=(slider_val_lo, slider_val_hi),
                        key=f"{f_key}_slider_sb",
                        on_change=_on_slider,
                        disabled=(no_min and no_max),
                    )

                # ── Min / Max 입력 ──
                c_min, c_max = st.columns(2)
                inp_min = c_min.number_input(
                    "Min", value=float(low_bound if no_min else st.session_state[min_key]),
                    key=f"{f_key}_min_inp", disabled=no_min,
                )
                inp_max = c_max.number_input(
                    "Max", value=float(high_bound if no_max else st.session_state[max_key]),
                    key=f"{f_key}_max_inp", disabled=no_max,
                )

                # ── 값 반영 ──
                if no_min:
                    f["min"] = float('-inf')
                else:
                    if inp_min != st.session_state[min_key]:
                        st.session_state[min_key] = inp_min
                    f["min"] = st.session_state[min_key]

                if no_max:
                    f["max"] = float('inf')
                else:
                    if inp_max != st.session_state[max_key]:
                        st.session_state[max_key] = inp_max
                    f["max"] = st.session_state[max_key]

                _save_screener_filters()

    st.divider()
    st.markdown("#### :material/add: 새 필터 추가")
    available_metrics = [
        c for c in df.columns
        if c not in ("Name", "Code", "Snapshot_Date", "Date", "Change")
    ]
    new_metric = st.selectbox("지표 선택", available_metrics, key="sb_new_metric")
    if st.button("필터 추가", icon=":material/add:", use_container_width=True):
        col_min = float(df[new_metric].quantile(0.1)) if new_metric in df.columns else 0.0
        col_max = float(df[new_metric].quantile(0.9)) if new_metric in df.columns else 100.0
        new_f = {"id": new_metric, "label": new_metric, "min": col_min, "max": col_max, "active": True}
        st.session_state.screener_filters.append(new_f)
        ni = len(st.session_state.screener_filters) - 1
        st.session_state[f"filter_{ni}_min"] = col_min
        st.session_state[f"filter_{ni}_max"] = col_max
        _save_screener_filters()
        st.rerun()


def _get_filter_bounds(f: dict, df: pd.DataFrame) -> tuple[float, float]:
    """필터 지표에 따른 슬라이더 범위 결정."""
    fid = f["id"]
    if "RSI" in fid or "pctb" in fid:
        return 0.0, 100.0
    elif "Pct" in fid or "Change" in fid:
        return -30.0, 30.0
    elif fid in df.columns:
        lo = float(df[fid].min()) if not df[fid].isna().all() else 0.0
        hi = float(df[fid].max()) if not df[fid].isna().all() else 1e6
        return lo, hi
    return -100.0, 100.0


# ─── 필터 영속화 ────────────────────────────────────────────────────────────────

def _load_screener_filters() -> list[dict]:
    if os.path.exists(SCREENER_FILTERS_PATH):
        try:
            with open(SCREENER_FILTERS_PATH, "r") as fp:
                data = json.load(fp)
            # "inf"/"-inf" 문자열 → float 복원
            for f in data:
                if f.get("min") == "inf":
                    f["min"] = float('inf')
                elif f.get("min") == "-inf":
                    f["min"] = float('-inf')
                if f.get("max") == "inf":
                    f["max"] = float('inf')
                elif f.get("max") == "-inf":
                    f["max"] = float('-inf')
            return data
        except Exception:
            pass
    return [
        {"id": "RSI_14", "label": "RSI (14)", "min": 30.0, "max": 70.0, "active": True},
        {"id": "Pct_Change_1D", "label": "가격 등락률 (1일)", "min": -5.0, "max": 5.0, "active": False},
    ]


def _save_screener_filters():
    os.makedirs(os.path.dirname(SCREENER_FILTERS_PATH), exist_ok=True)
    # float('inf') → "inf" 문자열로 변환 (JSON 호환)
    serializable = []
    for f in st.session_state.screener_filters:
        sf = dict(f)
        if sf.get("min") == float('-inf'):
            sf["min"] = "-inf"
        elif sf.get("min") == float('inf'):
            sf["min"] = "inf"
        if sf.get("max") == float('inf'):
            sf["max"] = "inf"
        elif sf.get("max") == float('-inf'):
            sf["max"] = "-inf"
        serializable.append(sf)
    with open(SCREENER_FILTERS_PATH, "w") as fp:
        json.dump(serializable, fp, indent=4)


# ─── 메인 렌더 ──────────────────────────────────────────────────────────────────

def render_screener_page():
    # 필터 세션 초기화
    if "screener_filters" not in st.session_state:
        st.session_state.screener_filters = _load_screener_filters()

    for i, f in enumerate(st.session_state.screener_filters):
        for suffix in ("min", "max"):
            k = f"filter_{i}_{suffix}"
            if k not in st.session_state:
                st.session_state[k] = float(f[suffix])

    # 스냅샷 로드
    df = None
    if os.path.exists(SCREENER_SNAPSHOT_PATH):
        try:
            df = pd.read_parquet(SCREENER_SNAPSHOT_PATH)
            # Code/Name이 없는 행 제거
            if df is not None and not df.empty:
                df = df.dropna(subset=["Code", "Name"])
                df = df[
                    (df["Code"].astype(str).str.strip() != "")
                    & (df["Name"].astype(str).str.strip() != "")
                ]
        except Exception:
            pass

    # 사이드바
    _render_screener_sidebar(df)

    # 스냅샷 없음
    if df is None or df.empty:
        st.warning("스크리너 데이터가 없습니다. 사이드바에서 '스냅샷 갱신'을 눌러주세요.")
        return

    # ── 관심 목록 필터 적용 ──
    active_wl_name = st.session_state.get("screener_watchlist_filter")
    if active_wl_name:
        wl = _load_watchlists()
        wl_stocks = wl.get(active_wl_name, [])
        if wl_stocks:
            wl_codes = {s["Code"] for s in wl_stocks}
            df = df[df["Code"].astype(str).isin(wl_codes)]
            if df.empty:
                st.info(f"관심 목록 '{active_wl_name}'에 해당하는 종목이 스냅샷에 없습니다.")
                return

    # ── 필터 적용 ──
    mask = pd.Series(True, index=df.index)
    for f in st.session_state.screener_filters:
        if f["active"] and f["id"] in df.columns:
            mask &= (df[f["id"]] >= f["min"]) & (df[f["id"]] <= f["max"])

    satisfied_df = df[mask].copy()
    unsatisfied_df = df[~mask].copy()

    # ── 표시 컬럼 ──
    base_cols = ["Name", "Code", "Close", "Pct_Change_1D", "Pct_Change_5D"]
    indicator_cols = [
        c for c in df.columns
        if c not in base_cols + ["Snapshot_Date", "Date", "Open", "High", "Low",
                                  "Volume", "Change", "Code", "Name"]
    ]
    display_cols = base_cols + sorted(indicator_cols)

    # ── AI context 준비 ──
    active_filters = [f for f in st.session_state.screener_filters if f.get("active")]
    def _fmt_bound(v):
        if v == float('inf'):
            return "∞"
        if v == float('-inf'):
            return "-∞"
        return f"{v:.1f}"
    filter_desc = ", ".join(f"{f['label']}({_fmt_bound(f['min'])} – {_fmt_bound(f['max'])})" for f in active_filters) if active_filters else "없음"
    top_stocks = satisfied_df.head(10)[["Name", "Code", "Close"]].to_string(index=False) if not satisfied_df.empty else "없음"

    def _build_screener_context():
        return f"""
- 적용 필터: {filter_desc}
- 조건 만족 종목 수: {len(satisfied_df)} / 전체 {len(df)}종목
- 상위 10개 종목:
{top_stocks}
- 필터별 통과율: {', '.join(f"{f['label']}: {(df[f['id']].between(f['min'], f['max'])).sum()}/{len(df)}" for f in active_filters if f['id'] in df.columns)}
"""

    screener_prompts = {
        "1. AI 필터 제어": [
            {"label": "과매도 종목 찾기", "prompt": "RSI가 30 이하인 과매도 종목을 찾아줘. 필터를 설정하고 결과를 보여줘."},
            {"label": "급등 종목 스크리닝", "prompt": "5일 등락률이 5% 이상인 급등 종목을 필터링해줘."},
            {"label": "필터 초기화", "prompt": "모든 필터를 비활성화해줘."},
        ],
        "2. 스크리닝 인사이트": [
            {"label": "모멘텀 종목 분석", "prompt": "현재 스크리닝된 종목들의 모멘텀(RSI, 가격 변동률) 패턴을 분석하고, 단기 상승 가능성이 높은 종목 Top 3를 선정해줘."},
            {"label": "필터 조합 추천", "prompt": "현재 필터 설정을 바탕으로, 더 효과적인 스크리닝을 위한 추가 필터 조합이나 임계값 조정을 추천해줘."},
            {"label": "이상 종목 탐지", "prompt": "스크리닝된 종목 중 기술적 지표가 극단적인 값을 보이는 이상 종목(과매수/과매도/급등/급락)을 식별하고 원인을 분석해줘."},
        ],
        "3. 시장 진단": [
            {"label": "섹터 분포 분석", "prompt": "스크리닝 결과의 섹터별 분포를 분석하고, 특정 섹터에 종목이 집중되어 있다면 그 이유와 시장 시사점을 알려줘."},
            {"label": "변동성 진단", "prompt": "스크리닝된 종목들의 변동성 수준을 진단하고, 현재 시장이 고변동성 국면인지 저변동성 국면인지 판단해줘."},
        ],
    }

    # ── 본문 → ContentPage ──
    satisfied_records = _format_display_df(satisfied_df, display_cols).to_dict("records") if not satisfied_df.empty else []
    unsatisfied_records = _format_display_df(unsatisfied_df, display_cols).to_dict("records") if not unsatisfied_df.empty else []

    interpretation = interpret_screener(
        satisfied_df=satisfied_df,
        unsatisfied_df=unsatisfied_df,
        active_filters=active_filters,
        total_count=len(df),
    )

    page_content = ContentPage(
        blocks=[
            ContentBlock(
                kind="dataframe",
                data=satisfied_records,
                title=f"✅ 만족 ({len(satisfied_df)}개)",
                comment=f"{len(active_filters)}개 필터 조건을 충족하는 종목입니다. 행을 선택하여 관심 목록에 추가할 수 있습니다.",
                selectable=True,
            ),
            ContentBlock(
                kind="dataframe",
                data=unsatisfied_records,
                title=f"❌ 미달 ({len(unsatisfied_df)}개)",
                comment="필터 조건을 만족하지 않는 종목입니다.",
                selectable=True,
            ),
        ],
        summary=interpretation,
    )

    # ── 채팅 = 메인 UI ──
    from src.agents.tools.screener_tools import (
        SCREENER_TOOL_DECLARATIONS,
        create_screener_tool_executor,
    )
    render_chat_page(
        page_key="screener",
        page_label="스크리너",
        agent_name="ScreenerAnalyst",
        agent_role=(
            "주식 스크리닝 및 필터 분석 전문가. "
            "사용자의 요청에 따라 스크리너 필터를 설정, 추가, 제거할 수 있습니다. "
            "필터를 변경한 후에는 반드시 get_screener_results를 호출하여 결과를 확인하세요. "
            "사용 가능한 지표: RSI_14, MA_20, MA_60, MACD_macd, MACD_signal, MACD_hist, "
            "BB_pctb, BB_upper, BB_lower, BB_mid, Pct_Change_1D, Pct_Change_5D, Close, Volume"
        ),
        build_context=_build_screener_context,
        page_content=page_content,
        quick_prompts=screener_prompts,
        tools=SCREENER_TOOL_DECLARATIONS,
        tool_executor=create_screener_tool_executor(df),
    )


def _format_display_df(target_df: pd.DataFrame, display_cols: list[str]) -> pd.DataFrame:
    """표시용 DataFrame 포맷."""
    if target_df.empty:
        return target_df
    actual_cols = [c for c in display_cols if c in target_df.columns]
    t_df = target_df[actual_cols].copy()

    ratio_cols = [c for c in t_df.columns if any(k in c for k in ("Pct", "RSI", "pctb", "Change"))]
    price_cols = [c for c in t_df.columns if any(k in c for k in ("Close", "MA_", "upper", "lower", "mid"))]

    for col in ratio_cols:
        t_df[col] = t_df[col].apply(lambda x: format_ratio(x) if pd.notnull(x) else "N/A")
    for col in price_cols:
        t_df[col] = t_df[col].apply(lambda x: format_number(x) if pd.notnull(x) else "N/A")

    return t_df
