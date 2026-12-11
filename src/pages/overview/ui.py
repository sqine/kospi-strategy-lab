"""
Data Overview page.
통합 데이터 현황: OHLCV · 투자자 수급 · 매크로 — 필터링 + 선택 동기화.
"""

import streamlit as st
import pandas as pd
import os
import datetime as _dt
from datetime import datetime, timedelta

from src.shared.constants.stocks import MAJOR_KOSPI_STOCKS
from src.shared.constants.paths import OHLCV_DIR, MACRO_DIR, INVESTOR_DIR


# ═══════════════════════════════════════════════════════════════════════
#  공통 UI 헬퍼
# ═══════════════════════════════════════════════════════════════════════

def _inject_badge_css():
    """배지·메트릭 CSS 삽입."""
    st.markdown("""
        <style>
        .metric-container {
            background-color: #F8F9FA;
            padding: 15px 15px 12px;
            border-radius: 12px;
            border: 1px solid #E9ECEF;
            height: 100%;
            position: relative;
        }
        .metric-label { font-size: 0.9rem; color: #6c757d; margin-bottom: 5px; }
        .metric-value-row {
            display: flex;
            align-items: flex-end;
            justify-content: space-between;
        }
        .metric-value { font-size: 1.8rem; font-weight: 600; line-height: 1; }
        .metric-badge {
            display: inline-flex;
            align-items: center;
            gap: 4px;
            font-size: 0.7rem;
            font-weight: 500;
            padding: 2px 8px;
            border-radius: 12px;
            line-height: 1;
            margin-bottom: 3px;
        }
        .metric-badge.green {
            background-color: #d4edda;
            color: #155724;
        }
        .metric-badge.red {
            background-color: #f8d7da;
            color: #721c24;
        }
        .metric-badge.gray {
            background-color: #e9ecef;
            color: #495057;
        }
        .metric-badge .dot {
            width: 6px; height: 6px;
            border-radius: 50%;
            display: inline-block;
        }
        .metric-badge.green .dot { background-color: #28a745; }
        .metric-badge.red .dot { background-color: #dc3545; }
        .metric-badge.gray .dot { background-color: #6c757d; }
        </style>
    """, unsafe_allow_html=True)


def premium_metric(label: str, value: str, badge_text: str | None = None,
                   badge_color: str = "green"):
    """커스텀 메트릭 카드.
    badge_text  : 우측 하단에 작은 뱃지 텍스트 (예: "30개 종목")
    badge_color : "green" | "red" | "gray"
    """
    _inject_badge_css()
    if badge_text:
        badge_html = f'<span class="metric-badge {badge_color}"><span class="dot"></span>{badge_text}</span>'
    else:
        badge_html = ""
    html = (
        '<div class="metric-container">'
        f'<div class="metric-label">{label}</div>'
        '<div class="metric-value-row">'
        f'<span class="metric-value">{value}</span>'
        f'{badge_html}'
        '</div></div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def _estimate_sync_time(n_items: int, per_item_sec: float = 5.0,
                        extra_msg: str = "") -> str | None:
    """동기화 예상 시간 안내 메시지 생성."""
    if n_items == 0:
        return None
    est = n_items * per_item_sec
    if est < 60:
        time_str = f"약 {int(est)}초"
    else:
        mins = est / 60
        time_str = f"약 {mins:.0f}분"
    msg = f"⏱️ 예상 소요 시간: **{time_str}** ({n_items}개 × {per_item_sec:.0f}초)"
    if extra_msg:
        msg += f"\n\n{extra_msg}"
    return msg


def _render_sync_section(
    section_key: str,
    stats: list[dict],
    display_cols: list[str],
    name_col: str,
    code_col: str,
    run_sync_fn,
    per_item_sec: float = 5.0,
    extra_time_msg: str = "",
):
    """일괄 선택 체크박스 + 테이블 + 동기화 버튼 공통 패턴."""
    st.markdown('<div style="margin-top: 1.2rem;"></div>', unsafe_allow_html=True)

    # 개수 미리 계산
    cnt_upd = sum(1 for s in stats if s["_needs_update"] and not s["_is_missing"])
    cnt_mis = sum(1 for s in stats if s["_is_missing"])

    # 일괄 선택 체크박스 + 동기화 버튼
    c1, c2, c_spacer, c_btn = st.columns([2, 1.2, 1.5, 1.8])
    chk_upd = c1.checkbox(f"업데이트 필요 ({cnt_upd})", key=f"{section_key}_chk_upd")
    chk_mis = c2.checkbox(f"미수집 ({cnt_mis})", key=f"{section_key}_chk_mis")

    # 선택 조합 키 (체크박스 변경 시 data_editor 재생성용)
    scope_key = f"{chk_upd}_{chk_mis}"

    all_stats = stats

    if all_stats:
        def should_select(s):
            st_val = s.get("상태", s.get("정렬 상태", ""))
            # 투자자 수급: OHLCV 자체가 없으면 동기화 불가
            if st_val == "⬜ OHLCV 없음":
                return False
            selected = False
            if chk_upd and s["_needs_update"] and not s["_is_missing"]:
                selected = True
            if chk_mis and s["_is_missing"]:
                selected = True
            return selected

        # 선택 대상 수 미리 계산 (소요시간 안내용)
        pre_selected_count = sum(1 for s in all_stats if should_select(s))
        time_msg = _estimate_sync_time(pre_selected_count, per_item_sec, extra_time_msg)
        if time_msg and pre_selected_count > 0:
            st.info(time_msg)

        # 선택된 항목을 상단으로 정렬
        sorted_stats = sorted(all_stats, key=lambda s: (not should_select(s),))
        select_df = pd.DataFrame([
            {"선택": should_select(item), **{c: item[c] for c in display_cols}}
            for item in sorted_stats
        ])

        col_config = {"선택": st.column_config.CheckboxColumn("선택", default=False)}
        for c in display_cols:
            col_config[c] = st.column_config.TextColumn(c, disabled=True)

        edited_df = st.data_editor(
            select_df,
            column_config=col_config,
            hide_index=True,
            use_container_width=True,
            key=f"{section_key}_editor_{scope_key}",
        )

        selected_codes = set(
            edited_df.loc[edited_df["선택"] == True, code_col].tolist()  # noqa: E712
        )
        selected_items = [s for s in sorted_stats if s[code_col] in selected_codes]

        sync_btn = c_btn.button(
            f":material/sync: 동기화 ({len(selected_items)}개)",
            type="primary",
            use_container_width=True,
            disabled=len(selected_items) == 0,
            key=f"{section_key}_sync_btn",
        )

        if sync_btn:
            run_sync_fn(selected_items)
            st.rerun()

        # rerun 후 이전 동기화 결과 표시
        result_key = f"_sync_result_{section_key}"
        if result_key in st.session_state:
            r = st.session_state.pop(result_key)
            if r["level"] == "success":
                st.success(r["msg"])
            else:
                st.warning(r["msg"])
    else:
        c_btn.button(
            ":material/sync: 동기화 (0개)",
            type="primary",
            use_container_width=True,
            disabled=True,
            key=f"{section_key}_sync_btn",
        )
        st.info("대상 항목이 없습니다.")


# ═══════════════════════════════════════════════════════════════════════
#  1. OHLCV
# ═══════════════════════════════════════════════════════════════════════

def _load_ohlcv_stats() -> list[dict]:
    """전 종목 OHLCV 데이터 현황."""
    stats = []
    for stock in MAJOR_KOSPI_STOCKS:
        code, name = stock["Code"], stock["Name"]
        path = f"{OHLCV_DIR}/{code}.parquet"
        if os.path.exists(path):
            try:
                df = pd.read_parquet(path)
                df.index = pd.to_datetime(df.index)
                if df.empty:
                    raise ValueError("empty")
                last_date = df.index.max()
                days_old = (datetime.now() - last_date).days
                if days_old <= 3:
                    status = "✅ 최신"
                elif days_old <= 14:
                    status = f"🟡 {days_old}일 전"
                else:
                    status = f"🔴 {days_old}일 전"
                stats.append({
                    "종목명": name, "코드": code,
                    "행 수": len(df),
                    "시작일": df.index.min().strftime("%Y-%m-%d"),
                    "종료일": last_date.strftime("%Y-%m-%d"),
                    "상태": status,
                    "_days_old": days_old,
                    "_needs_update": days_old > 3,
                    "_is_missing": False,
                })
            except Exception:
                stats.append({
                    "종목명": name, "코드": code,
                    "행 수": 0, "시작일": "오류", "종료일": "오류",
                    "상태": "❌ 오류",
                    "_days_old": 9999, "_needs_update": True, "_is_missing": True,
                })
        else:
            stats.append({
                "종목명": name, "코드": code,
                "행 수": 0, "시작일": "미수집", "종료일": "미수집",
                "상태": "⬜ 없음",
                "_days_old": 9999, "_needs_update": True, "_is_missing": True,
            })
    return stats


def _run_ohlcv_sync(stock_list: list[dict]):
    """OHLCV 데이터를 smart_load_ohlcv 로 일괄 동기화."""
    from src.data_pipeline.smart_loader import smart_load_ohlcv
    import time as _time

    today = _dt.date.today()
    start_20y = today - _dt.timedelta(days=365 * 20)

    total = len(stock_list)
    progress_bar = st.progress(0)
    status_text = st.empty()

    success, fail = 0, 0
    fail_names = []
    stale_names = []  # 동기화했지만 최신 데이터가 없는 종목

    for i, item in enumerate(stock_list):
        code = item["코드"]
        name = item["종목명"]
        status_text.text(f"동기화 중: {name} ({code}) — {i+1}/{total}")
        try:
            df = smart_load_ohlcv(code, start_20y, today, save_cache=True)
            if df is not None and not df.empty:
                success += 1
                # 동기화 후 최신 여부 확인
                df.index = pd.to_datetime(df.index)
                last = df.index.max()
                days_old = (datetime.now() - last).days
                if days_old > 3:
                    stale_names.append(f"{name}(최신: {last.strftime('%m-%d')}, {days_old}일 전)")
            else:
                fail += 1
                fail_names.append(f"{name}(빈 데이터)")
        except Exception as e:
            fail += 1
            fail_names.append(f"{name}({e})")
        progress_bar.progress(min((i + 1) / total, 1.0))
        _time.sleep(0.3)

    progress_bar.empty()
    status_text.empty()

    msg = f"OHLCV 동기화 완료 — ✅ 성공: {success}"
    if fail:
        msg += f" | ❌ 실패: {fail}\n\n실패: {', '.join(fail_names)}"
    if stale_names:
        msg += f"\n\n⚠️ 동기화했으나 최신 데이터 없음: {', '.join(stale_names)}"
    level = "success" if fail == 0 and not stale_names else "warning"
    st.session_state["_sync_result_ohlcv"] = {"level": level, "msg": msg}


# ═══════════════════════════════════════════════════════════════════════
#  2. 투자자 수급
# ═══════════════════════════════════════════════════════════════════════

def _load_ohlcv_range(code: str):
    """OHLCV 파일에서 시작일/종료일 반환."""
    path = f"{OHLCV_DIR}/{code}.parquet"
    if not os.path.exists(path):
        return None, None
    try:
        df = pd.read_parquet(path)
        if df.empty:
            return None, None
        df.index = pd.to_datetime(df.index)
        return df.index.min(), df.index.max()
    except Exception:
        return None, None


def _load_investor_stats() -> list[dict]:
    """전 종목 OHLCV ↔ 투자자 수급 기간 비교."""
    stats = []
    for stock in MAJOR_KOSPI_STOCKS:
        code, name = stock["Code"], stock["Name"]
        ohlcv_start, ohlcv_end = _load_ohlcv_range(code)

        inv_path = f"{INVESTOR_DIR}/{code}_investor.parquet"
        inv_start = inv_end = None
        inv_rows = 0
        if os.path.exists(inv_path):
            try:
                df_inv = pd.read_parquet(inv_path)
                df_inv.index = pd.to_datetime(df_inv.index)
                if not df_inv.empty:
                    inv_start, inv_end = df_inv.index.min(), df_inv.index.max()
                    inv_rows = len(df_inv)
            except Exception:
                pass

        if ohlcv_start is None:
            status = "⬜ OHLCV 없음"
            gap_desc = "-"
            sync_start = None
            needs = False
        elif inv_rows == 0:
            status = "🔴 미수집"
            gap_desc = f"{ohlcv_start.strftime('%Y-%m-%d')} ~ {ohlcv_end.strftime('%Y-%m-%d')} 전체"
            sync_start = ohlcv_start.strftime("%Y%m%d")
            needs = True
        else:
            front_gap = max(0, (inv_start - ohlcv_start).days)
            back_gap = max(0, (ohlcv_end - inv_end).days)
            if front_gap <= 3 and back_gap <= 3:
                status = "✅ 일치"
                gap_desc = "-"
                sync_start = None
                needs = False
            else:
                parts = []
                if front_gap > 3:
                    parts.append(f"앞: {ohlcv_start.strftime('%m-%d')}~{inv_start.strftime('%m-%d')} ({front_gap}일)")
                if back_gap > 3:
                    parts.append(f"뒤: {inv_end.strftime('%m-%d')}~{ohlcv_end.strftime('%m-%d')} ({back_gap}일)")
                if front_gap > back_gap:
                    status = "🟡 앞쪽 부족"
                elif back_gap > front_gap:
                    status = "🟡 뒤쪽 부족"
                else:
                    status = "🟡 양쪽 부족"
                gap_desc = " / ".join(parts)
                sync_start = ohlcv_start.strftime("%Y%m%d")
                needs = True

        stats.append({
            "종목명": name, "코드": code,
            "OHLCV 기간": (f"{ohlcv_start.strftime('%Y-%m-%d')} ~ {ohlcv_end.strftime('%Y-%m-%d')}" if ohlcv_start else "없음"),
            "수급 기간": (f"{inv_start.strftime('%Y-%m-%d')} ~ {inv_end.strftime('%Y-%m-%d')}" if inv_start else "없음"),
            "수급 행수": inv_rows,
            "정렬 상태": status,
            "미수집 구간": gap_desc,
            "_needs_update": needs,
            "_is_missing": inv_rows == 0 and ohlcv_start is not None,
            "_sync_start": sync_start,
            "_ohlcv_start": ohlcv_start.strftime("%Y%m%d") if ohlcv_start else None,
        })
    return stats


def _run_investor_sync_smart(sync_targets: list[dict]):
    """투자자 수급 — OHLCV 기간 기준 갭 동기화."""
    from src.data_pipeline.investor_collector import sync_investor_data
    import time as _time

    total = len(sync_targets)
    progress_bar = st.progress(0)
    status_text = st.empty()

    success, skip, fail = 0, 0, 0
    fail_names = []
    stale_names = []

    for i, item in enumerate(sync_targets):
        code, name = item["코드"], item["종목명"]
        sync_start = item.get("_sync_start") or item.get("_ohlcv_start")
        status_text.text(f"동기화 중: {name} ({code}) — {i+1}/{total}")
        try:
            result = sync_investor_data(code, force_start_date=sync_start)
            if result is not None:
                success += 1
                # OHLCV 대비 여전히 갭이 있는지 확인
                ohlcv_start_str = item.get("_ohlcv_start")
                if ohlcv_start_str and hasattr(result, 'index') and not result.empty:
                    result.index = pd.to_datetime(result.index)
                    ohlcv_s, ohlcv_e = _load_ohlcv_range(code)
                    if ohlcv_s is not None:
                        front_gap = max(0, (result.index.min() - ohlcv_s).days)
                        back_gap = max(0, (ohlcv_e - result.index.max()).days)
                        if front_gap > 30 or back_gap > 3:
                            gaps = []
                            if front_gap > 30:
                                gaps.append(f"앞 {front_gap}일")
                            if back_gap > 3:
                                gaps.append(f"뒤 {back_gap}일")
                            stale_names.append(f"{name}({', '.join(gaps)} 부족)")
            else:
                skip += 1
        except Exception as e:
            fail += 1
            fail_names.append(f"{name}({e})")
        progress_bar.progress(min((i + 1) / total, 1.0))
        _time.sleep(0.2)

    progress_bar.empty()
    status_text.empty()

    parts = [f"✅ 성공: {success}"]
    if skip:
        parts.append(f"⏭️ 스킵: {skip}")
    if fail:
        parts.append(f"❌ 실패: {fail}")
    msg = f"수급 동기화 완료 — {' | '.join(parts)}"
    if fail:
        msg += f"\n\n실패: {', '.join(fail_names)}"
    if stale_names:
        msg += f"\n\n⚠️ 동기화했으나 OHLCV 대비 여전히 부족: {', '.join(stale_names)}"
    level = "success" if fail == 0 and not stale_names else "warning"
    st.session_state["_sync_result_inv"] = {"level": level, "msg": msg}


# ═══════════════════════════════════════════════════════════════════════
#  3. 매크로
# ═══════════════════════════════════════════════════════════════════════

def _load_macro_stats() -> list[dict]:
    """macro_settings.json 기반 매크로 지표 현황."""
    from src.data_pipeline.macro_collector import load_macro_config

    config = load_macro_config()
    indicators = config.get("active_indicators", [])
    stats = []

    for ind in indicators:
        ind_id = ind["id"]
        ind_name = ind["name"]
        source = ind["source"]
        path = f"{MACRO_DIR}/{ind_id}.parquet"

        if os.path.exists(path):
            try:
                df = pd.read_parquet(path)
                df.index = pd.to_datetime(df.index)
                if df.empty:
                    raise ValueError("empty")
                last_date = df.index.max()
                days_old = (datetime.now() - last_date).days
                if days_old <= 7:
                    status = "✅ 최신"
                elif days_old <= 30:
                    status = f"🟡 {days_old}일 전"
                else:
                    status = f"🔴 {days_old}일 전"
                stats.append({
                    "지표명": ind_name, "ID": ind_id, "소스": source,
                    "행 수": len(df),
                    "시작일": df.index.min().strftime("%Y-%m-%d"),
                    "종료일": last_date.strftime("%Y-%m-%d"),
                    "상태": status,
                    "_days_old": days_old,
                    "_needs_update": days_old > 7,
                    "_is_missing": False,
                    "_symbol": ind["symbol"],
                })
            except Exception:
                stats.append({
                    "지표명": ind_name, "ID": ind_id, "소스": source,
                    "행 수": 0, "시작일": "오류", "종료일": "오류",
                    "상태": "❌ 오류",
                    "_days_old": 9999, "_needs_update": True, "_is_missing": True,
                    "_symbol": ind["symbol"],
                })
        else:
            stats.append({
                "지표명": ind_name, "ID": ind_id, "소스": source,
                "행 수": 0, "시작일": "미수집", "종료일": "미수집",
                "상태": "⬜ 없음",
                "_days_old": 9999, "_needs_update": True, "_is_missing": True,
                "_symbol": ind["symbol"],
            })
    return stats


def _collect_single_macro(ind_id: str, symbol: str, source: str) -> bool:
    """단일 매크로 지표 수집. 성공 시 True."""
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365 * 20)
    start_str = start_date.strftime("%Y-%m-%d")
    end_str = end_date.strftime("%Y-%m-%d")

    os.makedirs(MACRO_DIR, exist_ok=True)

    if source == "yfinance":
        import yfinance as yf
        data = yf.download(symbol, start=start_str, end=end_str, progress=False)
        if data is not None and not data.empty:
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)
            data = data[["Close"]].copy()
            data.columns = ["Value"]
            data.index = pd.to_datetime(data.index)
            data.to_parquet(f"{MACRO_DIR}/{ind_id}.parquet")
            return True
    elif source == "fred":
        import pandas_datareader.data as web
        df = web.DataReader(symbol, "fred", start_date, end_date)
        if df is not None and not df.empty:
            df.columns = ["Value"]
            df.index = pd.to_datetime(df.index)
            df.to_parquet(f"{MACRO_DIR}/{ind_id}.parquet")
            return True
    return False


def _run_macro_sync(targets: list[dict]):
    """매크로 지표 일괄 동기화."""
    import time as _time

    total = len(targets)
    progress_bar = st.progress(0)
    status_text = st.empty()

    success, fail = 0, 0
    fail_names = []
    stale_names = []

    for i, item in enumerate(targets):
        ind_id = item["ID"]
        ind_name = item["지표명"]
        source = item["소스"]
        symbol = item["_symbol"]
        status_text.text(f"수집 중: {ind_name} ({source}) — {i+1}/{total}")
        try:
            ok = _collect_single_macro(ind_id, symbol, source)
            if ok:
                success += 1
                # 최신 여부 확인
                path = f"{MACRO_DIR}/{ind_id}.parquet"
                if os.path.exists(path):
                    df_check = pd.read_parquet(path)
                    df_check.index = pd.to_datetime(df_check.index)
                    days_old = (datetime.now() - df_check.index.max()).days
                    if days_old > 7:
                        stale_names.append(f"{ind_name}({days_old}일 전)")
            else:
                fail += 1
                fail_names.append(f"{ind_name}(빈 데이터)")
        except Exception as e:
            fail += 1
            fail_names.append(f"{ind_name}({e})")
        progress_bar.progress(min((i + 1) / total, 1.0))
        _time.sleep(0.3)

    progress_bar.empty()
    status_text.empty()

    msg = f"매크로 동기화 완료 — ✅ 성공: {success}"
    if fail:
        msg += f" | ❌ 실패: {fail}\n\n실패: {', '.join(fail_names)}"
    if stale_names:
        msg += f"\n\n⚠️ 동기화했으나 최신 데이터 없음: {', '.join(stale_names)}"
    level = "success" if fail == 0 and not stale_names else "warning"
    st.session_state["_sync_result_macro"] = {"level": level, "msg": msg}


# ═══════════════════════════════════════════════════════════════════════
#  메인 렌더
# ═══════════════════════════════════════════════════════════════════════

def render_overview_page():
    st.header(":material/analytics: 데이터 현황")

    # ── 1. OHLCV ──────────────────────────────────────────────
    st.subheader(":material/candlestick_chart: OHLCV 데이터")

    ohlcv_stats = _load_ohlcv_stats()
    total = len(ohlcv_stats)
    collected = sum(1 for s in ohlcv_stats if not s["_is_missing"])
    fresh = sum(1 for s in ohlcv_stats if s["_days_old"] <= 3)
    need_upd = sum(1 for s in ohlcv_stats if s["_needs_update"] and not s["_is_missing"])
    missing = sum(1 for s in ohlcv_stats if s["_is_missing"])

    m = st.columns(4)
    with m[0]:
        premium_metric("전체 종목", f"{total}개")
    with m[1]:
        premium_metric("수집 완료", f"{collected}개",
                       badge_text=f"{collected}/{total}", badge_color="green")
    with m[2]:
        premium_metric("최신 (3일 이내)", f"{fresh}개",
                       badge_text="양호" if fresh == collected else f"{fresh}개",
                       badge_color="green" if fresh == collected else "gray")
    with m[3]:
        upd_total = need_upd + missing
        premium_metric("업데이트 필요", f"{upd_total}개",
                       badge_text="양호" if upd_total == 0 else None,
                       badge_color="green")

    _render_sync_section(
        section_key="ohlcv",
        stats=ohlcv_stats,
        display_cols=["종목명", "코드", "행 수", "시작일", "종료일", "상태"],
        name_col="종목명",
        code_col="코드",
        run_sync_fn=_run_ohlcv_sync,
        per_item_sec=3.0,
    )

    st.divider()

    # ── 2. 투자자 수급 ────────────────────────────────────────
    st.subheader(":material/groups: 투자자 수급 데이터")

    inv_stats = _load_investor_stats()
    inv_total = len(inv_stats)
    inv_aligned = sum(1 for s in inv_stats if s["정렬 상태"] == "✅ 일치")
    inv_need = sum(1 for s in inv_stats if s["_needs_update"] and not s["_is_missing"])
    inv_missing = sum(1 for s in inv_stats if s["_is_missing"])

    m2 = st.columns(4)
    with m2[0]:
        premium_metric("전체 종목", f"{inv_total}개")
    with m2[1]:
        premium_metric("OHLCV 일치", f"{inv_aligned}개",
                       badge_text=f"{inv_aligned}/{inv_total}", badge_color="green")
    with m2[2]:
        premium_metric("업데이트 필요", f"{inv_need}개",
                       badge_text="양호" if inv_need == 0 else None,
                       badge_color="green")
    with m2[3]:
        premium_metric("미수집", f"{inv_missing}개",
                       badge_text="양호" if inv_missing == 0 else None,
                       badge_color="green")

    _render_sync_section(
        section_key="inv",
        stats=inv_stats,
        display_cols=["종목명", "코드", "OHLCV 기간", "수급 기간", "정렬 상태", "미수집 구간"],
        name_col="종목명",
        code_col="코드",
        run_sync_fn=_run_investor_sync_smart,
        per_item_sec=60.0,
        extra_time_msg="💡 수급 데이터는 KIS API를 통해 수집하며, 기간이 길수록 오래 걸립니다.",
    )

    st.divider()

    # ── 3. 매크로 ─────────────────────────────────────────────
    st.subheader(":material/language: 매크로 데이터")

    macro_stats = _load_macro_stats()
    if macro_stats:
        mac_total = len(macro_stats)
        mac_collected = sum(1 for s in macro_stats if not s["_is_missing"])
        mac_fresh = sum(1 for s in macro_stats if s["_days_old"] <= 7)
        mac_need = sum(1 for s in macro_stats if s["_needs_update"] and not s["_is_missing"])
        mac_missing = sum(1 for s in macro_stats if s["_is_missing"])

        m3 = st.columns(4)
        with m3[0]:
            premium_metric("전체 지표", f"{mac_total}개")
        with m3[1]:
            premium_metric("수집 완료", f"{mac_collected}개",
                           badge_text=f"{mac_collected}/{mac_total}", badge_color="green")
        with m3[2]:
            premium_metric("최신 (7일 이내)", f"{mac_fresh}개",
                           badge_text="양호" if mac_fresh == mac_collected else f"{mac_fresh}개",
                           badge_color="green" if mac_fresh == mac_collected else "gray")
        with m3[3]:
            mac_upd = mac_need + mac_missing
            premium_metric("업데이트 필요", f"{mac_upd}개",
                           badge_text="양호" if mac_upd == 0 else None,
                           badge_color="green")

        _render_sync_section(
            section_key="macro",
            stats=macro_stats,
            display_cols=["지표명", "ID", "소스", "행 수", "시작일", "종료일", "상태"],
            name_col="지표명",
            code_col="ID",
            run_sync_fn=_run_macro_sync,
            per_item_sec=5.0,
        )
    else:
        st.info("macro_settings.json에 설정된 활성 지표가 없습니다.")

    st.divider()

    # ── 4. 데이터 품질 점검 ────────────────────────────────────
    _render_quality_section()


_CHECK_NAMES = {
    "bad_price": "가격 누락·0 이하", "impossible_bar": "고가·저가 오류", "beyond_price_limit": "±30% 초과 변동",
    "halt_rows": "거래정지 행", "missing_days": "누락 거래일", "extra_days": "지수에 없는 날짜",
    "mixed_source": "다른 출처의 행", "intraday_last_row": "장중 저장된 마지막 행", "zero_volume": "거래량 0",
    "change_mismatch": "Change 불일치", "adjustment_rounding": "수정주가 반올림", "duplicate_dates": "중복 날짜",
    "unsorted": "정렬 안 됨", "empty": "데이터 없음",
}
_LEVEL_NAMES = {"error": "오류", "warning": "주의", "info": "참고"}


def _render_quality_section():
    import glob
    from pathlib import Path
    from src.data_pipeline.validate import check_file, summarize
    from src.data_pipeline.loader import load_macro_data, get_macro_col
    from src.shared.constants.paths import OHLCV_DIR

    st.subheader("데이터 품질 점검")
    st.write("저장된 가격 파일을 점검합니다. 오류는 백테스트 결과를 틀리게 만들고, 주의 항목은 확인이 필요합니다. "
             "'다른 출처의 행'과 '장중 저장된 마지막 행'은 위의 OHLCV 업데이트를 실행하면 최근 며칠을 다시 받아 바로잡습니다.")
    if st.button("점검 실행", key="quality_run"):
        kospi = load_macro_data("KOSPI")
        calendar = pd.to_datetime(kospi.index) if kospi is not None and get_macro_col(kospi) else None
        paths = sorted(glob.glob(f"{OHLCV_DIR}/*.parquet"))
        with st.spinner(f"{len(paths)}개 파일 점검 중"):
            report = summarize({Path(p).stem: check_file(p, calendar) for p in paths})
        st.session_state["quality_report"] = (report, len(paths))

    if "quality_report" not in st.session_state:
        return
    report, n_files = st.session_state["quality_report"]
    if report.empty:
        st.write(f"{n_files}개 파일에서 문제가 발견되지 않았습니다.")
        return
    order = {"error": 0, "warning": 1, "info": 2}
    summary = (report.groupby(["level", "check"])
               .agg(파일수=("symbol", "nunique"), 건수=("count", "sum")).reset_index())
    summary["_o"] = summary["level"].map(order)
    summary = summary.sort_values(["_o", "파일수"], ascending=[True, False])
    summary = pd.DataFrame({"수준": summary["level"].map(_LEVEL_NAMES), "항목": summary["check"].map(_CHECK_NAMES),
                            "파일 수": summary["파일수"], "건수": summary["건수"]})
    st.write(f"{n_files}개 파일 점검 결과")
    st.dataframe(summary, hide_index=True, use_container_width=True)

    detail = report[report["level"] != "info"].copy()
    if not detail.empty:
        detail["_o"] = detail["level"].map(order)
        detail = detail.sort_values(["_o", "symbol"])
        st.markdown("**오류·주의 상세**")
        st.dataframe(pd.DataFrame({"종목코드": detail["symbol"], "수준": detail["level"].map(_LEVEL_NAMES),
                                   "항목": detail["check"].map(_CHECK_NAMES), "건수": detail["count"],
                                   "날짜(최대 10개)": detail["dates"], "설명": detail["message"]}),
                     hide_index=True, use_container_width=True)
