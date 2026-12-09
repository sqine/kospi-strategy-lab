"""
스크리너 페이지용 AI Tool 정의.

Gemini Function Calling에 사용할 tool declarations와
실제 tool 실행 로직(executor)을 제공한다.
"""

import json
import os
import pandas as pd
import streamlit as st
import google.generativeai as genai

# ─── 지표 ID 매핑 (자연어 → 컬럼명) ──────────────────────────────────────────

INDICATOR_MAP = {
    "RSI": "RSI_14",
    "RSI_14": "RSI_14",
    "rsi": "RSI_14",
    "이동평균20": "MA_20",
    "MA_20": "MA_20",
    "MA20": "MA_20",
    "이동평균60": "MA_60",
    "MA_60": "MA_60",
    "MA60": "MA_60",
    "MACD": "MACD_macd",
    "MACD_macd": "MACD_macd",
    "MACD_signal": "MACD_signal",
    "MACD_hist": "MACD_hist",
    "볼린저": "BB_pctb",
    "BB_pctb": "BB_pctb",
    "BB_upper": "BB_upper",
    "BB_lower": "BB_lower",
    "BB_mid": "BB_mid",
    "1일등락률": "Pct_Change_1D",
    "Pct_Change_1D": "Pct_Change_1D",
    "5일등락률": "Pct_Change_5D",
    "Pct_Change_5D": "Pct_Change_5D",
    "종가": "Close",
    "Close": "Close",
    "거래량": "Volume",
    "Volume": "Volume",
}

# 자연어 라벨
INDICATOR_LABELS = {
    "RSI_14": "RSI (14)",
    "MA_20": "이동평균 (20일)",
    "MA_60": "이동평균 (60일)",
    "MACD_macd": "MACD",
    "MACD_signal": "MACD Signal",
    "MACD_hist": "MACD Histogram",
    "BB_pctb": "볼린저 밴드 %B",
    "BB_upper": "볼린저 상단",
    "BB_lower": "볼린저 하단",
    "BB_mid": "볼린저 중심",
    "Pct_Change_1D": "1일 등락률",
    "Pct_Change_5D": "5일 등락률",
    "Close": "종가",
    "Volume": "거래량",
}


def _resolve_indicator(raw: str) -> str | None:
    """사용자/AI가 입력한 지표명을 실제 컬럼 ID로 변환."""
    # 직접 매핑
    if raw in INDICATOR_MAP:
        return INDICATOR_MAP[raw]
    # 대소문자 무시
    for key, val in INDICATOR_MAP.items():
        if key.lower() == raw.lower():
            return val
    return raw  # 없으면 원본 반환 (df에 있을 수도 있음)


# ─── Gemini Function Declarations ────────────────────────────────────────────

def build_screener_tool_declarations():
    """Gemini API에 전달할 Tool 선언 리스트를 생성."""
    return [
        genai.protos.Tool(
            function_declarations=[
                genai.protos.FunctionDeclaration(
                    name="set_filter",
                    description=(
                        "스크리너 필터의 min/max 값을 설정합니다. "
                        "이미 존재하는 필터의 범위를 변경할 때 사용합니다."
                    ),
                    parameters=genai.protos.Schema(
                        type=genai.protos.Type.OBJECT,
                        properties={
                            "indicator": genai.protos.Schema(
                                type=genai.protos.Type.STRING,
                                description="지표 ID (예: RSI_14, Pct_Change_1D, MA_20, Close, Volume)",
                            ),
                            "min_value": genai.protos.Schema(
                                type=genai.protos.Type.NUMBER,
                                description="필터 최소값. 생략 시 기존값 유지.",
                            ),
                            "max_value": genai.protos.Schema(
                                type=genai.protos.Type.NUMBER,
                                description="필터 최대값. 생략 시 기존값 유지.",
                            ),
                        },
                        required=["indicator"],
                    ),
                ),
                genai.protos.FunctionDeclaration(
                    name="add_filter",
                    description=(
                        "새로운 스크리너 필터를 추가합니다. "
                        "아직 필터 목록에 없는 지표에 조건을 추가할 때 사용합니다."
                    ),
                    parameters=genai.protos.Schema(
                        type=genai.protos.Type.OBJECT,
                        properties={
                            "indicator": genai.protos.Schema(
                                type=genai.protos.Type.STRING,
                                description="지표 ID (예: RSI_14, Pct_Change_5D, BB_pctb)",
                            ),
                            "min_value": genai.protos.Schema(
                                type=genai.protos.Type.NUMBER,
                                description="필터 최소값",
                            ),
                            "max_value": genai.protos.Schema(
                                type=genai.protos.Type.NUMBER,
                                description="필터 최대값",
                            ),
                        },
                        required=["indicator", "min_value", "max_value"],
                    ),
                ),
                genai.protos.FunctionDeclaration(
                    name="remove_filter",
                    description="스크리너에서 특정 필터를 제거합니다.",
                    parameters=genai.protos.Schema(
                        type=genai.protos.Type.OBJECT,
                        properties={
                            "indicator": genai.protos.Schema(
                                type=genai.protos.Type.STRING,
                                description="제거할 지표 ID",
                            ),
                        },
                        required=["indicator"],
                    ),
                ),
                genai.protos.FunctionDeclaration(
                    name="toggle_filter",
                    description="필터를 활성화하거나 비활성화합니다.",
                    parameters=genai.protos.Schema(
                        type=genai.protos.Type.OBJECT,
                        properties={
                            "indicator": genai.protos.Schema(
                                type=genai.protos.Type.STRING,
                                description="지표 ID",
                            ),
                            "active": genai.protos.Schema(
                                type=genai.protos.Type.BOOLEAN,
                                description="True면 활성화, False면 비활성화",
                            ),
                        },
                        required=["indicator", "active"],
                    ),
                ),
                genai.protos.FunctionDeclaration(
                    name="get_current_filters",
                    description="현재 설정된 모든 필터와 그 상태(활성/비활성, min/max)를 조회합니다.",
                    parameters=genai.protos.Schema(
                        type=genai.protos.Type.OBJECT,
                        properties={},
                    ),
                ),
                genai.protos.FunctionDeclaration(
                    name="get_available_indicators",
                    description="필터로 사용할 수 있는 지표 목록을 조회합니다.",
                    parameters=genai.protos.Schema(
                        type=genai.protos.Type.OBJECT,
                        properties={},
                    ),
                ),
                genai.protos.FunctionDeclaration(
                    name="get_screener_results",
                    description="현재 필터 설정으로 스크리닝된 결과를 조회합니다.",
                    parameters=genai.protos.Schema(
                        type=genai.protos.Type.OBJECT,
                        properties={
                            "top_n": genai.protos.Schema(
                                type=genai.protos.Type.INTEGER,
                                description="상위 N개 종목만 반환 (기본값: 10)",
                            ),
                        },
                    ),
                ),
                genai.protos.FunctionDeclaration(
                    name="add_to_watchlist",
                    description=(
                        "종목을 관심 목록에 추가합니다. "
                        "종목 코드 리스트와 목록 이름을 받습니다. "
                        "목록이 없으면 자동 생성됩니다."
                    ),
                    parameters=genai.protos.Schema(
                        type=genai.protos.Type.OBJECT,
                        properties={
                            "watchlist_name": genai.protos.Schema(
                                type=genai.protos.Type.STRING,
                                description="관심 목록 이름 (예: '방산주', '에너지', '내 관심종목')",
                            ),
                            "stock_codes": genai.protos.Schema(
                                type=genai.protos.Type.STRING,
                                description="추가할 종목 코드들 (쉼표 구분, 예: '005930,000660,035420')",
                            ),
                        },
                        required=["watchlist_name", "stock_codes"],
                    ),
                ),
                genai.protos.FunctionDeclaration(
                    name="list_watchlists",
                    description="저장된 모든 관심 목록과 포함 종목을 조회합니다.",
                    parameters=genai.protos.Schema(
                        type=genai.protos.Type.OBJECT,
                        properties={},
                    ),
                ),
                genai.protos.FunctionDeclaration(
                    name="remove_from_watchlist",
                    description="관심 목록에서 특정 종목을 제거하거나, 관심 목록 자체를 삭제합니다.",
                    parameters=genai.protos.Schema(
                        type=genai.protos.Type.OBJECT,
                        properties={
                            "watchlist_name": genai.protos.Schema(
                                type=genai.protos.Type.STRING,
                                description="관심 목록 이름",
                            ),
                            "stock_codes": genai.protos.Schema(
                                type=genai.protos.Type.STRING,
                                description="제거할 종목 코드 (쉼표 구분). 비우면 목록 자체를 삭제합니다.",
                            ),
                        },
                        required=["watchlist_name"],
                    ),
                ),
                genai.protos.FunctionDeclaration(
                    name="classify_by_sector",
                    description=(
                        "스냅샷의 모든 종목을 섹터(업종)별로 분류하여 관심 목록을 자동 생성합니다. "
                        "기존 관심 목록을 모두 삭제하고 섹터별로 새 관심 목록을 만듭니다."
                    ),
                    parameters=genai.protos.Schema(
                        type=genai.protos.Type.OBJECT,
                        properties={
                            "clear_existing": genai.protos.Schema(
                                type=genai.protos.Type.BOOLEAN,
                                description="True이면 기존 관심 목록을 모두 삭제 후 생성 (기본값: True)",
                            ),
                        },
                    ),
                ),
            ]
        )
    ]


# ─── 필터 저장 헬퍼 ───────────────────────────────────────────────────────────

SCREENER_FILTERS_PATH = os.path.join("data", "config", "screener_filters.json")


def _save_filters():
    """session_state의 필터를 JSON 파일에 저장."""
    try:
        os.makedirs(os.path.dirname(SCREENER_FILTERS_PATH), exist_ok=True)
        with open(SCREENER_FILTERS_PATH, "w") as fp:
            json.dump(st.session_state.screener_filters, fp, indent=4)
    except Exception:
        pass


def _sync_filter_session_keys():
    """
    screener_filters 리스트와 사이드바 슬라이더 세션 키를 동기화.
    filter_{i}_min / filter_{i}_max 키를 최신 필터 값으로 갱신한다.

    주의: 위젯이 참조하는 키 (_slider_sb, _act_sb 등)는 절대 삭제하지 않는다.
    Streamlit 위젯 키를 삭제하면 KeyError가 발생한다.
    """
    filters = st.session_state.get("screener_filters", [])

    for i, f in enumerate(filters):
        st.session_state[f"filter_{i}_min"] = float(f["min"])
        st.session_state[f"filter_{i}_max"] = float(f["max"])


# ─── Tool Executor ────────────────────────────────────────────────────────────

def _execute_screener_tool(tool_name: str, args: dict, snapshot_df: pd.DataFrame) -> dict:
    """
    스크리너 tool을 실행하고 결과를 반환.

    Returns
    -------
    dict
        {"success": bool, "message": str, "state_changed": bool, ...}
    """
    filters = st.session_state.get("screener_filters", [])

    if tool_name == "set_filter":
        indicator = _resolve_indicator(args.get("indicator", ""))
        found = False
        for f in filters:
            if f["id"] == indicator:
                if "min_value" in args and args["min_value"] is not None:
                    f["min"] = float(args["min_value"])
                if "max_value" in args and args["max_value"] is not None:
                    f["max"] = float(args["max_value"])
                f["active"] = True
                found = True
                break

        if not found:
            return {
                "success": False,
                "message": f"'{indicator}' 필터가 존재하지 않습니다. add_filter를 사용하세요.",
                "state_changed": False,
            }

        _sync_filter_session_keys()
        _save_filters()
        label = INDICATOR_LABELS.get(indicator, indicator)
        return {
            "success": True,
            "message": f"✅ {label} 필터를 {f['min']:.2f} ~ {f['max']:.2f} 로 설정했습니다.",
            "state_changed": True,
        }

    elif tool_name == "add_filter":
        indicator = _resolve_indicator(args.get("indicator", ""))
        min_val = float(args.get("min_value", 0))
        max_val = float(args.get("max_value", 100))

        # 이미 있는지 확인
        for f in filters:
            if f["id"] == indicator:
                f["min"] = min_val
                f["max"] = max_val
                f["active"] = True
                _sync_filter_session_keys()
                _save_filters()
                label = INDICATOR_LABELS.get(indicator, indicator)
                return {
                    "success": True,
                    "message": f"✅ 기존 {label} 필터를 {min_val:.2f} ~ {max_val:.2f} 로 업데이트했습니다.",
                    "state_changed": True,
                }

        # 컬럼 존재 확인
        if snapshot_df is not None and indicator not in snapshot_df.columns:
            available = [c for c in snapshot_df.columns
                         if c not in ("Name", "Code", "Snapshot_Date", "Date", "Change")]
            return {
                "success": False,
                "message": f"'{indicator}' 지표가 데이터에 없습니다. 사용 가능: {', '.join(available[:10])}",
                "state_changed": False,
            }

        label = INDICATOR_LABELS.get(indicator, indicator)
        new_filter = {
            "id": indicator,
            "label": label,
            "min": min_val,
            "max": max_val,
            "active": True,
        }
        filters.append(new_filter)
        st.session_state.screener_filters = filters

        _sync_filter_session_keys()
        _save_filters()
        return {
            "success": True,
            "message": f"✅ {label} 필터를 추가했습니다. ({min_val:.2f} ~ {max_val:.2f})",
            "state_changed": True,
        }

    elif tool_name == "remove_filter":
        indicator = _resolve_indicator(args.get("indicator", ""))
        original_len = len(filters)
        st.session_state.screener_filters = [f for f in filters if f["id"] != indicator]

        if len(st.session_state.screener_filters) == original_len:
            return {
                "success": False,
                "message": f"'{indicator}' 필터를 찾을 수 없습니다.",
                "state_changed": False,
            }

        _sync_filter_session_keys()
        _save_filters()
        label = INDICATOR_LABELS.get(indicator, indicator)
        return {
            "success": True,
            "message": f"✅ {label} 필터를 제거했습니다.",
            "state_changed": True,
        }

    elif tool_name == "toggle_filter":
        indicator = _resolve_indicator(args.get("indicator", ""))
        active = args.get("active", True)
        for f in filters:
            if f["id"] == indicator:
                f["active"] = bool(active)
                _sync_filter_session_keys()
                _save_filters()
                label = INDICATOR_LABELS.get(indicator, indicator)
                status = "활성화" if active else "비활성화"
                return {
                    "success": True,
                    "message": f"✅ {label} 필터를 {status}했습니다.",
                    "state_changed": True,
                }
        return {
            "success": False,
            "message": f"'{indicator}' 필터를 찾을 수 없습니다.",
            "state_changed": False,
        }

    elif tool_name == "get_current_filters":
        if not filters:
            return {
                "success": True,
                "message": "설정된 필터가 없습니다.",
                "filters": [],
                "state_changed": False,
            }
        filter_info = []
        for f in filters:
            label = INDICATOR_LABELS.get(f["id"], f["id"])
            status = "✅ 활성" if f.get("active") else "⬜ 비활성"
            filter_info.append(f"{label} ({f['id']}): {f['min']:.2f} ~ {f['max']:.2f} [{status}]")
        return {
            "success": True,
            "message": "현재 필터 목록:\n" + "\n".join(filter_info),
            "filters": filters,
            "state_changed": False,
        }

    elif tool_name == "get_available_indicators":
        if snapshot_df is None:
            return {
                "success": False,
                "message": "스냅샷 데이터가 로드되지 않았습니다.",
                "state_changed": False,
            }
        available = [
            c for c in snapshot_df.columns
            if c not in ("Name", "Code", "Sector", "Snapshot_Date", "Date", "Change")
        ]
        indicator_info = []
        for col in available:
            label = INDICATOR_LABELS.get(col, col)
            col_min = float(snapshot_df[col].min()) if not snapshot_df[col].isna().all() else 0
            col_max = float(snapshot_df[col].max()) if not snapshot_df[col].isna().all() else 0
            indicator_info.append(f"{label} ({col}): 범위 {col_min:.2f} ~ {col_max:.2f}")
        return {
            "success": True,
            "message": "사용 가능한 지표:\n" + "\n".join(indicator_info),
            "state_changed": False,
        }

    elif tool_name == "get_screener_results":
        if snapshot_df is None or snapshot_df.empty:
            return {
                "success": False,
                "message": "스냅샷 데이터가 없습니다.",
                "state_changed": False,
            }

        top_n = int(args.get("top_n", 10))

        # 현재 필터 적용
        mask = pd.Series(True, index=snapshot_df.index)
        active_filters = [f for f in filters if f.get("active") and f["id"] in snapshot_df.columns]
        for f in active_filters:
            mask &= (snapshot_df[f["id"]] >= f["min"]) & (snapshot_df[f["id"]] <= f["max"])

        result_df = snapshot_df[mask]
        total = len(snapshot_df)
        matched = len(result_df)

        if result_df.empty:
            return {
                "success": True,
                "message": f"조건을 만족하는 종목이 없습니다. (전체 {total}개 중 0개 통과)",
                "stocks": [],
                "state_changed": False,
            }

        # 상위 N개 정보
        top_df = result_df.head(top_n)
        show_cols = ["Name", "Code", "Sector", "Close", "Pct_Change_1D", "Pct_Change_5D"]
        # 활성 필터의 지표 컬럼도 포함
        for f in active_filters:
            if f["id"] not in show_cols and f["id"] in top_df.columns:
                show_cols.append(f["id"])

        actual_cols = [c for c in show_cols if c in top_df.columns]
        stock_summary = top_df[actual_cols].to_string(index=False)

        return {
            "success": True,
            "message": (
                f"조건 만족: {matched}개 / 전체 {total}개\n"
                f"상위 {min(top_n, matched)}개 종목:\n{stock_summary}"
            ),
            "matched_count": matched,
            "total_count": total,
            "state_changed": False,
        }

    elif tool_name == "add_to_watchlist":
        return _tool_add_to_watchlist(args, snapshot_df)

    elif tool_name == "list_watchlists":
        return _tool_list_watchlists()

    elif tool_name == "remove_from_watchlist":
        return _tool_remove_from_watchlist(args)

    elif tool_name == "classify_by_sector":
        return _tool_classify_by_sector(args, snapshot_df)

    return {
        "success": False,
        "message": f"알 수 없는 도구: {tool_name}",
        "state_changed": False,
    }


def create_screener_tool_executor(snapshot_df: pd.DataFrame):
    """
    스크리너 전용 tool executor를 생성한다.
    snapshot_df를 클로저로 캡처하여 tool 실행 시 사용.
    """
    def executor(tool_name: str, args: dict) -> dict:
        return _execute_screener_tool(tool_name, args, snapshot_df)
    return executor


# ─── 관심 목록 Tool 구현 ──────────────────────────────────────────────────────

def _load_watchlists() -> dict:
    from src.shared.constants.paths import WATCHLISTS_PATH
    if os.path.exists(WATCHLISTS_PATH):
        try:
            with open(WATCHLISTS_PATH, "r") as fp:
                return json.load(fp)
        except Exception:
            pass
    return {}


def _save_watchlists(watchlists: dict):
    from src.shared.constants.paths import WATCHLISTS_PATH
    os.makedirs(os.path.dirname(WATCHLISTS_PATH), exist_ok=True)
    with open(WATCHLISTS_PATH, "w") as fp:
        json.dump(watchlists, fp, indent=2, ensure_ascii=False)


def _tool_add_to_watchlist(args: dict, snapshot_df: pd.DataFrame) -> dict:
    """종목을 관심 목록에 추가."""
    wl_name = args.get("watchlist_name", "").strip()
    codes_raw = args.get("stock_codes", "")

    if not wl_name:
        return {"success": False, "message": "관심 목록 이름이 필요합니다.", "state_changed": False}

    codes = [c.strip() for c in codes_raw.split(",") if c.strip()]
    if not codes:
        return {"success": False, "message": "추가할 종목 코드가 필요합니다.", "state_changed": False}

    watchlists = _load_watchlists()
    existing = watchlists.get(wl_name, [])
    existing_codes = {s["Code"] for s in existing}

    added = []
    for code in codes:
        if code in existing_codes:
            continue
        # 스냅샷에서 이름/섹터 조회
        name = code
        sector = ""
        if snapshot_df is not None and not snapshot_df.empty:
            match = snapshot_df[snapshot_df["Code"].astype(str) == code]
            if not match.empty:
                if "Name" in match.columns:
                    name = str(match["Name"].iloc[0])
                if "Sector" in match.columns:
                    sector = str(match["Sector"].iloc[0])
        entry = {"Code": code, "Name": name}
        if sector:
            entry["Sector"] = sector
        existing.append(entry)
        existing_codes.add(code)
        added.append(f"{name}({code})")

    watchlists[wl_name] = existing
    _save_watchlists(watchlists)

    is_new = wl_name not in _load_watchlists() or len(existing) == len(added)
    if added:
        return {
            "success": True,
            "message": f"✅ '{wl_name}' 관심 목록에 {len(added)}개 종목 추가: {', '.join(added)} (총 {len(existing)}개)",
            "state_changed": True,
        }
    return {
        "success": True,
        "message": f"'{wl_name}' 목록에 이미 모든 종목이 포함되어 있습니다.",
        "state_changed": False,
    }


def _tool_list_watchlists() -> dict:
    """저장된 관심 목록 조회."""
    watchlists = _load_watchlists()
    if not watchlists:
        return {"success": True, "message": "저장된 관심 목록이 없습니다.", "state_changed": False}

    lines = []
    for name, stocks in watchlists.items():
        stock_names = [f"{s['Name']}({s['Code']})" for s in stocks[:10]]
        suffix = f" 외 {len(stocks)-10}개" if len(stocks) > 10 else ""
        lines.append(f"**{name}** ({len(stocks)}종목): {', '.join(stock_names)}{suffix}")

    return {
        "success": True,
        "message": "관심 목록:\n" + "\n".join(lines),
        "state_changed": False,
    }


def _tool_remove_from_watchlist(args: dict) -> dict:
    """관심 목록에서 종목 제거 또는 목록 삭제."""
    wl_name = args.get("watchlist_name", "").strip()
    codes_raw = args.get("stock_codes", "")

    if not wl_name:
        return {"success": False, "message": "관심 목록 이름이 필요합니다.", "state_changed": False}

    watchlists = _load_watchlists()
    if wl_name not in watchlists:
        return {"success": False, "message": f"'{wl_name}' 관심 목록을 찾을 수 없습니다.", "state_changed": False}

    if not codes_raw or not codes_raw.strip():
        # 목록 자체 삭제
        del watchlists[wl_name]
        _save_watchlists(watchlists)
        return {
            "success": True,
            "message": f"✅ '{wl_name}' 관심 목록을 삭제했습니다.",
            "state_changed": True,
        }

    # 특정 종목 제거
    codes = {c.strip() for c in codes_raw.split(",") if c.strip()}
    before = len(watchlists[wl_name])
    watchlists[wl_name] = [s for s in watchlists[wl_name] if s["Code"] not in codes]
    removed = before - len(watchlists[wl_name])

    _save_watchlists(watchlists)
    return {
        "success": True,
        "message": f"✅ '{wl_name}'에서 {removed}개 종목 제거 (남은 종목: {len(watchlists[wl_name])}개)",
        "state_changed": True,
    }


def _tool_classify_by_sector(args: dict, snapshot_df: pd.DataFrame) -> dict:
    """스냅샷 종목을 섹터별로 분류하여 관심 목록 일괄 생성."""
    if snapshot_df is None or snapshot_df.empty:
        return {"success": False, "message": "스냅샷 데이터가 없습니다.", "state_changed": False}

    if "Sector" not in snapshot_df.columns or snapshot_df["Sector"].isna().all():
        return {
            "success": False,
            "message": "스냅샷에 섹터(Sector) 데이터가 없습니다. 스냅샷을 갱신해 주세요.",
            "state_changed": False,
        }

    clear_existing = args.get("clear_existing", True)
    watchlists = _load_watchlists()

    if clear_existing:
        watchlists = {}

    # 섹터별 종목 분류
    sector_groups = {}
    for _, row in snapshot_df.iterrows():
        sector = str(row.get("Sector", "")).strip()
        if not sector:
            sector = "기타"
        code = str(row.get("Code", ""))
        name = str(row.get("Name", code))
        if sector not in sector_groups:
            sector_groups[sector] = []
        sector_groups[sector].append({"Code": code, "Name": name, "Sector": sector})

    # 관심 목록에 저장
    created = []
    for sector, stocks in sorted(sector_groups.items()):
        wl_name = f"[섹터] {sector}"
        existing_codes = {s["Code"] for s in watchlists.get(wl_name, [])}
        new_stocks = [s for s in stocks if s["Code"] not in existing_codes]
        watchlists[wl_name] = watchlists.get(wl_name, []) + new_stocks
        created.append(f"**{wl_name}**: {len(watchlists[wl_name])}종목")

    _save_watchlists(watchlists)

    summary = "\n".join(created)
    return {
        "success": True,
        "message": (
            f"✅ {len(sector_groups)}개 섹터로 분류하여 관심 목록을 생성했습니다.\n\n{summary}"
        ),
        "state_changed": True,
    }


# ─── 편의 상수 ────────────────────────────────────────────────────────────────

SCREENER_TOOL_DECLARATIONS = build_screener_tool_declarations()
