"""
Strategy Builder chat tools: let the Gemini agent turn a request written in plain
language ("RSI 30 아래에서 사고 20일선 위로 올라오면 팔아") into a strategy
definition, validate it, and apply it after the user approves.

Tools
  get_strategy_columns  (read-only)  columns a rule can use
  get_current_strategy  (read-only)  the strategy currently in the builder
  propose_strategy      (write)      replace the builder's strategy; needs approval
"""

from __future__ import annotations

import difflib
import json
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.entities.strategy.describe import describe_strategy

# ─── Schema / validation ─────────────────────────────────────────────────────

DYNAMIC_COLS = ("avg_cost_basis", "days_held")
DERIVED_SUFFIXES = ("_pct_chg", "_log_chg", "_max", "_min", "_q1", "_median", "_q3", "_mean")
CONDITION_TYPES = {
    "compare", "price_cross_above", "price_cross_below",
    "bb_touch_lower", "bb_touch_upper", "holding_days", "always",
}
OPS = {">", "<", ">=", "<=", "=="}
TOP_LEVEL_KEYS = {
    "name", "description", "buy_mode", "buy_signal", "sell_signal", "signal_buy_qty",
    "sell_mode", "sell_qty", "sell_pct", "dca_freq", "dca_use_amount", "dca_amount",
    "dca_qty", "allow_short",
}
MAX_CONDITIONS = 8


def _suggest(col: str, cols: List[str]) -> str:
    near = difflib.get_close_matches(col, cols, n=3, cutoff=0.5)
    return f" (비슷한 컬럼: {', '.join(near)})" if near else ""


def _validate_condition(c: Any, cols: List[str], scope: str, path: str, errors: List[str],
                        depth: int = 0) -> Optional[Dict[str, Any]]:
    if not isinstance(c, dict):
        errors.append(f"{path}: 조건은 객체여야 합니다")
        return None
    if "conditions" in c:                                   # nested group used as a gate
        return _validate_group(c, cols, scope, path, errors, depth + 1)

    t = c.get("type")
    if t not in CONDITION_TYPES:
        errors.append(f"{path}: 알 수 없는 type '{t}' (가능: {', '.join(sorted(CONDITION_TYPES))})")
        return None
    out: Dict[str, Any] = {"type": t}

    def col(key):
        v = c.get(key)
        if not isinstance(v, str) or not v:
            errors.append(f"{path}.{key}: 컬럼 이름이 필요합니다")
            return None
        if v not in cols:
            errors.append(f"{path}.{key}: 컬럼 '{v}'이(가) 없습니다{_suggest(v, cols)}")
            return None
        return v

    if t == "compare":
        out["col_a"] = col("col_a")
        op = c.get("op", ">")
        if op not in OPS:
            errors.append(f"{path}.op: '{op}'은(는) 쓸 수 없습니다 (가능: {', '.join(sorted(OPS))})")
        out["op"] = op
        use_const = bool(c.get("use_constant")) or ("constant_value" in c and not c.get("col_b"))
        if use_const:
            try:
                out["use_constant"] = True
                out["constant_value"] = float(c.get("constant_value"))
            except (TypeError, ValueError):
                errors.append(f"{path}.constant_value: 숫자가 필요합니다")
        else:
            out["use_constant"] = False
            out["col_b"] = col("col_b")
            if c.get("col_b_mult") not in (None, 1, 1.0):
                try:
                    m = float(c.get("col_b_mult"))
                    if not 0 < m <= 100:
                        raise ValueError
                    out["col_b_mult"] = m
                except (TypeError, ValueError):
                    errors.append(f"{path}.col_b_mult: 0보다 크고 100 이하인 숫자가 필요합니다")
    elif t in ("price_cross_above", "price_cross_below"):
        out["col_a"] = col("col_a")
        out["col_b"] = col("col_b")
    elif t in ("bb_touch_lower", "bb_touch_upper"):
        bb = c.get("bb_id", "bollinger20")
        if f"{bb}_lower" not in cols:
            bbs = sorted({x[:-len("_lower")] for x in cols if x.endswith("_lower")})
            errors.append(f"{path}.bb_id: 볼린저 지표 '{bb}'이(가) 없습니다 (가능: {', '.join(bbs) or '없음'})")
        out["bb_id"] = bb
    elif t == "holding_days":
        if scope != "sell":
            errors.append(f"{path}: holding_days는 매도 조건에서만 쓸 수 있습니다")
        try:
            out["threshold_days"] = int(c.get("threshold_days"))
            if out["threshold_days"] < 1:
                raise ValueError
        except (TypeError, ValueError):
            errors.append(f"{path}.threshold_days: 1 이상의 정수가 필요합니다")

    try:
        mc = int(c.get("min_consec", 1) or 1)
        if not 1 <= mc <= 60:
            raise ValueError
        out["min_consec"] = mc
    except (TypeError, ValueError):
        errors.append(f"{path}.min_consec: 1~60 사이 정수가 필요합니다")

    gates = c.get("gate_rules") or []
    if gates:
        if not isinstance(gates, list):
            gates = [gates]
        out["gate_rules"] = [g for g in (
            _validate_condition(g, cols, scope, f"{path}.gate_rules[{i}]", errors, depth + 1)
            for i, g in enumerate(gates)) if g]
    return out


def _validate_group(g: Any, cols: List[str], scope: str, path: str, errors: List[str],
                    depth: int = 0) -> Optional[Dict[str, Any]]:
    if g is None:
        return None
    if depth > 2:
        errors.append(f"{path}: 조건 중첩이 너무 깊습니다")
        return None
    if not isinstance(g, dict) or not isinstance(g.get("conditions"), list):
        errors.append(f"{path}: {{\"logic\": ..., \"conditions\": [...]}} 형태여야 합니다")
        return None
    conds = g["conditions"]
    if not conds:
        return None
    if len(conds) > MAX_CONDITIONS:
        errors.append(f"{path}: 조건은 최대 {MAX_CONDITIONS}개까지 가능합니다")
    logic = str(g.get("logic", "AND")).upper()
    if logic not in ("AND", "OR"):
        errors.append(f"{path}.logic: AND 또는 OR만 가능합니다")
    out = {
        "logic": logic,
        "conditions": [x for x in (
            _validate_condition(c, cols, scope, f"{path}.conditions[{i}]", errors, depth)
            for i, c in enumerate(conds)) if x],
    }
    try:
        cons = int(g.get("consecutive", 1) or 1)
        if not 1 <= cons <= 60:
            raise ValueError
        out["consecutive"] = cons
    except (TypeError, ValueError):
        errors.append(f"{path}.consecutive: 1~60 사이 정수가 필요합니다")
    return out


def validate_strategy(spec: Any, available_cols: List[str]) -> Tuple[Dict[str, Any], List[str], List[str]]:
    """
    Check a strategy definition proposed by the agent.
    Returns (normalized_strategy, errors, warnings). Apply only when errors is empty.
    """
    errors: List[str] = []
    warnings: List[str] = []
    if isinstance(spec, str):
        try:
            spec = json.loads(spec)
        except json.JSONDecodeError as e:
            return {}, [f"strategy_json이 올바른 JSON이 아닙니다: {e}"], []
    if not isinstance(spec, dict):
        return {}, ["전략은 JSON 객체여야 합니다"], []

    unknown = set(spec) - TOP_LEVEL_KEYS
    if unknown:
        warnings.append(f"무시한 키: {', '.join(sorted(unknown))}")

    cols = sorted(set(available_cols) | set(DYNAMIC_COLS))
    out: Dict[str, Any] = {"name": str(spec.get("name") or "AI 제안 전략")[:60]}
    if spec.get("description"):
        out["description"] = str(spec["description"])[:300]

    buy_mode = spec.get("buy_mode", "signal")
    if buy_mode not in ("signal", "dca", "signal+dca"):
        errors.append(f"buy_mode: '{buy_mode}'은(는) 쓸 수 없습니다 (signal, dca, signal+dca)")
    out["buy_mode"] = buy_mode

    out["buy_signal"] = _validate_group(spec.get("buy_signal"), cols, "buy", "buy_signal", errors)
    out["sell_signal"] = _validate_group(spec.get("sell_signal"), cols, "sell", "sell_signal", errors)
    if buy_mode in ("signal", "signal+dca") and not (out["buy_signal"] and out["buy_signal"]["conditions"]):
        errors.append("buy_signal: 시그널 매수 모드에는 매수 조건이 하나 이상 필요합니다")
    if any(c.get("col_a") in DYNAMIC_COLS or c.get("col_b") in DYNAMIC_COLS
           for c in (out["buy_signal"] or {}).get("conditions", [])) and buy_mode == "signal":
        warnings.append("avg_cost_basis/days_held는 포지션이 없을 때 0이라 매수 조건에서는 의도와 다를 수 있습니다")

    def num(key, default, cast, lo, hi):
        v = spec.get(key, default)
        try:
            v = cast(v)
            if not lo <= v <= hi:
                raise ValueError
            out[key] = v
        except (TypeError, ValueError):
            errors.append(f"{key}: {lo}~{hi} 범위의 값이 필요합니다 (받은 값: {spec.get(key)!r})")

    num("signal_buy_qty", 1, int, 1, 1_000_000)
    sell_mode = spec.get("sell_mode", "pct" if out["sell_signal"] else "fixed")
    if sell_mode not in ("fixed", "pct"):
        errors.append("sell_mode: fixed 또는 pct만 가능합니다")
    out["sell_mode"] = sell_mode
    num("sell_qty", 1, int, 1, 1_000_000)
    num("sell_pct", 1.0, float, 0.01, 1.0)
    out["allow_short"] = bool(spec.get("allow_short", False))
    if out["allow_short"] and sell_mode == "pct":
        out["sell_mode"] = "fixed"
        warnings.append("공매도 허용 시 pct 매도는 쓸 수 없어 fixed로 바꿨습니다")

    if buy_mode in ("dca", "signal+dca"):
        freq = spec.get("dca_freq", "weekly")
        if freq not in ("weekly", "biweekly", "monthly"):
            errors.append("dca_freq: weekly, biweekly, monthly 중 하나여야 합니다")
        out["dca_freq"] = freq
        out["dca_use_amount"] = bool(spec.get("dca_use_amount", "dca_amount" in spec))
        if out["dca_use_amount"]:
            num("dca_amount", 500_000, float, 10_000, 1_000_000_000)
        else:
            num("dca_qty", 1, int, 1, 1_000_000)
    return out, errors, warnings


# ─── Gemini tool declarations ────────────────────────────────────────────────

STRATEGY_READ_ONLY_TOOLS = {"get_strategy_columns", "get_current_strategy"}

STRATEGY_SYSTEM_RULES = """[전략 생성 규칙]
1. 사용자가 전략을 만들거나 바꿔 달라고 하면 텍스트로 설명만 하지 말고 propose_strategy를 호출하세요.
2. 컬럼 이름이 확실하지 않으면 먼저 get_strategy_columns를 호출하세요. 없는 컬럼을 지어내지 마세요.
3. 기존 전략을 일부만 바꾸라는 요청이면 get_current_strategy로 현재 전략을 읽은 뒤 수정본 전체를 제안하세요.
4. strategy_json 형식:
   {"name": "...", "buy_mode": "signal|dca|signal+dca",
    "buy_signal": {"logic": "AND|OR", "conditions": [조건...]},
    "sell_signal": {"logic": "AND|OR", "conditions": [조건...]} 또는 null,
    "signal_buy_qty": 정수, "sell_mode": "fixed|pct", "sell_qty": 정수, "sell_pct": 0~1,
    "dca_freq": "weekly|biweekly|monthly", "dca_use_amount": true|false, "dca_amount": 원, "dca_qty": 주}
   조건 종류:
   - {"type": "compare", "col_a": "rsi14", "op": "<=", "use_constant": true, "constant_value": 30}
   - {"type": "compare", "col_a": "Close", "op": ">", "col_b": "ma60"}
   - {"type": "compare", "col_a": "Close", "op": ">=", "col_b": "avg_cost_basis", "col_b_mult": 1.10}
     (col_b_mult: B에 곱할 배수. 10% 익절 = avg_cost_basis × 1.10, 5% 손절 = Close <= avg_cost_basis × 0.95,
      볼린저 하단 근처 = Close <= bb_lower × 1.02)
   - {"type": "price_cross_above" | "price_cross_below", "col_a": "ma5", "col_b": "ma20"}
   - {"type": "holding_days", "threshold_days": 30}   (매도 조건 전용, 매수 후 n일 경과)
   - 어느 조건에나 "min_consec": n (n일 연속), "gate_rules": [추가 조건] (AND) 을 붙일 수 있습니다.
   - avg_cost_basis(평균 단가)와 days_held(보유 일수)는 포지션에 따라 바뀌는 컬럼으로, 매도 조건에 씁니다.
   - 'X% 수익 시 매도', 'Y% 손실 시 손절'은 avg_cost_basis와 col_b_mult로 표현하세요.
   - '근처', '부근'처럼 모호한 표현은 적당한 배수(예: 2%)를 고르고 summary에 그 값을 밝히세요.
5. 매매는 신호 다음 날 시가에 체결되고 수수료·매도세가 반영된다는 점을 염두에 두세요.
6. 사용자가 결과를 바로 보고 싶어 하면 run_backtest를 true로 두세요.
7. 백테스트 결과에 대한 질문에는 도구 없이 텍스트로 답하세요. 결과가 좋아 보여도 과최적화와
   투자 비중을 함께 언급하세요. 투자 권유는 하지 마세요.
8. 한국어로 답하세요.
"""


def build_strategy_tool_declarations():
    """Strategy tools as provider-neutral ToolSpecs (JSON Schema parameters)."""
    from src.agents.llm import ToolSpec
    return [
        ToolSpec(
            name="get_strategy_columns",
            description="전략 조건에 쓸 수 있는 컬럼 이름을 조회합니다. keyword를 주면 그 문자열이 들어간 컬럼만 돌려줍니다.",
            parameters={"type": "object", "properties": {
                "keyword": {"type": "string", "description": "예: rsi, ma, bollinger, inv_qty, Close"}}},
        ),
        ToolSpec(
            name="get_current_strategy",
            description="전략 수립 화면에 지금 올라가 있는 전략 정의(JSON)를 조회합니다.",
            parameters={"type": "object", "properties": {}},
        ),
        ToolSpec(
            name="propose_strategy",
            description=("전략 정의를 제안합니다. 사용자가 승인하면 전략 수립 화면의 전략을 이 정의로 바꿉니다. "
                         "strategy_json은 시스템 규칙의 형식을 따르는 JSON 문자열입니다."),
            parameters={"type": "object", "properties": {
                "strategy_json": {"type": "string", "description": "전략 정의 JSON 문자열"},
                "summary": {"type": "string", "description": "이 전략의 의도와 한계를 2~3문장으로"},
                "run_backtest": {"type": "boolean", "description": "적용 후 바로 백테스트를 실행할지"},
            }, "required": ["strategy_json", "summary"]},
        ),
    ]


# ─── Execution ───────────────────────────────────────────────────────────────

def column_catalog(available_cols: List[str], keyword: Optional[str] = None, limit: int = 120) -> Dict[str, Any]:
    cols = sorted(set(available_cols) | set(DYNAMIC_COLS))
    if keyword:
        k = keyword.lower()
        hits = [c for c in cols if k in c.lower()]
        return {"success": True, "columns": hits[:limit], "truncated": len(hits) > limit}
    base = [c for c in cols if not c.endswith(DERIVED_SUFFIXES)]
    return {
        "success": True,
        "columns": base[:limit],
        "note": ("모든 숫자 컬럼에는 파생 컬럼이 있습니다: " + ", ".join(DERIVED_SUFFIXES)
                 + " (예: Close_q3 = 최근 100일 종가의 3사분위, rsi14_mean = 100일 평균). "
                 "avg_cost_basis = 평균 단가, days_held = 보유 일수."),
    }


def describe_strategy_action(tool_name: str, args: Dict[str, Any], available_cols: List[str]) -> str:
    if tool_name != "propose_strategy":
        return tool_name
    spec, errors, warnings = validate_strategy(args.get("strategy_json", ""), available_cols)
    text = "전략 수립 화면의 전략을 아래 내용으로 바꿉니다\n\n" + describe_strategy(spec)
    if args.get("run_backtest"):
        text += "\n\n적용 후 바로 백테스트를 실행합니다."
    if warnings:
        text += "\n\n⚠️ " + " / ".join(warnings)
    return text


def apply_strategy(state: Any, spec: Dict[str, Any], run_backtest: bool,
                   sidebar_keys: Tuple[str, ...] = ()) -> None:
    """Write a validated strategy into the Streamlit session state (or any dict-like)."""
    current = state.get("current_strat") or {}
    keep = {k: current[k] for k in ("initial_cash", "execution", "commission_rate", "sell_tax_rate") if k in current}
    state["current_strat"] = {**spec, **keep}
    # The sidebar widgets are already drawn in this run; the page re-syncs them
    # from current_strat at the start of the next run.
    state["strategy_sidebar_sync"] = True
    for scope in ("buy", "sell"):                       # reset the condition editor
        state.pop(f"current_{scope}_group", None)
    state.pop("st_result", None)
    if run_backtest:
        state["strategy_run_backtest"] = True


def create_strategy_tool_executor(available_cols: List[str], state: Any,
                                  sidebar_keys: Tuple[str, ...] = ()) -> Callable[[str, Dict], Dict]:
    def executor(tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if tool_name == "get_strategy_columns":
            return column_catalog(available_cols, args.get("keyword"))
        if tool_name == "get_current_strategy":
            cur = {k: v for k, v in (state.get("current_strat") or {}).items()
                   if k in TOP_LEVEL_KEYS}
            return {"success": True, "strategy": cur, "summary": describe_strategy(cur)}
        if tool_name == "propose_strategy":
            spec, errors, warnings = validate_strategy(args.get("strategy_json", ""), available_cols)
            if errors:
                return {"success": False, "errors": errors, "message": "전략 검증 실패: " + "; ".join(errors)}
            apply_strategy(state, spec, bool(args.get("run_backtest")), sidebar_keys)
            msg = f"'{spec['name']}' 전략을 적용했습니다"
            if args.get("run_backtest"):
                msg += " (백테스트 실행 중)"
            return {"success": True, "message": msg, "warnings": warnings, "state_changed": True}
        return {"success": False, "message": f"알 수 없는 도구: {tool_name}"}
    return executor


def make_strategy_validator(available_cols: List[str]) -> Callable[[str, Dict], List[str]]:
    """Validator hook for ToolAgent: returns errors for a proposed write action."""
    def validator(tool_name: str, args: Dict[str, Any]) -> List[str]:
        if tool_name != "propose_strategy":
            return []
        return validate_strategy(args.get("strategy_json", ""), available_cols)[1]
    return validator
