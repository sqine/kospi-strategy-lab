"""Tests for natural-language strategy tools (src/agents/tools/strategy_tools.py) and ToolAgent."""
import glob
import json

import pytest

from src.agents.tool_agent import ToolAgent
from src.agents.tools.strategy_tools import (
    STRATEGY_READ_ONLY_TOOLS, apply_strategy, build_strategy_tool_declarations, column_catalog, create_strategy_tool_executor,
    describe_strategy_action, make_strategy_validator, validate_strategy,
)

COLS = ["Close", "ma5", "ma20", "ma60", "ma120", "rsi14", "bollinger20_lower", "bollinger20_mid",
        "bollinger20_upper", "bollinger20_pctb", "Close_q3", "rsi14_mean", "inv_qty_외인"]

GOLDEN = {
    "name": "골든크로스", "buy_mode": "signal", "signal_buy_qty": 20,
    "buy_signal": {"logic": "AND", "conditions": [{"type": "price_cross_above", "col_a": "ma5", "col_b": "ma20"}]},
    "sell_signal": {"logic": "OR", "conditions": [
        {"type": "price_cross_below", "col_a": "ma5", "col_b": "ma20"},
        {"type": "holding_days", "threshold_days": 30}]},
    "sell_mode": "pct", "sell_pct": 1.0,
}


def test_valid_strategy_passes_and_is_normalised():
    spec, errors, _ = validate_strategy(json.dumps(GOLDEN), COLS)
    assert errors == []
    assert spec["signal_buy_qty"] == 20 and spec["sell_mode"] == "pct"
    assert spec["sell_signal"]["conditions"][1] == {"type": "holding_days", "threshold_days": 30, "min_consec": 1}


def test_constant_compare_inferred_without_use_constant_flag():
    s = {"buy_signal": {"conditions": [{"type": "compare", "col_a": "rsi14", "op": "<=", "constant_value": 30}]}}
    spec, errors, _ = validate_strategy(s, COLS)
    assert errors == []
    c = spec["buy_signal"]["conditions"][0]
    assert c["use_constant"] is True and c["constant_value"] == 30.0


def test_unknown_column_is_rejected_with_suggestion():
    s = {"buy_signal": {"conditions": [{"type": "compare", "col_a": "RSI_14", "op": "<", "constant_value": 30}]}}
    _, errors, _ = validate_strategy(s, COLS)
    assert any("RSI_14" in e for e in errors)


def test_bad_values_are_reported():
    s = {**GOLDEN, "sell_pct": 1.5, "buy_mode": "yolo",
         "buy_signal": {"conditions": [{"type": "holding_days", "threshold_days": 5}]}}
    _, errors, _ = validate_strategy(s, COLS)
    joined = " ".join(errors)
    assert "sell_pct" in joined and "buy_mode" in joined and "매도 조건에서만" in joined


def test_signal_mode_needs_buy_conditions_but_dca_does_not():
    assert validate_strategy({"buy_mode": "signal"}, COLS)[1]
    spec, errors, _ = validate_strategy({"buy_mode": "dca", "dca_freq": "monthly", "dca_amount": 300000}, COLS)
    assert errors == [] and spec["dca_use_amount"] is True and spec["dca_amount"] == 300000


def test_invalid_json_string():
    assert "JSON" in validate_strategy("{not json", COLS)[1][0]


def test_bundled_example_strategies_validate():
    # all example files must be expressible by the agent's schema
    cols = COLS + ["avg_cost_basis", "days_held"]
    for path in glob.glob("data/config/strategies/ex*.json"):
        s = json.load(open(path, encoding="utf-8"))
        assert validate_strategy(s, cols)[1] == [], path


def test_apply_keeps_test_settings_and_resets_widgets():
    state = {"current_strat": {"initial_cash": 5_000_000, "execution": "close", "name": "old"},
             "sb_buy_mode": "dca", "current_buy_group": {"x": 1}, "st_result": object()}
    spec, _, _ = validate_strategy(GOLDEN, COLS)
    apply_strategy(state, spec, run_backtest=True, sidebar_keys=("sb_buy_mode",))
    assert state["current_strat"]["name"] == "골든크로스"
    assert state["current_strat"]["initial_cash"] == 5_000_000 and state["current_strat"]["execution"] == "close"
    assert state["strategy_sidebar_sync"] is True
    assert "current_buy_group" not in state and "st_result" not in state
    assert state["strategy_run_backtest"] is True


def test_executor_tools():
    state = {"current_strat": dict(GOLDEN)}
    ex = create_strategy_tool_executor(COLS, state)
    assert "rsi14" in ex("get_strategy_columns", {"keyword": "rsi"})["columns"]
    assert "Close_q3" not in column_catalog(COLS)["columns"]          # derived columns only on request
    assert ex("get_current_strategy", {})["strategy"]["name"] == "골든크로스"
    bad = ex("propose_strategy", {"strategy_json": json.dumps({"buy_signal": {"conditions": [
        {"type": "compare", "col_a": "nope", "op": ">", "col_b": "ma20"}]}})})
    assert bad["success"] is False and state["current_strat"]["name"] == "골든크로스"
    ok = ex("propose_strategy", {"strategy_json": json.dumps({**GOLDEN, "name": "새 전략"}), "run_backtest": False})
    assert ok["success"] and state["current_strat"]["name"] == "새 전략" and "strategy_run_backtest" not in state


def test_pending_description_is_readable():
    text = describe_strategy_action("propose_strategy", {"strategy_json": json.dumps(GOLDEN), "run_backtest": True}, COLS)
    assert "ma5이(가) ma20 상향 돌파" in text and "보유 30일 이상" in text and "백테스트" in text


# ── ToolAgent loop with a scripted provider (works the same for every LLM) ───

from src.agents.llm import Reply, ToolCall


class ScriptedProvider:
    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def complete(self, system, messages, tools=None):
        self.seen.append([dict(m) for m in messages])
        return self.replies.pop(0)


def _agent(state, replies):
    agent = ToolAgent("StrategyAnalyst", "test", tools=build_strategy_tool_declarations(),
                      tool_executor=create_strategy_tool_executor(COLS, state),
                      read_only_tools=STRATEGY_READ_ONLY_TOOLS,
                      describe_fn=lambda n, a: describe_strategy_action(n, a, COLS),
                      validator=make_strategy_validator(COLS), provider=ScriptedProvider(replies))
    return agent


def test_agent_fixes_invalid_proposal_before_asking_user():
    bad = json.dumps({"buy_signal": {"conditions": [{"type": "compare", "col_a": "RSI", "op": "<", "constant_value": 30}]}})
    good = json.dumps({"name": "RSI 과매도", "buy_signal": {"conditions": [
        {"type": "compare", "col_a": "rsi14", "op": "<", "constant_value": 30}]}})
    state = {"current_strat": {}}
    agent = _agent(state, [
        Reply("", [ToolCall("get_strategy_columns", {"keyword": "rsi"})]),
        Reply("RSI 전략을 제안합니다.", [ToolCall("propose_strategy", {"strategy_json": bad, "summary": "s"})]),
        Reply("", [ToolCall("propose_strategy", {"strategy_json": good, "summary": "s", "run_backtest": True})]),
    ])
    out = agent.propose_actions("ctx", "RSI 30 아래에서 사줘")
    assert len(out["pending_actions"]) == 1
    assert "rsi14" in out["pending_actions"][0]["args"]["strategy_json"]
    assert state["current_strat"] == {}                 # nothing applied before approval
    # the column lookup result and the validation error were sent back to the model
    third_call = agent.provider.seen[2]
    assert third_call[2]["role"] == "tool" and "rsi14" in str(third_call[2]["content"])
    assert third_call[-1]["role"] == "tool" and "RSI" in str(third_call[-1]["content"]["errors"])
    # approval executes it; the tool result answers the pending call id
    agent.provider.replies.append(Reply("적용했습니다.", []))
    final, executed = agent.execute_pending(out["pending_actions"], out["contents"])
    assert executed[0]["result"]["success"] and state["current_strat"]["name"] == "RSI 과매도"
    assert state["strategy_run_backtest"] is True and final == "적용했습니다."
    last = agent.provider.seen[-1][-1]
    assert last["role"] == "tool" and last["tool_call_id"] == out["pending_actions"][0]["call_id"]


def test_agent_gives_up_cleanly_after_repeated_invalid_proposals():
    bad = json.dumps({"buy_signal": {"conditions": [{"type": "compare", "col_a": "zzz", "op": "<", "constant_value": 1}]}})
    agent = _agent({"current_strat": {}}, [Reply("", [ToolCall("propose_strategy", {"strategy_json": bad, "summary": "s"})])
                                           for _ in range(ToolAgent.MAX_TOOL_ROUNDS)])
    out = agent.propose_actions("ctx", "q")
    assert out["pending_actions"] == [] and "검증" in out["response"]


def test_plain_text_answer_has_no_actions():
    agent = _agent({"current_strat": {}}, [Reply("샤프 비율은 ...", [])])
    out = agent.propose_actions("ctx", "샤프가 뭐야?")
    assert out["pending_actions"] == [] and out["response"].startswith("샤프")


def test_no_provider_means_ai_off():
    agent = ToolAgent("A", "r", tools=[], provider=None, config={"provider": "openai"})
    if agent.provider is None:          # no OPENAI_API_KEY in the test environment
        assert "꺼져" in agent.propose_actions("c", "q")["response"]


def test_col_b_mult_validated_and_described():
    from src.entities.strategy.describe import describe_condition
    spec = {"buy_signal": {"conditions": [{"type": "always"}]},
            "sell_signal": {"conditions": [{"type": "compare", "col_a": "Close", "op": ">=",
                                            "col_b": "avg_cost_basis", "col_b_mult": 1.1}]}}
    strat, errors, _ = validate_strategy(spec, COLS + ["avg_cost_basis"])
    cond = strat["sell_signal"]["conditions"][0]
    assert not errors and cond["col_b_mult"] == 1.1
    assert "avg_cost_basis × 1.1" in describe_condition(cond)
    spec["sell_signal"]["conditions"][0]["col_b_mult"] = -2
    assert validate_strategy(spec, COLS + ["avg_cost_basis"])[1]
