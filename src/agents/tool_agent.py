"""
ToolAgent — 도구 호출(function calling)을 지원하는 Agent. Gemini/OpenAI/Claude/Ollama 공통.

2단계 흐름 (모델 종류와 무관):
  1단계: AI가 tool call 제안 → 읽기 전용은 바로 실행, 쓰기는 pending actions로 반환
  2단계: 사용자 승인 후 → tool 실행 → 결과를 모델에 전달 → 최종 응답
"""

from src.agents.agent_manager import Agent
from src.agents.llm import assistant_message, tool_message


# ─── Tool 액션 설명 생성 ──────────────────────────────────────────────────────

ACTION_DESCRIPTIONS = {
    "set_filter": "필터 값 변경",
    "add_filter": "새 필터 추가",
    "remove_filter": "필터 제거",
    "toggle_filter": "필터 활성/비활성 전환",
    "get_current_filters": "현재 필터 조회",
    "get_available_indicators": "사용 가능 지표 조회",
    "get_screener_results": "스크리닝 결과 조회",
}


def describe_action(tool_name: str, args: dict) -> str:
    """pending action을 사람이 읽을 수 있는 설명으로 변환."""
    base = ACTION_DESCRIPTIONS.get(tool_name, tool_name)

    if tool_name == "set_filter":
        ind = args.get("indicator", "?")
        parts = []
        if "min_value" in args:
            parts.append(f"최소={args['min_value']}")
        if "max_value" in args:
            parts.append(f"최대={args['max_value']}")
        return f"**{ind}** 필터 값 변경 → {', '.join(parts)}"

    elif tool_name == "add_filter":
        ind = args.get("indicator", "?")
        mn = args.get("min_value", "?")
        mx = args.get("max_value", "?")
        return f"**{ind}** 필터 추가 (범위: {mn} ~ {mx})"

    elif tool_name == "remove_filter":
        ind = args.get("indicator", "?")
        return f"**{ind}** 필터 제거"

    elif tool_name == "toggle_filter":
        ind = args.get("indicator", "?")
        active = args.get("active", True)
        status = "활성화" if active else "비활성화"
        return f"**{ind}** 필터 {status}"

    elif tool_name == "get_screener_results":
        n = args.get("top_n", 10)
        return f"스크리닝 결과 조회 (상위 {n}개)"

    return base


# ─── 읽기 전용 tool (확인 불필요) ─────────────────────────────────────────────

READ_ONLY_TOOLS = {"get_current_filters", "get_available_indicators", "get_screener_results"}


SCREENER_SYSTEM_RULES = (
    "[중요 규칙]\n"
    "1. 사용자가 필터 설정, 변경, 추가, 삭제, 스크리닝을 요청하면 반드시 tool을 호출한다.\n"
    "2. 텍스트로 '이렇게 하면 된다'라고 설명하지 말고, 직접 tool을 호출한다.\n"
    "3. 필터를 변경한 후에는 get_screener_results를 호출하여 결과를 확인한다.\n"
    "4. 일반 분석 질문에는 텍스트로 답한다.\n"
    "5. 한국어 평어체(-이다, -한다)로 답한다. 존댓말(-습니다, -요)은 쓰지 않는다.\n"
)


class ToolAgent(Agent):
    """Agent that proposes tool calls; state-changing calls wait for the user's approval."""

    MAX_TOOL_ROUNDS = 6

    def __init__(self, name, role, tools=None, tool_executor=None, *,
                 system_rules=None, read_only_tools=None, describe_fn=None, validator=None, **kwargs):
        super().__init__(name, role, **kwargs)
        self.tools = tools or []                       # list[ToolSpec]
        self.tool_executor = tool_executor
        self.system_rules = system_rules or SCREENER_SYSTEM_RULES
        self.read_only_tools = set(read_only_tools) if read_only_tools is not None else READ_ONLY_TOOLS
        self.describe_fn = describe_fn or describe_action
        self.validator = validator   # (tool_name, args) -> list of error strings

    def system_prompt(self) -> str:
        return f"너는 투자 전략 분석가 {self.name}이다. 역할: {self.role}\n\n{self.system_rules}"

    def propose_actions(self, context, query, history=None):
        """
        1단계. Returns {"response", "pending_actions", "auto_results", "contents"}.
        `contents` is opaque conversation state passed back to execute_pending().
        Write calls are validated first; invalid ones go back to the model as errors
        and are never shown to the user.
        """
        if not self.provider:
            return {"response": f"[{self.name}] AI가 꺼져 있다. 설정 페이지에서 모델과 API 키를 확인해야 한다.",
                    "pending_actions": [], "auto_results": [], "contents": None}

        messages = [{"role": "user", "content": self._build_prompt(context, query, history or [])}]
        auto_results = []
        for round_ in range(self.MAX_TOOL_ROUNDS):
            try:
                reply = self.provider.complete(self.system_prompt(), messages, self.tools)
            except Exception as e:
                return {"response": f"AI 응답 생성 중 오류: {e}", "pending_actions": [],
                        "auto_results": auto_results, "contents": None}
            if not reply.tool_calls:
                return {"response": reply.text or "응답을 생성할 수 없다.", "pending_actions": [],
                        "auto_results": auto_results, "contents": None}

            writes = [c for c in reply.tool_calls if c.name not in self.read_only_tools]
            errors = {c.id: (self.validator(c.name, c.args) if self.validator else []) for c in writes}
            last_round = round_ == self.MAX_TOOL_ROUNDS - 1
            messages.append(assistant_message(reply))

            # read-only calls in this turn run now
            reads_done = []
            for c in reply.tool_calls:
                if c.name in self.read_only_tools:
                    r = self._execute_tool(c.name, c.args)
                    auto_results.append(r)
                    reads_done.append(tool_message(c, r["result"]))

            if writes and (not any(errors.values()) or last_round):
                valid = [c for c in writes if not errors[c.id]]
                if not valid:
                    msg = "제안한 내용이 검증을 통과하지 못했다:\n" + "\n".join(
                        f"- {e}" for errs in errors.values() for e in errs)
                    return {"response": (reply.text + "\n\n" if reply.text else "") + msg, "pending_actions": [],
                            "auto_results": auto_results, "contents": None}
                invalid = [c for c in writes if errors[c.id]]
                state = {"messages": messages,
                         "prefilled": reads_done + [tool_message(c, {"success": False, "errors": errors[c.id]})
                                                    for c in invalid]}
                return {
                    "response": reply.text,
                    "pending_actions": [{"tool": c.name, "args": c.args, "call_id": c.id,
                                         "description": self.describe_fn(c.name, c.args)} for c in valid],
                    "auto_results": auto_results,
                    "contents": state,
                }

            # no approvable write yet: answer every call and let the model continue
            messages.extend(reads_done)
            for c in writes:
                messages.append(tool_message(c, {"success": False, "errors": errors[c.id],
                                                 "message": "검증 실패. 오류를 고쳐 다시 제안한다."}))

        return {"response": "도구 호출 횟수가 초과되었다.", "pending_actions": [],
                "auto_results": auto_results, "contents": None}

    def execute_pending(self, pending_actions, contents):
        """2단계: run the approved calls, send the results to the model, return its final answer."""
        from src.agents.llm import ToolCall
        executed = []
        state = contents or {"messages": [], "prefilled": []}
        messages = list(state["messages"]) + list(state.get("prefilled", []))
        for a in pending_actions:
            r = self._execute_tool(a["tool"], a["args"])
            executed.append(r)
            messages.append(tool_message(ToolCall(name=a["tool"], args=a["args"], id=a.get("call_id", "")), r["result"]))
        try:
            final_text = self.provider.complete(self.system_prompt(), messages, self.tools).text if messages else ""
        except Exception:
            final_text = ""
        if not final_text:
            final_text = "액션 실행 완료:\n" + "\n".join(
                f"- {ex['tool']}: {ex['result'].get('message', '완료')}" for ex in executed)
        return final_text, executed

    def _build_prompt(self, context, query, history):
        recent = [m for m in history[-5:] if m.get("role") in ("user", "assistant")]
        history_text = "\n".join(f"{'사용자' if m['role'] == 'user' else 'AI'}: {m['content'][:500]}" for m in recent)
        return f"[현재 데이터 문맥]\n{context}\n\n[이전 대화 내역]\n{history_text}\n\n[사용자 질문]\n{query}"

    def _execute_tool(self, tool_name, tool_args):
        """Tool executor를 호출하고 결과를 반환."""
        if not self.tool_executor:
            return {"tool": tool_name, "args": tool_args,
                    "result": {"success": False, "message": "Tool executor 미설정"}, "state_changed": False}
        try:
            result = self.tool_executor(tool_name, tool_args)
            return {"tool": tool_name, "args": tool_args, "result": result,
                    "state_changed": result.get("state_changed", False)}
        except Exception as e:
            return {"tool": tool_name, "args": tool_args,
                    "result": {"success": False, "message": f"Tool 실행 오류: {e}"}, "state_changed": False}
