"""
ToolAgent — Gemini Function Calling을 지원하는 확장 Agent.

2단계 흐름:
  1단계: AI가 tool call 제안 → 실행하지 않고 pending actions로 반환
  2단계: 사용자 승인 후 → tool 실행 → 결과를 Gemini에 전달 → 최종 응답
"""

import google.generativeai as genai
from src.agents.agent_manager import Agent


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


class ToolAgent(Agent):
    """Function Calling을 지원하는 AI Agent (확인 UI 포함)."""

    MAX_TOOL_ROUNDS = 5

    def __init__(self, name, role, tools=None, tool_executor=None, **kwargs):
        super().__init__(name, role, **kwargs)
        self.tools = tools or []
        self.tool_executor = tool_executor

        # tools가 있으면 model을 tools 포함하여 재생성
        if self.tools and self.api_key:
            model_name = kwargs.get("model_name") or "gemini-1.5-flash"
            if not model_name.startswith("models/"):
                model_name = f"models/{model_name}"
            try:
                self.model = genai.GenerativeModel(
                    model_name,
                    tools=self.tools,
                )
            except Exception as e:
                print(f"ToolAgent model init error: {e}")

    def propose_actions(self, context, query, history=None):
        """
        1단계: AI에게 질문 → tool call이 있으면 실행하지 않고 제안만 반환.

        읽기 전용 tool(get_*)은 즉시 실행하고, 쓰기 tool(set/add/remove/toggle)은
        pending으로 반환한다.

        Returns
        -------
        dict
            {
                "response": str,          # AI 텍스트 응답 (있으면)
                "pending_actions": list,   # 승인 필요한 액션들
                "auto_results": list,      # 자동 실행된 읽기 전용 결과
                "contents": list,          # Gemini 대화 상태 (2단계에서 재사용)
            }
        """
        if not self.model:
            return {
                "response": f"[{self.name}] AI 모드가 비활성화되어 있습니다.",
                "pending_actions": [],
                "auto_results": [],
                "contents": [],
            }

        if history is None:
            history = []

        contents = self._build_contents(context, query, history)
        pending_actions = []
        auto_results = []

        for _round in range(self.MAX_TOOL_ROUNDS):
            try:
                response = self.model.generate_content(contents)
            except Exception as e:
                return {
                    "response": f"AI 응답 생성 중 오류: {e}",
                    "pending_actions": [],
                    "auto_results": auto_results,
                    "contents": contents,
                }

            candidate = response.candidates[0]
            part = candidate.content.parts[0]

            fc = part.function_call
            if fc and fc.name:
                tool_name = fc.name
                tool_args = dict(fc.args) if fc.args else {}

                if tool_name in READ_ONLY_TOOLS:
                    # 읽기 전용 → 즉시 실행
                    result = self._execute_tool(tool_name, tool_args)
                    auto_results.append(result)

                    # Gemini에 결과 전달하여 대화 계속
                    contents.append(candidate.content)
                    contents.append(
                        genai.protos.Content(
                            role="user",
                            parts=[
                                genai.protos.Part(
                                    function_response=genai.protos.FunctionResponse(
                                        name=tool_name,
                                        response={"result": result["result"]},
                                    )
                                )
                            ],
                        )
                    )
                    continue
                else:
                    # 쓰기 액션 → pending으로 저장
                    pending_actions.append({
                        "tool": tool_name,
                        "args": tool_args,
                        "description": describe_action(tool_name, tool_args),
                    })

                    # 모든 parts에서 추가 function_call 수집
                    for extra_part in candidate.content.parts[1:]:
                        efc = extra_part.function_call
                        if efc and efc.name and efc.name not in READ_ONLY_TOOLS:
                            extra_args = dict(efc.args) if efc.args else {}
                            pending_actions.append({
                                "tool": efc.name,
                                "args": extra_args,
                                "description": describe_action(efc.name, extra_args),
                            })

                    # pending이 있으면 여기서 멈춤 (실행 안 함)
                    # AI의 텍스트 응답이 있는지 확인
                    text_response = ""
                    for p in candidate.content.parts:
                        if hasattr(p, "text") and p.text:
                            text_response += p.text

                    return {
                        "response": text_response.strip() if text_response else "",
                        "pending_actions": pending_actions,
                        "auto_results": auto_results,
                        "contents": contents,
                    }

            # 텍스트 응답
            try:
                return {
                    "response": response.text.strip(),
                    "pending_actions": [],
                    "auto_results": auto_results,
                    "contents": contents,
                }
            except Exception:
                return {
                    "response": "응답을 생성할 수 없습니다.",
                    "pending_actions": [],
                    "auto_results": auto_results,
                    "contents": contents,
                }

        return {
            "response": "도구 호출 횟수가 초과되었습니다.",
            "pending_actions": pending_actions,
            "auto_results": auto_results,
            "contents": contents,
        }

    def execute_pending(self, pending_actions, contents):
        """
        2단계: 승인된 pending actions를 실행하고,
        결과를 Gemini에 전달하여 최종 응답을 생성.

        Returns
        -------
        tuple[str, list[dict]]
            (최종 AI 응답, 실행 결과 리스트)
        """
        executed = []

        for action in pending_actions:
            tool_name = action["tool"]
            tool_args = action["args"]
            result = self._execute_tool(tool_name, tool_args)
            executed.append(result)

            # Gemini 대화에 function call + response 추가
            contents.append(
                genai.protos.Content(
                    role="model",
                    parts=[
                        genai.protos.Part(
                            function_call=genai.protos.FunctionCall(
                                name=tool_name,
                                args=tool_args,
                            )
                        )
                    ],
                )
            )
            contents.append(
                genai.protos.Content(
                    role="user",
                    parts=[
                        genai.protos.Part(
                            function_response=genai.protos.FunctionResponse(
                                name=tool_name,
                                response={"result": result["result"]},
                            )
                        )
                    ],
                )
            )

        # Gemini에 결과 전달 → 최종 응답 요청
        try:
            response = self.model.generate_content(contents)
            final_text = response.text.strip()
        except Exception as e:
            # 요약 직접 생성
            summaries = []
            for ex in executed:
                msg = ex["result"].get("message", "완료")
                summaries.append(f"- {ex['tool']}: {msg}")
            final_text = "액션 실행 완료:\n" + "\n".join(summaries)

        return final_text, executed

    def _build_contents(self, context, query, history):
        """대화 히스토리 + 현재 질문을 Gemini Content 리스트로 변환."""
        system_text = (
            f"당신은 투자 전략 전문가 {self.name}입니다. 역할: {self.role}\n\n"
            f"[현재 데이터 문맥]\n{context}\n\n"
            "[중요 규칙]\n"
            "1. 사용자가 필터 설정, 변경, 추가, 삭제, 스크리닝을 요청하면 반드시 tool을 호출하세요.\n"
            "2. 텍스트로 '이렇게 하면 됩니다'라고 설명하지 말고, 직접 tool을 호출하세요.\n"
            "3. 필터를 변경한 후에는 get_screener_results를 호출하여 결과를 확인하세요.\n"
            "4. 일반 분석 질문에는 텍스트로 답변하세요.\n"
            "5. 한국어로 답변해 주세요.\n"
        )

        recent_history = history[-5:] if len(history) > 5 else history

        history_text = ""
        if recent_history:
            history_text = "\n[이전 대화 내역]\n"
            for msg in recent_history:
                if msg["role"] == "tool":
                    continue  # tool 결과는 건너뜀
                role_label = "사용자" if msg["role"] == "user" else "AI"
                content = msg["content"][:500] if len(msg["content"]) > 500 else msg["content"]
                history_text += f"{role_label}: {content}\n"

        full_prompt = f"{system_text}\n{history_text}\n[사용자 질문]\n{query}"
        return [
            genai.protos.Content(
                role="user",
                parts=[genai.protos.Part(text=full_prompt)],
            )
        ]

    def _execute_tool(self, tool_name, tool_args):
        """Tool executor를 호출하고 결과를 반환."""
        if not self.tool_executor:
            return {
                "tool": tool_name,
                "args": tool_args,
                "result": {"success": False, "message": "Tool executor 미설정"},
                "state_changed": False,
            }
        try:
            result = self.tool_executor(tool_name, tool_args)
            return {
                "tool": tool_name,
                "args": tool_args,
                "result": result,
                "state_changed": result.get("state_changed", False),
            }
        except Exception as e:
            return {
                "tool": tool_name,
                "args": tool_args,
                "result": {"success": False, "message": f"Tool 실행 오류: {e}"},
                "state_changed": False,
            }
