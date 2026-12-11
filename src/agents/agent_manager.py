"""Plain chat agent (no tools) on the configured LLM provider."""

from src.agents.llm import make_provider


class Agent:
    def __init__(self, name, role, provider=None, config=None, model_name=None, **_ignored):
        self.name = name
        self.role = role
        cfg = dict(config or {})
        if model_name and "model_name" not in cfg:
            cfg["model_name"] = model_name
        try:
            self.provider = provider if provider is not None else make_provider(cfg)
        except Exception as e:      # missing SDK or bad config: run without AI
            print(f"LLM provider unavailable: {e}")
            self.provider = None

    @property
    def model(self):                # kept for callers that check `agent.model`
        return self.provider

    def system_prompt(self) -> str:
        return (f"당신은 투자 전략 분석가 {self.name}입니다. 역할: {self.role}\n"
                "주어진 데이터에 근거해 답하고, 데이터에 없는 내용은 추론임을 밝히세요. "
                "투자를 권유하지 마세요. 한국어로 답하세요.")

    def chat(self, context, query, history=None):
        if not self.provider:
            return f"[{self.name}] AI가 꺼져 있습니다. 설정 페이지에서 모델과 API 키를 확인하세요."
        recent = [m for m in (history or [])[-5:] if m.get("role") in ("user", "assistant")]
        history_str = "\n".join(f"{'사용자' if m['role'] == 'user' else 'AI'}: {m['content'][:500]}" for m in recent)
        prompt = f"[현재 데이터]\n{context}\n\n[이전 대화]\n{history_str}\n\n[질문]\n{query}"
        try:
            return self.provider.complete(self.system_prompt(), [{"role": "user", "content": prompt}]).text
        except Exception as e:
            return f"AI 응답 생성 중 오류가 발생했습니다: {e}"
