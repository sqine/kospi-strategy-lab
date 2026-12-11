"""
Chat-First UI: 채팅이 곧 메인 인터페이스.

각 페이지의 본문 콘텐츠(차트, 테이블, 지표)가 채팅 메시지 안에 표시되고,
사용자 질문·AI 응답·도구 실행이 같은 스레드에서 이루어짐.

페이지 전환 시 대화 히스토리 유지 (통합 + 페이지 태그).

Tool calling 지원:
  - AI가 액션을 제안하면 확인 UI(수락/거절) 표시
  - 읽기 전용 tool은 자동 실행, 쓰기 tool은 사용자 확인 필요
"""

import time
import streamlit as st
import streamlit.components.v1 as components
import importlib
import src.agents.agent_manager as agent_manager
from src.widgets.ai_chat import render_ai_message
from src.widgets.ai_chat.content_blocks import ContentPage
from src.widgets.ai_chat.content_renderer import render_content_blocks
from src.widgets.ai_chat.slash_commands import (
    get_commands_for_page, match_slash_command,
)
from src.shared.styles.tokens import tokens as _t


# 페이지 키 → 표시 라벨 (태그용)
_PAGE_LABELS = {
    "screener": "스크리너",
    "analysis": "주가 분석",
    "comparison": "종목 비교",
    "strategy": "전략 수립",
    "strat_comp": "전략 비교",
    "macro": "매크로",
}

# 페이지 태그 색상
_PAGE_COLORS = {
    "screener": "blue",
    "analysis": "green",
    "comparison": "orange",
    "strategy": "red",
    "strat_comp": "violet",
    "macro": "gray",
}


def _stream_text(text: str, chunk_size: int = 3, delay: float = 0.015):
    """타이핑 효과 제너레이터 — 텍스트를 청크 단위로 yield."""
    for i in range(0, len(text), chunk_size):
        yield text[i : i + chunk_size]
        time.sleep(delay)


def _split_summary_prompt(summary: str) -> tuple[str, str]:
    """summary 끝의 '💬 ...' 안내 문구를 분리. (분석 내용, 안내 문구) 반환."""
    if not summary:
        return "", ""
    # "---\n💬 ..." 패턴을 찾아서 분리
    sep = "---\n💬"
    idx = summary.rfind(sep)
    if idx >= 0:
        body = summary[:idx].rstrip()
        prompt = summary[idx + len("---\n"):].strip()
        return body, prompt
    return summary, ""


def _page_tag(page_key: str) -> str:
    """페이지 태그 배지 마크다운."""
    label = _PAGE_LABELS.get(page_key, page_key)
    color = _PAGE_COLORS.get(page_key, "blue")
    return f":{color}-background[{label}]"


# 필터 변경 관련 tool 이름들
_FILTER_TOOLS = {"set_filter", "add_filter", "remove_filter", "toggle_filter"}


# ─── Pending Actions (Tool Calling) ─────────────────────────────────────────

def _render_pending_actions(page_key: str):
    """pending actions 확인 UI."""
    pending_key = f"{page_key}_pending_actions"
    pending = st.session_state.get(pending_key)
    if not pending:
        return

    actions = pending.get("actions", [])
    ai_note = pending.get("ai_response", "")
    if not actions:
        return

    # 필터 관련 액션이 포함되어 있는지 확인
    has_filter_actions = any(
        a.get("tool") in _FILTER_TOOLS for a in actions
    )

    with st.container():
        st.markdown("---")
        st.markdown("#### :material/smart_toy: AI가 다음 액션을 실행하려고 합니다")
        if ai_note:
            st.info(ai_note, icon="💬")
        for i, action in enumerate(actions):
            st.markdown(f"**{i + 1}.** {action['description']}")

        # 필터 변경 액션이 있으면 "기존 필터 초기화" 옵션 표시
        if has_filter_actions:
            replace_key = f"{page_key}_replace_filters"
            st.checkbox(
                "기존 필터 초기화 후 새 필터만 적용",
                value=st.session_state.get(replace_key, False),
                key=replace_key,
                help="체크하면 기존 필터를 모두 삭제한 뒤 위 액션의 필터만 적용합니다.",
            )

        col_accept, col_reject, col_spacer = st.columns([1, 1, 3])
        with col_accept:
            if st.button("수락", icon=":material/check_circle:",
                         key=f"accept_{page_key}", type="primary",
                         use_container_width=True):
                _handle_accept(page_key)
        with col_reject:
            if st.button("거절", icon=":material/cancel:",
                         key=f"reject_{page_key}",
                         use_container_width=True):
                _handle_reject(page_key)


def _handle_accept(page_key: str):
    """수락 Phase 1: pending 데이터를 executing으로 이동 → rerun으로 화면 갱신."""
    pending_key = f"{page_key}_pending_actions"
    executing_key = f"{page_key}_executing_actions"
    replace_key = f"{page_key}_replace_filters"

    pending = st.session_state.get(pending_key)
    if not pending:
        return

    # "기존 필터 초기화" 옵션 값 전달
    pending["replace_filters"] = st.session_state.pop(replace_key, False)

    # pending → executing 으로 이동 (수락/거절 UI 제거, 실행 대기)
    st.session_state[executing_key] = pending
    del st.session_state[pending_key]
    st.rerun()


def _process_accepted_actions(page_key: str):
    """수락 Phase 2: 실제 액션 실행 (화면에 수락 상태 표시 후 호출)."""
    executing_key = f"{page_key}_executing_actions"
    history_key = "global_chat_history"
    agent_key = f"{page_key}_agent"

    executing = st.session_state.pop(executing_key, None)
    if not executing:
        return

    actions = executing.get("actions", [])
    contents = executing.get("contents", [])
    agent = st.session_state.get(agent_key)

    # "기존 필터 초기화 후 적용" 옵션: 필터 관련 액션 실행 전 기존 필터 제거
    if executing.get("replace_filters"):
        has_filter_write = any(a.get("tool") in _FILTER_TOOLS for a in actions)
        if has_filter_write:
            st.session_state.screener_filters = []
            from src.agents.tools.screener_tools import _sync_filter_session_keys, _save_filters
            _sync_filter_session_keys()
            _save_filters()
            # set_filter → add_filter 변환 (초기화 후엔 기존 필터가 없으므로)
            for a in actions:
                if a.get("tool") == "set_filter":
                    a["tool"] = "add_filter"

    if agent and hasattr(agent, "execute_pending") and actions:
        if executing.get("tool_executor"):
            agent.tool_executor = executing["tool_executor"]
        final_response, executed = agent.execute_pending(actions, contents)

        tool_parts = []
        for ex in executed:
            result_msg = ex["result"].get("message", "완료")
            tool_parts.append(f"- **{ex['tool']}**: {result_msg}")
        if tool_parts:
            st.session_state[history_key].append(
                {"role": "tool", "content": "\n".join(tool_parts), "page": page_key}
            )
        st.session_state[history_key].append(
            {"role": "assistant", "content": final_response, "page": page_key}
        )
    else:
        st.session_state[history_key].append(
            {"role": "assistant", "content": "액션을 실행할 수 없습니다.", "page": page_key}
        )

    st.rerun()


def _handle_reject(page_key: str):
    pending_key = f"{page_key}_pending_actions"
    replace_key = f"{page_key}_replace_filters"
    history_key = "global_chat_history"

    st.session_state[history_key].append(
        {"role": "assistant",
         "content": "액션이 취소되었습니다. 다른 요청이 있으시면 말씀해 주세요.",
         "page": page_key}
    )
    if pending_key in st.session_state:
        del st.session_state[pending_key]
    st.session_state.pop(replace_key, None)
    st.rerun()


# ─── 초기화 확인 다이얼로그 ──────────────────────────────────────────────────

@st.dialog("⚠️ 대화 초기화", width="small")
def _confirm_clear_dialog(page_key: str):
    """초기화 확인 팝업."""
    history_key = "global_chat_history"
    agent_key = f"{page_key}_agent"
    pending_key = f"{page_key}_pending_actions"
    confirm_clear_key = f"{page_key}_confirm_clear"

    st.warning("대화 내역이 모두 삭제됩니다. 정말 초기화하시겠습니까?")
    c_yes, c_no = st.columns(2)
    with c_yes:
        if st.button("초기화", icon=":material/delete_forever:",
                     key=f"confirm_yes_{page_key}", type="primary",
                     use_container_width=True):
            st.session_state[history_key] = []
            for k in [agent_key, pending_key, f"{page_key}_welcomed"]:
                if k in st.session_state:
                    del st.session_state[k]
            st.session_state[confirm_clear_key] = False
            st.rerun()
    with c_no:
        if st.button("취소", key=f"confirm_no_{page_key}",
                     use_container_width=True):
            st.session_state[confirm_clear_key] = False
            st.rerun()


# ─── 메인 렌더 함수 ─────────────────────────────────────────────────────────

def render_chat_page(
    page_key: str,
    page_label: str,
    agent_name: str,
    agent_role: str,
    build_context,
    page_content: ContentPage,
    quick_prompts: dict,
    *,
    tools: list = None,
    tool_executor=None,
    actions: list[dict] = None,
    agent_options: dict = None,
):
    """
    Chat-First 페이지 렌더.

    채팅이 메인 UI: 콘텐츠(차트/테이블) + 대화 히스토리 + 입력이 하나의 흐름.
    """
    agent_key = f"{page_key}_agent"
    history_key = "global_chat_history"
    pending_key = f"{page_key}_pending_actions"
    use_tools = bool(tools and tool_executor)

    # ── Agent 초기화 ──
    need_init = agent_key not in st.session_state
    if not need_init:
        existing = st.session_state[agent_key]
        if getattr(existing, "role", None) != agent_role:
            need_init = True
        elif use_tools:
            from src.agents.tool_agent import ToolAgent as _TA
            if not isinstance(existing, _TA):
                need_init = True

    if need_init:
        importlib.reload(agent_manager)
        model_name = st.session_state.ai_config.get(
            "model_name", "gemini-3.1-flash-lite-preview"
        )
        if use_tools:
            from src.agents.tool_agent import ToolAgent
            st.session_state[agent_key] = ToolAgent(
                agent_name, agent_role,
                tools=tools, tool_executor=tool_executor,
                model_name=model_name,
                **(agent_options or {}),
            )
        else:
            st.session_state[agent_key] = agent_manager.Agent(
                agent_name, agent_role, model_name=model_name
            )

    if history_key not in st.session_state:
        st.session_state[history_key] = []

    has_pending = bool(st.session_state.get(pending_key))

    # ── 페이지 진입 시 안내 메시지를 히스토리에 자동 삽입 ──
    welcome_key = f"{page_key}_welcomed"
    if not st.session_state.get(welcome_key):
        welcome_msg = f"**{page_label}** 페이지입니다. 궁금한 점을 질문하거나 명령어를 입력하세요."
        st.session_state[history_key].append(
            {"role": "assistant", "content": welcome_msg, "page": page_key}
        )
        st.session_state[welcome_key] = True

    # ── 아바타 제거 + 채팅 메시지 패딩 통일 + 유저 메시지 우측 정렬 CSS ──
    st.markdown(
        f'<style>'
        f'[data-testid="stChatMessage"] > div:first-child '
        f'{{ display: none !important; }}'
        f'[data-testid="stChatMessage"] '
        f'{{ padding-left: 0 !important; gap: 0 !important; }}'
        f'[data-testid="stChatMessage"][aria-label="chat message from user"] {{'
        f'  background-color: {_t.color.primary_light} !important;'
        f'  border-radius: {_t.radius.lg} !important;'
        f'  padding: 0.5rem 1rem !important;'
        f'}}'
        f'[data-testid="stChatMessage"][aria-label="chat message from user"] > div:last-child {{'
        f'  text-align: right !important;'
        f'  padding: 0.25rem 0.5rem !important;'
        f'}}'
        f'[class*="st-key-chat_input_"] input {{'
        f'  height: 3rem !important;'
        f'  font-size: {_t.font.size_base} !important;'
        f'}}'
        f'</style>',
        unsafe_allow_html=True,
    )

    # ─────────────────────────────────────────────────────────────────────
    # 1. 채팅 컨테이너 (본문 전체 — 뷰포트 꽉 채움)
    #    라이브 콘텐츠 → 액션 카드 → 히스토리 → pending
    # ─────────────────────────────────────────────────────────────────────
    history = st.session_state[history_key]
    has_actions = bool(actions and not has_pending)
    is_processing = bool(st.session_state.get(f"{page_key}_processing_query"))

    chat_container = st.container()
    with chat_container:
        # ── 히스토리 메시지 ──
        for msg in history:
            msg_page = msg.get("page", page_key)
            if msg["role"] == "tool":
                with st.expander("🔧 AI 액션 실행 내역", expanded=False):
                    st.caption(_page_tag(msg_page))
                    st.markdown(msg["content"])
            else:
                with st.chat_message(msg["role"]):
                    st.caption(_page_tag(msg_page))
                    st.markdown(msg["content"])

        # ── 라이브 콘텐츠 (차트/테이블 등 — 채팅 내 임베드) ──
        # summary는 AI 응답에 통합하여 표시 (분절감 해소)
        # pending(수락/거절 대기) 중에는 테이블 숨김 — 아직 확정 전이므로
        _has_user_msg = any(m["role"] == "user" for m in history)
        if page_content and page_content.blocks and not has_pending:
            if is_processing:
                # 대기 중: 스켈레톤 플레이스홀더
                with st.chat_message("assistant"):
                    st.caption(_page_tag(page_key))
                    _skel_css = (
                        f'<div style="'
                        f'background: linear-gradient(90deg, {_t.color.border_light} 25%, {_t.color.border} 50%, {_t.color.border_light} 75%);'
                        f'background-size: 200% 100%;'
                        f'animation: skeleton-pulse 1.5s ease-in-out infinite;'
                        f'border-radius: {_t.radius.md};'
                        f'height: 120px; width: 100%;'
                        f'"></div>'
                        f'<style>@keyframes skeleton-pulse {{'
                        f'0% {{ background-position: 200% 0; }}'
                        f'100% {{ background-position: -200% 0; }}'
                        f'}}</style>'
                    )
                    st.markdown(_skel_css, unsafe_allow_html=True)
            else:
                with st.chat_message("assistant"):
                    st.caption(_page_tag(page_key))
                    # 첫 진입 시(유저 메시지 없음)에만 summary 표시, 이후엔 AI 응답에 통합
                    if page_content.summary and not _has_user_msg:
                        st.markdown(page_content.summary)
                    render_content_blocks(page_content.blocks, key_prefix=f"live_{page_key}")

        # ── 액션 카드 (항상 히스토리 아래, 대기 중에는 숨김) ──
        if has_actions and not is_processing:
            with st.chat_message("assistant"):
                st.caption(_page_tag(page_key))
                for act in actions:
                    if act.get("context"):
                        st.markdown(act["context"])
                        break
                col_btns = st.columns([1] * len(actions) + [max(1, 4 - len(actions))])
                for i, act in enumerate(actions):
                    with col_btns[i]:
                        btn_type = act.get("type", "secondary")
                        if st.button(
                            act["label"],
                            icon=f":material/{act['icon']}:" if act.get("icon") else None,
                            key=f"action_{page_key}_{act['key']}",
                            type=btn_type,
                            use_container_width=True,
                        ):
                            st.session_state[f"{page_key}_{act['key']}"] = True
                            st.rerun()

        if use_tools:
            _render_pending_actions(page_key)

            # ── 수락 후 액션 실행 (Phase 2) ──
            executing_key = f"{page_key}_executing_actions"
            if st.session_state.get(executing_key):
                with st.spinner("액션을 실행하는 중..."):
                    _process_accepted_actions(page_key)

        # ─────────────────────────────────────────────────────────────────
        # 3. 추천 질문 + 명령어 (채팅 컨테이너 안, 마지막 메시지 바로 다음)
        # ─────────────────────────────────────────────────────────────────
        _slash_commands = get_commands_for_page(page_key)
        confirm_clear_key = f"{page_key}_confirm_clear"

        # ── tips/명령어 버튼 전역 CSS (st-key 클래스 타겟팅) ──
        _tip_css = (
            f'<style>'
            # tips 버튼 (key: chip_*)
            f'[class*="st-key-chip_"] .stButton > button,'
            f'[class*="st-key-cmdpanel_"] .stButton > button {{'
            f'  background-color: {_t.color.tips_btn_bg};'
            f'  border: 1px solid {_t.color.tips_border};'
            f'  color: {_t.color.tips_text};'
            f'  border-radius: 20px;'
            f'  font-size: {_t.font.size_sm};'
            f'  padding: 0.25rem 0.75rem;'
            f'  transition: {_t.transition.default};'
            f'  white-space: nowrap;'
            f'  overflow: hidden;'
            f'  text-overflow: ellipsis;'
            f'}}'
            f'[class*="st-key-chip_"] .stButton > button:hover,'
            f'[class*="st-key-cmdpanel_"] .stButton > button:hover {{'
            f'  background-color: {_t.color.tips_btn_hover};'
            f'  border-color: {_t.color.tips_text};'
            f'}}'
            # 초기화(clear_chat) 버튼 — danger 스타일
            f'[class*="st-key-cmdpanel_"][class*="clear_chat"] .stButton > button {{'
            f'  background-color: {_t.color.danger_btn_bg} !important;'
            f'  border: 1px solid {_t.color.danger_border} !important;'
            f'  color: {_t.color.danger} !important;'
            f'}}'
            f'[class*="st-key-cmdpanel_"][class*="clear_chat"] .stButton > button:hover {{'
            f'  background-color: {_t.color.danger_btn_hover} !important;'
            f'  border-color: {_t.color.danger_border_hover} !important;'
            f'}}'
            # 다이얼로그 상하좌우 중앙 정렬
            f'[data-testid="stDialog"] > div:first-child {{'
            f'  min-height: auto !important;'
            f'  height: 100% !important;'
            f'  display: flex !important;'
            f'  align-items: center !important;'
            f'  justify-content: center !important;'
            f'}}'
            f'</style>'
        )
        st.markdown(_tip_css, unsafe_allow_html=True)

        # ── 추천 질문 칩 (tips) ──
        if quick_prompts and not has_pending and not is_processing:
            chips = []
            for cat in quick_prompts:
                for item in quick_prompts[cat]:
                    chips.append(item)
                    break
                if len(chips) >= 3:
                    break

            if chips:
                cols = st.columns([1] * len(chips) + [max(1, 4 - len(chips))])
                for i, item in enumerate(chips):
                    with cols[i]:
                        if st.button(
                            item["label"],
                            icon=":material/tips_and_updates:",
                            key=f"chip_{page_key}_{item['label']}",
                            use_container_width=True,
                        ):
                            # tips 클릭 → 입력창에 텍스트 채우기 (즉시 실행 X)
                            prefill_key = f"{page_key}_prefill"
                            st.session_state[prefill_key] = item["prompt"]
                            st.rerun()

        # ── 명령어 버튼 (항상 표시, 한 줄) ──
        if _slash_commands and not has_pending and not is_processing:
            all_cmds = list(_slash_commands)
            cmd_cols = st.columns([1] * len(all_cmds) + [max(1, 4 - len(all_cmds))])
            for i, cmd in enumerate(all_cmds):
                with cmd_cols[i]:
                    # 초기화 버튼은 warning 아이콘
                    if cmd.action == "clear_chat":
                        icon_str = ":material/warning:"
                    else:
                        icon_str = f":material/{cmd.icon}:" if cmd.icon else None
                    if st.button(
                        f"{cmd.command}",
                        icon=icon_str,
                        key=f"cmdpanel_{page_key}_{cmd.action}",
                        use_container_width=True,
                        help=cmd.description,
                    ):
                        if cmd.action == "clear_chat":
                            st.session_state[confirm_clear_key] = True
                            st.rerun()
                        else:
                            # 유저 메시지로 명령 표시 → 액션 실행
                            st.session_state[history_key].append(
                                {"role": "user",
                                 "content": f"{cmd.command} — {cmd.description}",
                                 "page": page_key}
                            )
                            st.session_state[f"{page_key}_{cmd.action}"] = True
                            st.rerun()

    # 초기화 확인 다이얼로그 (chat_container 밖에서 호출)
    if st.session_state.get(confirm_clear_key):
        _confirm_clear_dialog(page_key)

    # ── 하단 스페이서 + 자동 스크롤 ──
    # 마지막 메시지가 뷰포트 상단에 오도록 동적 계산
    msg_count = len(history) + (1 if page_content and page_content.blocks else 0) + (1 if has_actions else 0)
    if msg_count > 0:
        st.markdown(
            '<div id="chat-bottom-spacer" style="min-height:0px;"></div>',
            unsafe_allow_html=True,
        )
    components.html(
        """<script>
        try {
            var doc = window.parent.document;
            var spacer = doc.getElementById('chat-bottom-spacer');
            var vh = window.parent.innerHeight;
            var inputH = 80;

            // 스페이서 높이: 뷰포트 크기만큼 확보
            // → 유저 메시지가 항상 최상단에 올 수 있도록 아래 여백 보장
            if (spacer) {
                spacer.style.minHeight = Math.max(0, vh - inputH) + 'px';
            }

            // 마지막 유저 메시지를 찾아서 최상단으로 스크롤
            var userMsgs = doc.querySelectorAll(
                '[data-testid="stChatMessage"][aria-label="chat message from user"]'
            );
            var lastUserMsg = userMsgs.length > 0
                ? userMsgs[userMsgs.length - 1] : null;

            if (lastUserMsg) {
                lastUserMsg.scrollIntoView({ behavior: 'smooth', block: 'start' });
            } else {
                // 유저 메시지가 없으면 마지막 메시지로 스크롤
                var allMsgs = doc.querySelectorAll('[data-testid="stChatMessage"]');
                var lastMsg = allMsgs.length > 0
                    ? allMsgs[allMsgs.length - 1] : null;
                if (lastMsg) {
                    lastMsg.scrollIntoView({ behavior: 'smooth', block: 'start' });
                } else if (spacer) {
                    spacer.scrollIntoView({ behavior: 'smooth', block: 'end' });
                }
            }
        } catch(e) {}
        </script>""",
        height=0,
    )
    if _slash_commands:
        page_only = [c for c in _slash_commands if c.action != "clear_chat"]
        if page_only:
            cmd_hint = " · ".join(c.command for c in page_only)
            placeholder = f"질문 또는 명령 입력 ({cmd_hint})"
        else:
            placeholder = "질문 또는 명령 입력..."
    elif use_tools:
        placeholder = "필터 설정을 지시하거나 분석을 요청하세요..."
    else:
        placeholder = "분석 결과에 대해 더 물어보세요..."
    # 카운터 기반 키: 전송 시 카운터 증가 → 새 key → 빈 입력창 (중복 전송 방지)
    submit_count = st.session_state.get(f"{page_key}_submit_count", 0)
    input_key = f"chat_input_{page_key}_{submit_count}"

    # tips 클릭으로 prefill된 텍스트가 있으면 입력창에 반영
    prefill_key = f"{page_key}_prefill"
    prefill_text = st.session_state.pop(prefill_key, None)
    if prefill_text:
        st.session_state[input_key] = prefill_text

    col_inp, col_send = st.columns([9, 1])
    with col_inp:
        user_query = st.text_input(
            "chat_input",
            placeholder=placeholder,
            key=input_key,
            disabled=has_pending or is_processing,
            label_visibility="collapsed",
        )
    with col_send:
        if is_processing:
            # 대기 중: 정지(취소) 버튼
            cancel_clicked = st.button(
                "",
                icon=":material/stop_circle:",
                key=f"chat_cancel_{page_key}",
                use_container_width=True,
            )
            if cancel_clicked:
                # 처리 중인 쿼리 취소
                pkey = f"{page_key}_processing_query"
                if pkey in st.session_state:
                    del st.session_state[pkey]
                st.session_state[history_key].append(
                    {"role": "assistant",
                     "content": "요청이 취소되었습니다.",
                     "page": page_key}
                )
                st.rerun()
            send_clicked = False
        else:
            send_clicked = st.button(
                "",
                icon=":material/send:",
                key=f"chat_send_{page_key}",
                disabled=has_pending,
                use_container_width=True,
            )

    # ── 전송 처리 ──
    if user_query and not send_clicked and not is_processing:
        send_clicked = True

    final_query = user_query if send_clicked else None

    # ── 슬래시 명령 감지 ──
    if final_query and final_query.startswith("/") and not has_pending:
        matched_cmd = match_slash_command(final_query, page_key)
        if matched_cmd:
            st.session_state[f"{page_key}_submit_count"] = submit_count + 1
            # /초기화 명령은 확인 경고 표시
            if matched_cmd.action == "clear_chat":
                st.session_state[confirm_clear_key] = True
            else:
                st.session_state[f"{page_key}_{matched_cmd.action}"] = True
            st.rerun()
        else:
            # 부분 매칭 후보 표시 (/ 만 입력한 경우 등)
            candidates = [c for c in _slash_commands
                          if c.command.startswith(final_query.strip())]
            if candidates and not send_clicked:
                # 후보가 있으면 AI로 보내지 않음 (자동완성 대기)
                final_query = None

    processing_key = f"{page_key}_processing_query"

    # ── Phase 1: 유저 메시지 먼저 히스토리에 추가 → rerun으로 화면 갱신 ──
    if final_query and not has_pending:
        st.session_state[history_key].append(
            {"role": "user", "content": final_query, "page": page_key}
        )
        st.session_state[f"{page_key}_submit_count"] = submit_count + 1
        st.session_state[processing_key] = final_query
        st.rerun()

    # ── Phase 2: 유저 메시지가 화면에 표시된 후 AI 처리 ──
    queued_query = st.session_state.pop(processing_key, None)
    if queued_query and not has_pending:
        context = build_context()
        agent = st.session_state[agent_key]

        if use_tools and hasattr(agent, "propose_actions"):
            if tool_executor:
                agent.tool_executor = tool_executor

            with st.spinner("AI가 분석 중..."):
                proposal = agent.propose_actions(
                    context=context,
                    query=queued_query,
                    history=st.session_state[history_key][:-1],
                )

            pending_actions = proposal.get("pending_actions", [])
            ai_response = proposal.get("response", "")

            # summary 분리: 분석 본문 + 안내 문구 (💬)
            _s_body, _s_prompt = _split_summary_prompt(
                page_content.summary if page_content else ""
            )

            if pending_actions:
                st.session_state[pending_key] = {
                    "actions": pending_actions,
                    "ai_response": ai_response,
                    "contents": proposal.get("contents", []),
                    "tool_executor": tool_executor,
                }
                # pending 상태에서는 AI 응답을 히스토리에 추가하지 않음
                # 수락/거절 UI의 info 박스(💬)로만 표시
                # → 사용자가 선택하기 전이므로 "채팅 나오기 전" 상태 유지
                st.rerun()
            else:
                resp = ai_response or "요청을 처리할 수 없습니다. 다시 시도해 주세요."
                # 스트리밍 표시: 분석 본문 → AI 응답 → 안내 문구
                with st.chat_message("assistant"):
                    st.caption(_page_tag(page_key))
                    if _s_body:
                        st.markdown(_s_body + "\n\n---\n")
                    st.write_stream(_stream_text(resp))
                    if _s_prompt:
                        st.markdown(f"\n\n---\n{_s_prompt}")
                _full = (_s_body + "\n\n---\n\n" if _s_body else "") + resp + (f"\n\n---\n{_s_prompt}" if _s_prompt else "")
                st.session_state[history_key].append(
                    {"role": "assistant", "content": _full, "page": page_key}
                )
                st.rerun()
        else:
            with st.spinner("AI가 분석 중..."):
                response = agent.chat(
                    context=context,
                    query=queued_query,
                    history=st.session_state[history_key][:-1],
                )
            # summary 분리 + 스트리밍: 분석 본문 → AI 응답 → 안내 문구
            _s_body, _s_prompt = _split_summary_prompt(
                page_content.summary if page_content else ""
            )
            with st.chat_message("assistant"):
                st.caption(_page_tag(page_key))
                if _s_body:
                    st.markdown(_s_body + "\n\n---\n")
                st.write_stream(_stream_text(response))
                if _s_prompt:
                    st.markdown(f"\n\n---\n{_s_prompt}")
            _full = (_s_body + "\n\n---\n\n" if _s_body else "") + response + (f"\n\n---\n{_s_prompt}" if _s_prompt else "")
            st.session_state[history_key].append(
                {"role": "assistant", "content": _full, "page": page_key}
            )
            st.rerun()
