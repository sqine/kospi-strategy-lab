"""
Component-level CSS rules.
토큰 값을 받아 Streamlit 위젯별 스타일 CSS를 생성.
"""


def component_styles(t) -> str:
    """토큰 t를 이용해 컴포넌트 CSS 반환."""
    return f"""
/* ═══ Layout ═══════════════════════════════════════════════════ */
.main {{
    background-color: {t.color.bg_main};
}}

/* ═══ Sidebar ══════════════════════════════════════════════════ */
[data-testid="stSidebar"] {{
    background-color: {t.color.bg_sidebar};
    border-right: 1px solid {t.color.border};
}}
[data-testid="stSidebar"][aria-expanded="true"] {{
    background-color: {t.color.bg_sidebar};
    border-right: 1px solid {t.color.border};
    min-width: {t.sidebar.width} !important;
    max-width: {t.sidebar.width} !important;
    resize: none !important;
}}
/* 사이드바 헤더 (로고 + 접기 버튼) 상단 고정 */
[data-testid="stSidebarHeader"] {{
    position: sticky !important;
    top: 0;
    z-index: 999;
    background-color: {t.color.bg_sidebar};
    border-bottom: 1px solid {t.color.border};
    padding: 0.5rem 1rem !important;
    display: flex !important;
    align-items: center !important;
}}
[data-testid="stSidebarCollapseButton"] {{
    opacity: 1 !important;
    visibility: visible !important;
}}
[data-testid="stSidebar"][aria-expanded="false"] {{
    min-width: 0 !important;
    max-width: 0 !important;
    overflow: hidden;
}}
[data-testid="stSidebar"][aria-expanded="false"] [data-testid="stLogo"] {{
    display: none !important;
}}
[data-testid="stSidebar"][aria-expanded="false"] [data-testid="stSidebarHeader"] {{
    padding: 0 !important;
    min-height: 0 !important;
    height: 0 !important;
    border: none !important;
    overflow: hidden !important;
}}

/* ═══ Metric cards ═════════════════════════════════════════════ */
.stMetric {{
    background-color: {t.color.bg_card};
    padding: {t.spacing.md};
    border-radius: {t.radius.lg};
    border: 1px solid {t.color.border};
}}

/* ═══ Chat text input → search (native clear X button) ═══════ */
div[data-testid="stTextInput"] input[aria-label="chat_input"] {{
    -webkit-appearance: searchfield;
    appearance: searchfield;
}}
div[data-testid="stTextInput"] input[aria-label="chat_input"]::-webkit-search-cancel-button {{
    -webkit-appearance: searchfield-cancel-button;
    appearance: auto;
    cursor: pointer;
}}

/* ═══ Chat input bar — fixed at bottom ════════════════════════ */
/* CSS 변수: 사이드바 상태에 따라 오프셋 변경 */
:root {{
    --sidebar-offset: {t.sidebar.width};
}}
:root:has([data-testid="stSidebar"][aria-expanded="false"]) {{
    --sidebar-offset: 0px;
}}
/* 입력 행: 화면 하단 고정 (사이드바 오른쪽부터) */
[data-testid="stHorizontalBlock"]:has(input[aria-label="chat_input"]) {{
    position: fixed !important;
    bottom: 0;
    left: var(--sidebar-offset);
    right: 0;
    width: calc(100vw - var(--sidebar-offset)) !important;
    max-width: none !important;
    z-index: 100;
    background-color: {t.color.bg_main};
    padding: 0.5rem 2rem 0.75rem 2rem;
}}
/* 하단 고정 입력 행이 본문 콘텐츠를 가리지 않도록 여백 확보 */
.main .block-container {{
    padding-bottom: 80px !important;
}}
/* ═══ 채팅 컨테이너: 본문 전체 채움 ═══════════════════════════ */
/* 채팅 메시지를 포함하는 컨테이너는 스크롤 가능하되 높이 제한 없음 */
[data-testid="stVerticalBlockBorderWrapper"]:has([data-testid="stChatMessage"]) {{
    max-height: none !important;
    height: auto !important;
    overflow: visible !important;
    border: none !important;
}}

/* ═══ tips/명령어/warn 버튼 스타일은 section.py에서 직접 주입 ═══ */

/* ═══ Buttons ══════════════════════════════════════════════════ */
.stButton > button {{
    border-radius: {t.radius.md};
    font-weight: {t.font.weight};
    transition: {t.transition.default};
    white-space: nowrap;
    word-break: keep-all;
    overflow: hidden;
    text-overflow: ellipsis;
}}

/* ═══ Multiselect tags ═════════════════════════════════════════ */
span[data-baseweb="tag"] {{
    background-color: {t.color.primary_light} !important;
    color: {t.color.primary_text} !important;
    border: 1px solid {t.color.primary_mid} !important;
}}
span[data-baseweb="tag"]:hover {{
    background-color: {t.color.primary_hover} !important;
}}
span[data-baseweb="tag"] [data-baseweb="tag-action"] {{
    color: {t.color.primary_text} !important;
}}
"""
