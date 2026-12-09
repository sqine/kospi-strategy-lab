"""
슬래시 명령 레지스트리.
각 페이지의 핵심 액션을 `/명령` 형태로 정의.
입력창에서 `/` 입력 시 자동완성 및 실행.
"""

from dataclasses import dataclass


@dataclass
class SlashCommand:
    command: str        # "/분석", "/비교" 등
    label: str          # 표시 이름
    description: str    # 설명
    page_key: str       # 소속 페이지
    action: str         # session_state에 설정할 액션 키
    icon: str = ""      # material icon 이름


# ── 페이지별 슬래시 명령 ──────────────────────────────────────────
SLASH_COMMANDS: dict[str, list[SlashCommand]] = {
    "analysis": [
        SlashCommand(
            "/분석", "분석 실행",
            "선택된 종목의 기술적 분석 차트 생성",
            "analysis", "run_analysis", "analytics",
        ),
    ],
    "comparison": [
        SlashCommand(
            "/비교", "비교 실행",
            "선택된 종목들의 비교 분석 실행",
            "comparison", "run_comparison", "compare_arrows",
        ),
    ],
    "strategy": [
        SlashCommand(
            "/백테스트", "백테스트 실행",
            "현재 전략으로 백테스트 실행",
            "strategy", "run_backtest", "rocket_launch",
        ),
        SlashCommand(
            "/저장", "전략 저장",
            "현재 전략을 저장",
            "strategy", "save_strategy", "save",
        ),
    ],
    "strat_comp": [
        SlashCommand(
            "/전략비교", "전략 비교 실행",
            "다중 시나리오 백테스트 실행",
            "strat_comp", "run_strat_comp", "assessment",
        ),
    ],
    "screener": [
        SlashCommand(
            "/갱신", "스냅샷 갱신",
            "주가 데이터 스냅샷 새로고침",
            "screener", "open_refresh_dialog", "refresh",
        ),
    ],
}

# ── 전 페이지 공통 명령 ────────────────────────────────────────────
GLOBAL_COMMANDS: list[SlashCommand] = [
    SlashCommand(
        "/초기화", "대화 초기화",
        "채팅 히스토리 초기화",
        "", "clear_chat", "delete",
    ),
]


def get_commands_for_page(page_key: str) -> list[SlashCommand]:
    """현재 페이지의 슬래시 명령 + 글로벌 명령 목록 반환."""
    return SLASH_COMMANDS.get(page_key, []) + GLOBAL_COMMANDS


def match_slash_command(text: str, page_key: str) -> SlashCommand | None:
    """입력 텍스트가 슬래시 명령이면 매칭된 명령 반환."""
    text = text.strip()
    for cmd in get_commands_for_page(page_key):
        if text == cmd.command or text.startswith(cmd.command + " "):
            return cmd
    return None
