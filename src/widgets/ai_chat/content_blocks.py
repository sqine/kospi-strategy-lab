"""
ContentBlock / ContentPage — 채팅 메시지 안에 임베드할 콘텐츠 단위.

모든 data 필드는 JSON-serializable 해야 함:
  - Plotly figure → fig.to_dict()
  - DataFrame    → df.to_dict("records")
  - metrics      → [{"label": ..., "value": ..., "delta": ...}, ...]
  - markdown     → str
"""

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass
class ContentBlock:
    """채팅 메시지 안에 표시할 단일 콘텐츠 블록."""

    kind: Literal["plotly", "dataframe", "metrics", "markdown"]
    data: Any
    title: str = ""
    comment: str = ""  # AI가 붙이는 짧은 코멘트
    selectable: bool = False  # dataframe에서 행 선택 활성화
    collapsible: bool = False  # True이면 expander로 접을 수 있음
    expanded: bool = True  # collapsible일 때 기본 펼침 상태


@dataclass
class ContentPage:
    """한 페이지의 기본 콘텐츠 블록 모음."""

    blocks: list[ContentBlock] = field(default_factory=list)
    summary: str = ""  # 전체 요약 (마크다운)
