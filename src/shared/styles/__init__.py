"""
Python-based style system for Streamlit.
디자인 토큰(색상·폰트·간격) → 컴포넌트 스타일 → CSS 문자열 생성.
"""

from src.shared.styles.tokens import tokens
from src.shared.styles.components import component_styles
from src.shared.styles.responsive import responsive_styles


def build_css() -> str:
    """모든 스타일을 합쳐 <style> 태그 포함 CSS 문자열 반환."""
    parts = [component_styles(tokens), responsive_styles(tokens)]
    css = "\n".join(parts)
    return f"<style>\n{css}\n</style>"
