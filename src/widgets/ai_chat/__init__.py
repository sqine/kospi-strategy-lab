"""
AI chat / progress widgets.
Moved from src/ui/components.py.
"""

import streamlit as st


def render_data_collection_progress():
    """데이터 수집용 범용 프로그레스 바 컴포넌트"""
    progress_bar = st.progress(0)
    status_text = st.empty()

    def update_progress(current, total, name):
        percent = int((current / total) * 100) if total > 0 else 0
        progress_bar.progress(percent)
        if current < total:
            status_text.text(f"🚀 수집 중 ({current}/{total}): {name}...")
        else:
            status_text.empty()
            progress_bar.empty()

    return update_progress


def render_ai_message(role, content):
    """대화창 스타일의 AI 메시지 컴포넌트"""
    with st.chat_message(role, avatar="🪐" if role == "assistant" else "👤"):
        st.markdown(content)
