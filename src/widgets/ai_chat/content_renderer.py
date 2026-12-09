"""
ContentBlock 렌더러.
채팅 메시지 안에서 ContentBlock 리스트를 표시.
  - 1개: 직접 렌더
  - 2~4개: st.tabs
  - 5개+: 이전/다음 캐러셀

dataframe 블록에 selectable=True 시 행 선택 + 관심 목록 추가 기능 제공.
"""

import streamlit as st
import pandas as pd

try:
    import plotly.graph_objects as go
except ImportError:
    go = None

from src.widgets.ai_chat.content_blocks import ContentBlock


def render_content_blocks(blocks: list[ContentBlock], key_prefix: str = "cb"):
    """ContentBlock 리스트를 적절한 방식으로 렌더링."""
    if not blocks:
        return

    n = len(blocks)
    if n == 1:
        _render_block(blocks[0], f"{key_prefix}_0")
    elif n <= 4:
        tab_titles = [b.title or f"항목 {i + 1}" for i, b in enumerate(blocks)]
        tabs = st.tabs(tab_titles)
        for i, (tab, block) in enumerate(zip(tabs, blocks)):
            with tab:
                _render_block(block, f"{key_prefix}_{i}")
    else:
        _render_carousel(blocks, key_prefix)


def _render_carousel(blocks: list[ContentBlock], key_prefix: str):
    """5개 이상 블록을 이전/다음 캐러셀로 표시."""
    n = len(blocks)
    step_key = f"{key_prefix}_carousel_step"
    if step_key not in st.session_state:
        st.session_state[step_key] = 0

    current = st.session_state[step_key]
    current = max(0, min(current, n - 1))

    block = blocks[current]

    # 네비게이션
    col_prev, col_title, col_next = st.columns([1, 4, 1])
    with col_prev:
        if st.button("◀", disabled=(current == 0), key=f"{key_prefix}_prev"):
            st.session_state[step_key] = current - 1
            st.rerun()
    with col_title:
        title = block.title or f"항목 {current + 1}"
        st.markdown(f"**{title}** ({current + 1}/{n})")
    with col_next:
        if st.button("▶", disabled=(current >= n - 1), key=f"{key_prefix}_next"):
            st.session_state[step_key] = current + 1
            st.rerun()

    _render_block(block, f"{key_prefix}_{current}")


def _render_block(block: ContentBlock, block_key: str = ""):
    """단일 ContentBlock 렌더링."""
    if block.collapsible:
        title = block.title or ("📊 차트" if block.kind == "plotly" else "📋 데이터")
        with st.expander(title, expanded=block.expanded):
            if block.comment:
                st.caption(f"💬 {block.comment}")
            _render_block_content(block, block_key)
        return

    if block.comment:
        st.caption(f"💬 {block.comment}")
    _render_block_content(block, block_key)


def _render_block_content(block: ContentBlock, block_key: str = ""):
    """블록 콘텐츠 실제 렌더링."""
    if block.kind == "plotly":
        if go is not None:
            fig = go.Figure(block.data)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Plotly가 설치되지 않아 차트를 표시할 수 없습니다.")

    elif block.kind == "dataframe":
        df = pd.DataFrame(block.data)
        if block.selectable and not df.empty:
            _render_selectable_dataframe(df, block_key)
        else:
            st.dataframe(df, use_container_width=True, hide_index=True)

    elif block.kind == "metrics":
        # data = [{"label": ..., "value": ..., "delta": ...}, ...]
        metrics = block.data if isinstance(block.data, list) else []
        if metrics:
            cols = st.columns(min(len(metrics), 4))
            for i, m in enumerate(metrics):
                with cols[i % len(cols)]:
                    st.metric(
                        label=m.get("label", ""),
                        value=m.get("value", ""),
                        delta=m.get("delta"),
                    )

    elif block.kind == "markdown":
        st.markdown(block.data)


def _render_selectable_dataframe(df: pd.DataFrame, block_key: str):
    """행 선택이 가능한 dataframe 렌더링 + 관심 목록 추가 버튼."""
    sel_key = f"sel_{block_key}"

    event = st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        on_select="rerun",
        selection_mode="multi-row",
        key=sel_key,
    )

    # 선택된 행 처리
    selected_rows = event.selection.rows if event and event.selection else []

    if selected_rows:
        selected_df = df.iloc[selected_rows]

        # Code/Name 컬럼 확인
        has_code = "Code" in selected_df.columns
        has_name = "Name" in selected_df.columns

        if has_code and has_name:
            st.caption(f"✅ {len(selected_rows)}개 종목 선택됨")

            # 관심 목록 선택 + 추가 버튼
            from src.pages.screener.ui import _load_watchlists, _save_watchlists

            watchlists = _load_watchlists()
            wl_names = list(watchlists.keys())

            col_wl, col_new, col_btn = st.columns([3, 3, 2])

            with col_wl:
                if wl_names:
                    target_wl = st.selectbox(
                        "관심 목록",
                        wl_names,
                        key=f"{block_key}_wl_target",
                        label_visibility="collapsed",
                        placeholder="기존 목록 선택...",
                    )
                else:
                    target_wl = None
                    st.caption("저장된 목록 없음")

            with col_new:
                new_wl_name = st.text_input(
                    "새 목록",
                    placeholder="새 목록 이름 입력",
                    key=f"{block_key}_wl_new_name",
                    label_visibility="collapsed",
                )

            with col_btn:
                final_wl = new_wl_name.strip() if new_wl_name.strip() else target_wl
                if st.button(
                    "⭐ 추가",
                    key=f"{block_key}_wl_add_btn",
                    type="primary",
                    use_container_width=True,
                    disabled=not final_wl,
                ):
                    stocks_to_add = selected_df[["Code", "Name"]].to_dict("records")
                    _add_stocks_to_watchlist(final_wl, stocks_to_add, watchlists)
                    st.success(
                        f"'{final_wl}'에 {len(stocks_to_add)}개 종목 추가 완료!"
                    )


def _add_stocks_to_watchlist(wl_name: str, stocks: list[dict], watchlists: dict):
    """관심 목록에 종목 추가 (중복 제거)."""
    from src.pages.screener.ui import _save_watchlists

    existing = watchlists.get(wl_name, [])
    existing_codes = {s["Code"] for s in existing}

    for s in stocks:
        if s["Code"] not in existing_codes:
            existing.append({"Code": s["Code"], "Name": s["Name"]})
            existing_codes.add(s["Code"])

    watchlists[wl_name] = existing
    _save_watchlists(watchlists)
