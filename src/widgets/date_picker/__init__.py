"""
Date range picker widget.
Moved from src/ui/components.py.
"""

import streamlit as st


def sync_date_picker(source_key, target_key, state_key, min_date, max_date):
    val = st.session_state[source_key]
    if isinstance(val, tuple) and len(val) == 2:
        valid_val = (max(min_date, val[0]), min(max_date, val[1]))
        st.session_state[state_key] = valid_val
        st.session_state[target_key] = valid_val


@st.dialog("🗓️ 상세 기간 설정", width="medium")
def date_selection_dialog(min_date, max_date, global_state_key, picker_key, slider_key):
    st.markdown("#### :material/event_available: 기간 프리셋 선택")
    import datetime
    today = datetime.date.today()
    c1, c2, c3 = st.columns(3)

    def set_preset(days):
        new_start = max(min_date, today - datetime.timedelta(days=days))
        st.session_state[global_state_key] = (new_start, today)
        st.session_state[picker_key] = (new_start, today)
        st.session_state[slider_key] = (new_start, today)
        st.rerun()

    if c1.button("최근 1년", use_container_width=True): set_preset(365)
    if c2.button("최근 3년", use_container_width=True): set_preset(365 * 3)
    if c3.button("전체 기간", use_container_width=True):
        st.session_state[global_state_key] = (min_date, max_date)
        st.session_state[picker_key] = (min_date, max_date)
        st.session_state[slider_key] = (min_date, max_date)
        st.rerun()

    st.divider()
    st.markdown("#### :material/calendar_month: 날짜 직접 지정")

    st.date_input(
        "날짜 범위",
        value=st.session_state[global_state_key],
        min_value=min_date,
        max_value=max_date,
        key=picker_key,
        on_change=sync_date_picker,
        args=(picker_key, slider_key, global_state_key, min_date, max_date)
    )

    st.slider(
        "슬라이더로 조절",
        min_value=min_date,
        max_value=max_date,
        value=st.session_state[global_state_key],
        format="YYYY-MM-DD",
        key=slider_key,
        on_change=sync_date_picker,
        args=(slider_key, picker_key, global_state_key, min_date, max_date)
    )

    if st.button("설정 완료", type="primary", use_container_width=True):
        st.rerun()


def render_date_range_picker(min_date, max_date, key_prefix, default_days=250):
    """
    사이드바에 콤팩트한 날짜 표시 버튼을 렌더링하고, 클릭 시 상세 설정 팝업을 띄움
    """
    global_state_key = "global_shared_date_range"
    picker_key = f"{key_prefix}_picker_widget"
    slider_key = f"{key_prefix}_slider_widget"

    import datetime

    if global_state_key not in st.session_state:
        default_range = (max_date - datetime.timedelta(days=default_days), max_date)
        default_range = (max(min_date, default_range[0]), max_date)
        st.session_state[global_state_key] = default_range

    curr_range = st.session_state[global_state_key]

    start_str = curr_range[0].strftime('%Y-%m-%d')
    end_str = curr_range[1].strftime('%Y-%m-%d')

    st.sidebar.markdown("#### :material/calendar_today: 데이터 조회 기간")
    st.sidebar.info(f"{start_str} ~ {end_str}")
    if st.sidebar.button("기간 변경", icon=":material/calendar_today:", use_container_width=True):
        date_selection_dialog(min_date, max_date, global_state_key, picker_key, slider_key)

    return curr_range
