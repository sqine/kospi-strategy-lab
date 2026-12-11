"""
Settings page.
Extracted from src/ui/dashboard.py: render_settings_page() + helpers.
"""

import streamlit as st
import os
import json
import importlib

from src.shared.constants.paths import CHART_SETTINGS_PATH, AI_CONFIG_PATH, MACRO_SETTINGS_PATH
from src.shared.constants.stocks import MAJOR_KOSPI_STOCKS
from src.shared.constants.indicators import INDICATOR_METADATA
from src.shared.utils.formatting import format_number, format_ratio
from src.data_pipeline.loader import load_indicator_config, save_indicator_config


def load_chart_settings():
    if os.path.exists(CHART_SETTINGS_PATH):
        try:
            with open(CHART_SETTINGS_PATH, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "log_scale": False,
        "remove_nan": True,
        "hide_empty_dates": True,
        "indicator_visibility": {},
        "active_investor_metrics": ["Net_Buy_Qty"],
        "price_format": {"unit": "원", "use_separator": True, "decimal_places": 0},
        "ratio_format": {"decimal_places": 2, "show_pct_symbol": True}
    }


def save_chart_settings():
    settings = {
        "log_scale": getattr(st.session_state, 'log_scale', False),
        "remove_nan": getattr(st.session_state, 'remove_nan', True),
        "hide_empty_dates": getattr(st.session_state, 'hide_empty_dates', True),
        "indicator_visibility": st.session_state.get('indicator_visibility', {}),
        "active_investor_metrics": st.session_state.get('active_investor_metrics', ["Net_Buy_Qty"]),
        "price_format": st.session_state.get('price_format', {"unit": "원", "use_separator": True, "decimal_places": 0}),
        "ratio_format": st.session_state.get('ratio_format', {"decimal_places": 2, "show_pct_symbol": True})
    }
    os.makedirs(os.path.dirname(CHART_SETTINGS_PATH), exist_ok=True)
    with open(CHART_SETTINGS_PATH, "w") as f:
        json.dump(settings, f, indent=4)


def load_ai_config():
    if os.path.exists(AI_CONFIG_PATH):
        try:
            with open(AI_CONFIG_PATH, "r") as f:
                return json.load(f)
        except Exception:
            return {"provider": "gemini", "model_name": "gemini-3.1-flash-lite-preview"}
    return {"provider": "gemini", "model_name": "gemini-3.1-flash-lite-preview"}


def save_ai_config(config):
    os.makedirs(os.path.dirname(AI_CONFIG_PATH), exist_ok=True)
    with open(AI_CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=4)


def load_macro_settings():
    if os.path.exists(MACRO_SETTINGS_PATH):
        with open(MACRO_SETTINGS_PATH, "r", encoding='utf-8') as f:
            return json.load(f)
    return {"active_indicators": [], "library": []}


def save_macro_settings(config):
    os.makedirs(os.path.dirname(MACRO_SETTINGS_PATH), exist_ok=True)
    with open(MACRO_SETTINGS_PATH, "w", encoding='utf-8') as f:
        json.dump(config, f, indent=4, ensure_ascii=False)


def render_settings_page():
    st.header("⚙️ Settings & Configuration")
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Chart Settings", "🛠️ Custom Indicators", "🌍 Macro Data Management", "🪐 AI Configuration"])

    with tab1:
        st.markdown("##### 🔘 차트 옵션")
        st.session_state.log_scale = st.toggle("로그 스케일 적용 (Y축)", value=st.session_state.log_scale)

        pf = st.session_state.get('price_format', {"unit": "원", "use_separator": True, "decimal_places": 0})
        new_sep = st.toggle("천 단위 구분기호 (,)", value=pf.get('use_separator', True))

        st.session_state.remove_nan = st.toggle("결측치(NaN) 자동 제거", value=getattr(st.session_state, 'remove_nan', True))
        st.session_state.hide_empty_dates = st.toggle("차트 빈 날짜(휴장일 등) 숨기기", value=getattr(st.session_state, 'hide_empty_dates', True))

        rf = st.session_state.get('ratio_format', {"decimal_places": 2, "show_pct_symbol": True})
        new_show_pct = st.toggle("비율값에 % 기호 표시 (RSI, 등락률 등)", value=rf.get('show_pct_symbol', True))

        st.divider()
        st.markdown("##### 🏷️ 가격/수량 표시 형식")
        col_unit, col_dec = st.columns(2)
        with col_unit:
            unit_options = ["원", "천원", "만원", "억원", "-"]
            unit_labels = {"원": "원 (기본)", "천원": "천원", "만원": "만원", "억원": "억원", "-": "단위 없음"}
            cur_unit = pf.get('unit', '원')
            unit_idx = unit_options.index(cur_unit) if cur_unit in unit_options else 0
            new_unit = st.selectbox("기본 단위", unit_options, index=unit_idx, format_func=lambda x: unit_labels[x])
        with col_dec:
            new_dec = st.number_input("소수점 자릿수", min_value=0, max_value=6, value=pf.get('decimal_places', 0), step=1)
        st.caption(f"미리보기: {format_number(75430000, unit_override=new_unit)}  ← 7,543만원 기준 샘플")

        st.markdown("##### 📐 비율/지수 표시 형식")
        new_ratio_dec = st.number_input("소수점 자릿수 (RSI, Stochastic, Bollinger %B 등)",
                                        min_value=0, max_value=6, value=rf.get('decimal_places', 2), step=1)
        st.caption(f"미리보기: {format_ratio(63.7, show_symbol_override=new_show_pct)}")

        st.session_state.price_format = {"unit": new_unit, "use_separator": new_sep, "decimal_places": int(new_dec)}
        st.session_state.ratio_format = {"decimal_places": int(new_ratio_dec), "show_pct_symbol": new_show_pct}
        save_chart_settings()

    with tab2:
        config = load_indicator_config()
        with st.expander("➕ 새 기술적 지표 추가", expanded=False):
            col1, col2, col3 = st.columns(3)
            categories = sorted(list(set(m['category'] for m in INDICATOR_METADATA.values())))
            selected_cat = col1.selectbox("카테고리", categories)

            type_options = [k for k, v in INDICATOR_METADATA.items() if v['category'] == selected_cat]
            new_type = col2.selectbox("지표 유형", type_options, format_func=lambda x: f"{INDICATOR_METADATA[x]['name']} ({x})")

            new_name = col1.text_input("지표 이름", value=INDICATOR_METADATA[new_type]['name'])
            new_period = col3.number_input("기간", min_value=1, value=20)

            if st.button("지표 저장") and new_name:
                new_id = f"{new_type.lower()}_{new_period}_{new_name.lower().replace(' ', '_')}"
                if not any(ind['id'] == new_id for ind in config):
                    config.append({
                        "id": new_id,
                        "name": new_name,
                        "type": new_type,
                        "period": int(new_period),
                        "category": selected_cat,
                        "color": "#000000"
                    })
                    save_indicator_config(config)
                    st.rerun()

        for i, ind in enumerate(config):
            c1, c2, c3, c4 = st.columns([4, 2, 2, 1])
            c1.write(f"**{ind['name']}**")
            if c4.button("삭제", key=f"del_{ind['id']}", use_container_width=True):
                config.pop(i)
                save_indicator_config(config)
                st.rerun()

    with tab3:
        st.subheader("매크로 데이터 관리")
        st.write("분석에 사용할 매크로 지표 및 지수를 관리합니다.")

        macro_config = load_macro_settings()

        with st.expander("➕ 라이브러리에서 매크로 지표 추가", expanded=True):
            lib_options = [f"{m['name']} ({m['symbol']})" for m in macro_config.get('library', [])]
            selected_lib = st.multiselect("추가할 지표 선택", lib_options)

            if st.button("선택된 지표 추가"):
                new_count = 0
                for opt in selected_lib:
                    symbol = opt.split('(')[-1].strip(')')
                    match = next((m for m in macro_config['library'] if m['symbol'] == symbol), None)
                    if match and not any(a['id'] == match['id'] for a in macro_config['active_indicators']):
                        macro_config['active_indicators'].append(match)
                        new_count += 1
                if new_count > 0:
                    save_macro_settings(macro_config)
                    st.success(f"{new_count}개의 지표가 활성화되었습니다.")
                    st.rerun()

        with st.expander("⚒️ 커스텀 지표 직접 추가 (yfinance/FRED)", expanded=False):
            c1, c2, c3, c4 = st.columns([2, 2, 2, 1])
            c_name = c1.text_input("이름 (Ex: US 2Y Yield)", key="c_macro_name")
            c_symbol = c2.text_input("심볼/코드 (Ex: DGS2)", key="c_macro_sym")
            c_source = c3.selectbox("데이터 소스", ["yfinance", "fred"], key="c_macro_src")

            if c4.button("추가", key="c_macro_add"):
                if c_name and c_symbol:
                    c_id = c_name.replace(" ", "_").replace("/", "_")
                    new_item = {"id": c_id, "name": c_name, "symbol": c_symbol, "source": c_source}
                    if not any(a['id'] == c_id for a in macro_config['active_indicators']):
                        macro_config['active_indicators'].append(new_item)
                        save_macro_settings(macro_config)
                        st.success(f"'{c_name}' 추가 완료")
                        st.rerun()
                    else:
                        st.error("이미 존재하는 ID입니다.")

        st.divider()
        st.subheader("현재 활성화된 매크로 지표")

        for i, ind in enumerate(macro_config['active_indicators']):
            c1, c2, c3, c4 = st.columns([3, 2, 2, 1])
            c1.write(f"**{ind['name']}**")
            c2.write(f"`{ind['symbol']}`")
            c3.write(ind['source'])
            if c4.button("삭제", key=f"del_macro_{ind['id']}"):
                macro_config['active_indicators'].pop(i)
                save_macro_settings(macro_config)
                st.rerun()

        st.divider()
        if st.button("수급(투자자) 데이터 동기화 (KIS API)", icon=":material/sync:", key="sync_investor_btn"):
            with st.spinner("수급 데이터 동기화 중..."):
                try:
                    import src.data_pipeline.investor_collector as investor_collector
                    importlib.reload(investor_collector)
                    for stock in MAJOR_KOSPI_STOCKS:
                        investor_collector.sync_investor_data(stock['Code'])
                    st.success("✅ 모든 종목의 수급 데이터 동기화가 완료되었습니다.")
                except Exception as e:
                    st.error(f"❌ 수급 데이터 동기화 중 오류 발생: {e}")

        st.divider()
        if st.button("전체 매크로 데이터 새로고침 (수집 실행)", icon=":material/refresh:", type="primary"):
            from src.widgets.ai_chat import render_data_collection_progress
            progress_callback = render_data_collection_progress()

            with st.spinner("데이터 수집 중..."):
                try:
                    import src.data_pipeline.macro_collector as macro_collector
                    importlib.reload(macro_collector)
                    failed_list = macro_collector.collect_macro_data(progress_callback=progress_callback)

                    if not failed_list:
                        st.success("✅ 모든 매크로 데이터 수집이 완료되었습니다.")
                    else:
                        st.warning(f"⚠️ 수집 완료 (일부 실패): {', '.join(failed_list)} 항목의 데이터를 불러오지 못했습니다.")
                except Exception as e:
                    st.error(f"❌ 수집 중 예상치 못한 오류 발생: {e}")

    with tab4:
        st.subheader("AI 모델")
        st.write("채팅 에이전트가 쓸 모델을 고릅니다. API 키는 .env에 넣습니다 "
                 "(GOOGLE_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY). 로컬 모델은 키가 필요 없습니다.")
        from src.agents.llm import PROVIDERS, provider_status

        ai_config = st.session_state.ai_config
        names = list(PROVIDERS)
        cur_provider = ai_config.get("provider", "gemini")
        provider = st.selectbox("제공자", names, index=names.index(cur_provider) if cur_provider in names else 0,
                                format_func=lambda p: PROVIDERS[p]["label"], key="ai_provider")
        meta = PROVIDERS[provider]
        models = list(meta["models"])
        cur_model = ai_config.get("model_name") if provider == cur_provider else meta["default_model"]
        if cur_model and cur_model not in models:
            models.append(cur_model)
        model = st.selectbox("모델", models, index=models.index(cur_model) if cur_model in models else 0, key="ai_model")
        custom = st.text_input("다른 모델 이름 (선택)", value="", key="ai_model_custom",
                               help="목록에 없는 모델을 쓰려면 정확한 이름을 입력하세요.")
        base_url = ""
        if provider in ("ollama", "openai"):
            base_url = st.text_input("서버 주소 (선택)", key="ai_base_url",
                                     value=ai_config.get("base_url", meta.get("base_url", "")) if provider == cur_provider
                                     else meta.get("base_url", ""),
                                     help="OpenAI 호환 서버(Ollama, LM Studio, vLLM 등)의 /v1 주소. OpenAI 본 서버는 비워 두세요.")
        st.caption(provider_status({"provider": provider, "base_url": base_url}))

        if st.button("AI 설정 저장"):
            new_cfg = {"provider": provider, "model_name": (custom.strip() or model)}
            if base_url:
                new_cfg["base_url"] = base_url.strip()
            st.session_state.ai_config = new_cfg
            save_ai_config(new_cfg)
            for k in [k for k in st.session_state.keys() if str(k).endswith("_agent")]:
                del st.session_state[k]      # agents are rebuilt with the new model
            st.success(f"저장했습니다: {PROVIDERS[provider]['label']} · {new_cfg['model_name']}")
