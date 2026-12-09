import google.generativeai as genai
import os
import pandas as pd
from datetime import datetime

class LLMFeatureGenerator:
    def __init__(self, api_key=None):
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
        if self.api_key:
            genai.configure(api_key=self.api_key)
            self.model = genai.GenerativeModel('gemini-1.5-flash')
        else:
            print("Warning: GOOGLE_API_KEY not found. Running in MOCK mode.")
            self.model = None

    def analyze_macro_event(self, date_range, event_description):
        """
        주요 거시 경제 이벤트를 분석하여 '충격 지수'(-10 ~ 10) 산출
        """
        if not self.model:
            return 5.0 # Mock value
            
        prompt = f"""
        당신은 금융 매크로 전문가입니다. 
        다음 날짜 범위와 이벤트에 대해 시장에 미치는 충격 지수를 -10(매우 부정적)에서 10(매우 긍정적) 사이로 점수화하세요.
        날짜: {date_range}
        이벤트: {event_description}
        반환 형식: 숫자만 반환하세요.
        """
        try:
            response = self.model.generate_content(prompt)
            return float(response.text.strip())
        except Exception as e:
            print(f"Error in macro analysis: {e}")
            return 0.0

    def analyze_fundamental_risk(self, stock_name, report_text):
        """
        사업보고서 텍스트를 분석하여 리스크 점수(1~10) 산출
        """
        if not self.model:
            return 3.0 # Mock value
            
        prompt = f"""
        당신은 기업 분석 전문가입니다. 
        '{stock_name}'의 사업보고서 요약 내용을 바탕으로 재무 건전성 및 리스크 점수를 1(매우 안정)에서 10(매우 위험) 사이로 산출하세요.
        내용: {report_text[:1000]}... (일부)
        반환 형식: 숫자만 반환하세요.
        """
        try:
            response = self.model.generate_content(prompt)
            return float(response.text.strip())
        except Exception as e:
            print(f"Error in fundamental analysis: {e}")
            return 5.0

def generate_sample_llm_features():
    """
    실제 데이터를 기반으로 하거나 샘플 매크로 지수를 생성하여 데이터셋에 병합
    """
    generator = LLMFeatureGenerator()
    
    # 샘플 매크로 데이터 (최근 주요 이벤트)
    macro_events = [
        {'Date': '2025-11-05', 'Event': '미국 대선 결과 발표', 'Impact': generator.analyze_macro_event('2025-11', 'US Election')},
        {'Date': '2026-02-01', 'Event': '연준 금리 동결 및 매파적 발언', 'Impact': generator.analyze_macro_event('2026-02', 'Fed Rate Freeze')},
    ]
    df_macro = pd.DataFrame(macro_events)
    df_macro['Date'] = pd.to_datetime(df_macro['Date'])
    
    output_dir = 'data/features'
    os.makedirs(output_dir, exist_ok=True)
    df_macro.to_parquet(f"{output_dir}/macro_impact.parquet")
    print("LLM Macro features saved.")

if __name__ == "__main__":
    generate_sample_llm_features()
