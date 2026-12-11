import google.generativeai as genai
import os
from dotenv import load_dotenv
load_dotenv()

class Agent:
    def __init__(self, name, role, api_key=None, model_name=None):
        self.name = name
        self.role = role
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
        
        # Default to a safe model if not provided
        if not model_name:
            model_name = "gemini-1.5-flash"
        
        # Ensure 'models/' prefix is present (required by the API for some identifiers)
        if not model_name.startswith("models/"):
            model_full_name = f"models/{model_name}"
        else:
            model_full_name = model_name

        if self.api_key:
            genai.configure(api_key=self.api_key)
            try:
                self.model = genai.GenerativeModel(model_full_name)
                # Test the model with a minimal check if possible, 
                # but we'll defer actual error catching to the analyze/chat calls.
            except Exception as e:
                print(f"Error initializing AI model {model_full_name}: {e}")
                self.model = None
        else:
            self.model = None

    def analyze(self, data_context):
        if not self.model:
            return f"[{self.name}] Mock analysis for {data_context.get('Symbol', 'Unknown')}."
            
        prompt = f"""
        당신은 {self.role} 전문가인 {self.name} 에이전트입니다.
        다음 데이터를 분석하여 해당 종목 또는 상황에 대한 의견과 근거를 제시하세요.
        데이터: {data_context}
        """
        response = self.model.generate_content(prompt)
        return response.text.strip()

    def chat(self, context, query, history=None):
        """
        문맥(context)과 사용자 질문(query)을 바탕으로 대화 형식의 응답 생성
        """
        if not self.model:
            return f"[{self.name}] AI 모드가 비활성화되어 있습니다. (API 키 확인 필요)"
            
        if history is None:
            history = []
            
        history_str = "\n".join([f"{msg['role']}: {msg['content']}" for msg in history[-5:]]) # 최근 5개 대화 유지
        
        prompt = f"""
        당신은 투자 전략 전문가 {self.name}입니다. 역할: {self.role}
        
        [현재 데이터 문맥]
        {context}
        
        [이전 대화 내역]
        {history_str}
        
        [사용자 질문]
        {query}
        
        사용자의 질문에 대해 현재 문맥과 이전 대화를 바탕으로 전문적이고 친절하게 답변해 주세요. 
        만약 데이터에 없는 내용이라면 아는 범위 내에서 논리적으로 추론하되, 데이터 기반임을 명시해 주세요.
        한국어로 답변해 주세요.
        """
        
        try:
            response = self.model.generate_content(prompt)
            return response.text.strip()
        except Exception as e:
            return f"AI 응답 생성 중 오류가 발생했습니다: {str(e)}"
