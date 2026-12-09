# KOSPI Strategy Lab: 채팅형 전략 수립 · 백테스트 도구

> 영문 README가 최신입니다. 이 문서는 이전 버전 설명입니다.

KOSPI Strategy Lab은 KOSPI 주요 종목의 가격 데이터(OHLCV), 투자자 수급 데이터, 매크로 지표를 통합하여 분석하고 AI 기반의 인사이트를 제공하는 퀀트 분석 플랫폼입니다. 전략 수립부터 백테스트, 성과 비교까지 한 곳에서 수행할 수 있습니다.

## 🚀 주요 기능

- **🔍 마켓 스크리너**: 주요 종목의 실시간 및 과거 성과 데이터 요약
- **📉 주가 분석**: 기술적 지표(RSI, Bollinger Bands 등)와 투자자 수급을 결합한 상세 차트 분석
- **⚖️ 종목 비교**: 여러 종목의 수익률 및 변동성 동시 비교
- **📐 전략 수립**: 사용자가 직접 파라미터를 조정하며 커스텀 전략(Mean Reversion, Trend Following 등) 시뮬레이션
- **⚔️ 전략 비교 분석**: 다양한 전략과 시나리오에 대한 백테스트 결과 및 성과지표 비교
- **🌐 매크로 분석**: FRED, yfinance 등 외부 사이트의 매크로 데이터를 수집하고 AI를 통해 시장 환경 분석
- **🪐 AI 인사이트**: Google Gemini(Generative AI)를 활용한 전문적인 분석 리포트 및 채팅 인터페이스

## 🛠 기술 스택

- **Interface**: Streamlit
- **Data Analysis**: Pandas, Numpy, Scipy
- **Visualization**: Plotly
- **AI**: Google Generative AI (Gemini)
- **Data API**: Korea Investment & Securities (KIS) API, yfinance, FRED
- **Data Storage**: Parquet, JSON

## 📦 설치 및 환경 설정

### 1. 필수 요구 사양
- Python 3.9 이상

### 2. 의존성 설치
패키지 매니저를 사용하여 필요한 라이브러리를 설치합니다.
```bash
pip install streamlit pandas requests python-dotenv tqdm plotly pyarrow google-generativeai yfinance
```

### 3. 환경 변수 설정 (`.env`)
루트 디렉토리에 `.env` 파일을 생성하고 아래 내용을 입력합니다. ( `.env.example` 파일을 참고하세요. )

**한국투자증권(KIS) API 설정:**
- [KIS API Center](https://api_center.koreainvestment.com/)에서 앱 키와 시크릿 키를 발급받아야 합니다.

```env
# KIS API Credentials
KIS_APPKEY=your_app_key_here
KIS_SECRET=your_secret_key_here
KIS_CANO=your_account_number_here (종합계좌번호 8자리)
KIS_ACNT_PRDT_CD=01

# 모드 설정: 'real' (실전) 또는 'paper' (모의)
KIS_MODE=paper

# Google Gemini API Key
GOOGLE_API_KEY=your_google_api_key_here
```

## 🏁 실행 방법

### 1. 데이터 수집 (최초 1회 및 갱신 시)
분석에 필요한 투자자 수급 데이터 및 매크로 데이터를 먼저 수집해야 합니다. (또는 앱의 '설정' 탭에서도 수행 가능합니다.)

```bash
# 투자자 수급 데이터 수집
python -m src.data_pipeline.kis_collector

# 매크로 데이터 수집
python -m src.data_pipeline.macro_collector
```

### 2. 어플리케이션 실행
루트 디렉토리(`/analysis-tool`)에서 다음 명령어를 실행합니다.

```bash
# PYTHONPATH를 현재 디렉토리로 설정하여 실행 (권장)
export PYTHONPATH=$PYTHONPATH:.
streamlit run src/app.py
```
접속 주소: `http://localhost:8501`

## 📂 프로젝트 구조
- `src/`: 소스 코드 디렉토리
  - `app.py`: 메인 엔트리 포인트 (Streamlit)
  - `pages/`: 각 기능별 UI 페이지 로직
  - `data_pipeline/`: 데이터 수집 및 로드 (KIS API 연동 등)
  - `analysis/`: 전략 백테스트 및 지표 계산 엔진
  - `shared/`: 공통 상수, 유틸리티, 스타일
- `data/`: 수집된 데이터 및 설정 파일 저장소
- `reports/`: 생성된 분석 리포트 저장 위치
