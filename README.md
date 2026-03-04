# 🏭 AI 공정 트러블슈팅 Co-Pilot

> **반도체/디스플레이 공정 엔지니어를 위한 AI 지식 시스템**
> LangChain · LangGraph · RAG · FastAPI · Streamlit 기반 실시간 스트리밍 AI 에이전트

---

## 목차

1. [서비스 개요](#1-서비스-개요)
2. [이해관계자 분석](#2-이해관계자-분석)
3. [시스템 아키텍처](#3-시스템-아키텍처)
4. [기술 구현 상세](#4-기술-구현-상세)
5. [지식베이스(Knowledge Base)](#5-지식베이스knowledge-base)
6. [구현 기능](#6-구현-기능)
7. [프로젝트 구조](#7-프로젝트-구조)
8. [실행 방법](#8-실행-방법)
9. [API 명세](#9-api-명세)
10. [데모 시나리오](#10-데모-시나리오)

---

## 1. 서비스 개요

### 한 줄 소개

공정 엔지니어가 Defect 발생 시 **원인 분석 → 문서 검색 → 과거 사례 조회 → 대응 방법 도출** 까지 몇 시간 걸리던 과정을 AI 대화 한 번으로 해결해주는 서비스.

### 배경: 현장의 3가지 구조적 문제

```
문제 1. 대응 시간 과다
  Defect 발생
      ↓
  원인 추정 (경험에 의존)
      ↓
  문서 찾기 (여러 폴더/시스템 탐색)
      ↓
  과거 사례 조회 (개인 기억 또는 메신저 문의)
      ↓
  대응 방법 결정
  ⏱ 몇 시간 ~ 며칠 소요

문제 2. 암묵지(Tacit Knowledge) 의존
  시니어 엔지니어의 개인 경험 = 조직의 핵심 자산
  → 퇴직/이직 시 지식 유실
  → 신입이 같은 실수 반복

문제 3. 문서 산재
  장비 매뉴얼 / 공정 문서 / Trouble Report / Slack / Email
  → 일원화된 검색 불가
  → "그 문서 어디 있더라?" 반복
```

### 해결 방향: AX (AI Transformation)

```
Engineer Know-how  →  AI Knowledge System
Tacit Knowledge    →  Searchable & Queryable
문서 산재           →  통합 RAG 검색
```

---

## 2. 이해관계자 분석

### 이해관계자 맵

```
       ┌─────────────────────────────────────────────┐
       │          AI 공정 트러블슈팅 Co-Pilot          │
       └──────────────┬──────────────────────────────┘
                      │
        ┌─────────────┼──────────────┐
        ▼             ▼              ▼
  공정 엔지니어    생산 관리자       회사/조직
```

### 이해관계자별 Pain Point & Value

| 이해관계자 | Pain Point | 기대 가치 |
|:----------|:-----------|:---------|
| **공정 엔지니어** | - Defect 원인 찾는 데 시간이 너무 많이 걸림<br>- 문서가 어디 있는지 몰라서 검색에 시간 낭비<br>- 시니어에게 물어보기 눈치 보임<br>- 야간/주말 근무 시 혼자 판단해야 함 | - 수초~수분 내 원인 후보 및 조치 방법 확인<br>- 24시간 언제든 질문 가능<br>- 출처 명시된 근거 기반 답변 |
| **신입 엔지니어** | - 공정 전반 지식 부족<br>- 기초 질문 반복에 대한 심리적 부담<br>- On-boarding 기간이 길고 비효율적 | - 기초~심화 공정 지식을 대화로 학습<br>- 실제 사례(TR)를 통한 실전 감각 습득 |
| **생산 관리자** | - 라인 멈추면 바로 수율·납기 손실 발생<br>- MTTR(Mean Time To Repair)이 너무 길어 KPI 악화 | - MTTR 단축으로 라인 가동률 향상<br>- 일관된 대응으로 재발률 감소 |
| **회사/조직** | - 지식이 개인에게 의존 (Bus Factor 1)<br>- 반복되는 같은 Defect에 시간·비용 낭비<br>- 신규 엔지니어 교육 비용 과다 | - 조직 지식의 시스템화<br>- Defect 재발 방지 및 비용 절감<br>- 엔지니어 교육 효율화 |

---

## 3. 시스템 아키텍처

### 전체 흐름

```
┌─────────────────────────────────────────────────────────────┐
│                    Streamlit Frontend                        │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ 채팅 인터페이스 + 실시간 스트리밍 + 도구 상태 표시     │   │
│  └───────────────────────┬─────────────────────────────┘   │
└──────────────────────────┼──────────────────────────────────┘
                           │  POST /chat/stream (SSE)
┌──────────────────────────┼──────────────────────────────────┐
│                   FastAPI Backend                            │
│  ┌────────────────────────────────────────────────────┐    │
│  │              LangGraph StateGraph                   │    │
│  │                                                     │    │
│  │  START → [model node] → tools_condition             │    │
│  │                ↓ (tool 호출 필요)                    │    │
│  │          [tools node]                               │    │
│  │                ↓                                    │    │
│  │          [model node] → END                         │    │
│  │                                                     │    │
│  │  MemorySaver (thread_id별 대화 상태 체크포인팅)       │    │
│  └────────────────────┬───────────────────────────────┘    │
│                       │  Tool 실행                           │
│  ┌────────────────────▼───────────────────────────────┐    │
│  │                 RAG Pipeline                         │    │
│  │                                                     │    │
│  │  query → OpenAIEmbeddings → ChromaDB (Vector DB)    │    │
│  │       → top-k=5 Similarity Search → Document 반환   │    │
│  └────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────┘
                           │
              ┌────────────┴────────────┐
              │     Knowledge Base       │
              │  (backend/docs/*.txt)    │
              └──────────────────────────┘
```

### LangGraph 워크플로우

```
User 질문
    ↓
[model node]  ← SystemMessage(Co-Pilot 역할) + 대화 히스토리
    ↓ tool_calls 있음?
    ├── YES → [tools node] → RAG 검색 실행
    │              ↓ ToolMessage 반환
    │         [model node] → 최종 답변 생성
    │
    └── NO  → 최종 답변 생성 → END
```

### SSE 스트리밍 이벤트 흐름

```
Frontend                          Backend (LangGraph)
   │                                      │
   │── POST /chat/stream ────────────────>│
   │                                      │ stream_mode=["messages","updates"]
   │<── data: tool_start ─────────────────│ (도구 호출 감지)
   │<── data: tool_end ───────────────────│ (도구 완료 감지)
   │<── data: text chunk ─────────────────│ (텍스트 토큰 스트리밍)
   │<── data: text chunk ─────────────────│
   │       ...                            │
   │<── data: [DONE] ─────────────────────│
```

---

## 4. 기술 구현 상세

### 4.1 RAG Pipeline (`backend/app/rag.py`)

강의 자료의 RAG Pipeline 개념을 전 단계 적용.

```
[오프라인 인덱싱]
docs/*.txt 파일 로드
    ↓
RecursiveCharacterTextSplitter
  chunk_size=600, chunk_overlap=100
  (단락 → 문장 → 단어 순서로 자연스러운 분할)
    ↓
OpenAIEmbeddings (text-embedding-3-small)
  각 청크 → 1536차원 벡터
    ↓
ChromaDB PersistentClient
  collection_name = f"process_docs_{docs_fingerprint}"
  (파일 변경 시 자동 재색인)
    ↓
Retriever (top-k=5)

[온라인 검색]
사용자 질문 → 동일 임베딩 모델 → 코사인 유사도 검색 → 상위 5개 청크 반환
```

**핵심 설계 결정:**
- `langchain_chroma` 패키지 사용 (community 버전 deprecated 대응)
- docs 폴더의 파일명+크기 MD5 해시 → 컬렉션 명에 포함 → 파일 변경 시 자동 재생성
- 메타데이터에 `{"source": "파일명"}` 저장 → 답변에 출처 명시 가능
- `@lru_cache(maxsize=1)` 로 프로세스 내 단일 인스턴스 유지

### 4.2 LangChain Tools (`backend/app/tools.py`)

강의 자료의 Tool 개념: `@tool` 데코레이터로 LangChain Tool 정의. LLM이 docstring을 읽고 언제 어떤 도구를 쓸지 스스로 판단.

| Tool 이름 | 역할 | 검색 컨텍스트 |
|:---------|:----|:------------|
| `search_defect_cases` | 과거 Defect Trouble Report 검색 | "defect 사례 trouble report {query}" |
| `search_equipment_manual` | 장비 매뉴얼 및 부품 정보 검색 | "장비 매뉴얼 equipment {query}" |
| `recommend_process_params` | 공정 파라미터 기준값 및 조정 방안 | "파라미터 기준값 조정 {query}" |
| `search_process_guide` | 공정 가이드, PM 절차, 트러블슈팅 흐름 | "{query}" (범용) |

**도구 설계 원칙:**
- docstring에 "언제 이 도구를 사용해야 하는지" 상세 기술 → LLM의 Tool Selection 정확도 향상
- 각 도구가 `retriever.invoke()` (LCEL 방식)를 통해 RAG 실행
- 검색 결과에 출처 파일명 포함하여 LLM이 답변에 출처를 인용할 수 있도록 함

### 4.3 LangGraph Agent (`backend/app/graph.py`)

강의 자료의 LangGraph Workflow 구조를 구현.

```python
# StateGraph 구성
builder = StateGraph(ChatState)      # MessagesState 기반 상태
builder.add_node("model", call_model)   # LLM 호출 노드
builder.add_node("tools", tool_node)    # ToolNode (자동 도구 실행)

builder.add_edge(START, "model")
builder.add_conditional_edges("model", tools_condition)  # 자동 라우팅
builder.add_edge("tools", "model")                       # 도구 실행 후 모델로 복귀

memory = MemorySaver()
graph = builder.compile(checkpointer=memory)  # 멀티턴 대화 유지
```

**핵심 설계 결정:**

| 항목 | 결정 | 이유 |
|:----|:----|:----|
| **MessagesState** | `MessagesState` 상속 | messages 리스트 자동 append 관리 |
| **SystemMessage 주입** | `call_model` 내에서 동적 prepend | 상태에 저장하지 않고 LLM 호출 시에만 주입 → 상태 오염 방지 |
| **MemorySaver** | `thread_id`별 체크포인팅 | 멀티턴 대화 맥락 유지 |
| **tools_condition** | LangGraph 내장 사용 | AIMessage의 `tool_calls` 유무로 자동 라우팅 |
| **temperature=0.3** | 낮은 창의성 | 공정 정보는 정확성 우선 |
| **streaming=True** | LLM 스트리밍 활성화 | 실시간 토큰 출력 지원 |

### 4.4 FastAPI 백엔드 (`backend/main.py`)

```
GET  /health        - 서버 상태 확인 (Docker healthcheck 연동)
POST /chat          - 동기 응답 (graph.invoke)
POST /chat/stream   - SSE 스트리밍 (graph.stream)
```

**스트리밍 구현 핵심:**

```python
# stream_mode를 리스트로 지정 → 복수 모드 동시 사용
for event_mode, event_data in graph.stream(
    input, config,
    stream_mode=["messages", "updates"]
):
    if event_mode == "messages":
        chunk, metadata = event_data
        # AIMessageChunk.content → 텍스트 청크 emit
        # AIMessageChunk.tool_call_chunks → tool_start 이벤트 emit

    elif event_mode == "updates":
        # "tools" 노드 완료 감지 → tool_end 이벤트 emit
```

### 4.5 Streamlit 프론트엔드 (`frontend/streamlit_app.py`)

**SSE 스트리밍 소비 패턴:**

```python
with requests.post(BACKEND_URL + "/chat/stream", json=payload, stream=True) as resp:
    for line in resp.iter_lines():
        event = json.loads(line[6:])       # "data: " 파싱

        if event["type"] == "tool_start":
            tool_status.info("🔍 {도구명} 실행 중...")   # 실시간 상태 표시
        elif event["type"] == "tool_end":
            tool_status.success("✅ 검색 완료")
        elif event["type"] == "text":
            full_response += event["content"]
            response_placeholder.markdown(full_response + "▌")  # 커서 효과
```

---

## 5. 지식베이스(Knowledge Base)

`backend/docs/` 폴더의 5개 파일 → 총 **64개 청크** 로 색인

| 파일명 | 내용 | 청크 수 |
|:------|:----|:------:|
| `cvd_process_guide.txt` | CVD 공정 개요, 파라미터, Particle Defect 원인 5가지, 트러블슈팅 절차, PM 가이드 | 9 |
| `etching_process_guide.txt` | Etching 공정 개요, CD 정의, CD Variation 원인 6가지, 트러블슈팅 절차, 파라미터 | 11 |
| `equipment_manuals.txt` | PECVD-A, ICP Etcher-C, LPCVD-B 3개 장비의 구성 부품, 교체 기준, 트러블슈팅 가이드, PM 체크리스트 | 12 |
| `defect_case_history.txt` | 실제 발생 TR 6건 (CVD particle×3, Etching CD variation×3): 증상, 원인 분석, 조치, 재발 방지 | 12 |
| `process_parameters.txt` | PECVD SiN, Poly-Si Etching, SiO2 HDP-CVD, Contact Etching 4개 공정의 기준 파라미터 테이블 및 파라미터 조정 효과 | 20 |

---

## 6. 구현 기능

### 6.1 공정 Defect 원인 분석

- CVD, Etching 공정에서 발생하는 Defect(Particle, CD Variation, CD Bias 등)의 원인 후보를 우선순위 번호로 정리
- 과거 Trouble Report를 기반으로 유사 사례 매핑
- 증상 패턴(Particle Map 분석: Center/Edge/Random 분포 등) 기반 진단 가이드

### 6.2 장비 매뉴얼 검색

- PECVD-A, ICP Etcher-C, LPCVD-B 등 장비별 주요 부품 정보
- 부품(Showerhead, ESC, RF Matcher, MFC, Focus Ring 등) 교체 기준 및 절차
- PM(Preventive Maintenance) 체크리스트 제공

### 6.3 공정 파라미터 추천

- PECVD SiN, Poly-Si Gate Etching 등 공정별 기준 파라미터 테이블 조회
- 공정 결과(두께, 굴절률, CD Bias, CDU 등)가 기준을 벗어났을 때 조정 방향 제시
- 파라미터 변화에 따른 공정 결과 영향 분석 (증가/감소 시 영향 행렬)

### 6.4 멀티턴 대화

- `MemorySaver` + `thread_id` 기반으로 대화 맥락 유지
- 이전 질문을 기억하고 추가 질문 처리 가능
- "새 세션 시작" 버튼으로 새 `thread_id` 발급 → 독립적인 대화 시작

### 6.5 실시간 스트리밍 UI

- 도구 실행 시작 → `🔍 장비 매뉴얼 검색 실행 중...` 상태 표시
- 도구 실행 완료 → `✅ 문서 검색 완료 (N개 도구 사용)` 표시
- 텍스트 토큰 실시간 출력 (커서 `▌` 효과)
- 응답 완료 후 사용된 도구 배지 표시

### 6.6 예시 질문 빠른 입력

사이드바에 8개 카테고리별 예시 질문 원클릭 입력:
- 🔴 긴급: CVD particle defect, Etching CD variation
- 🟡 중요: PECVD seasoning, ESC 교체 기준
- 🟢 일반: 파라미터 조정, RF matcher 점검
- 🔵 참고: MFC 교정, 과거 사례 조회

---

## 7. 프로젝트 구조

```
langgraph-rag-service/
│
├── .env                          # 환경변수 (OPENAI_API_KEY 등)
├── docker-compose.yml            # 컨테이너 오케스트레이션
│
├── backend/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── main.py                   # FastAPI 엔트리포인트
│   │                             #   GET  /health
│   │                             #   POST /chat
│   │                             #   POST /chat/stream (SSE)
│   │
│   ├── app/
│   │   ├── config.py             # 환경변수 로드
│   │   ├── rag.py                # Document Loader + Text Splitter
│   │   │                         # + Embedding + ChromaDB + Retriever
│   │   ├── tools.py              # 4개 LangChain Tool
│   │   │                         #   search_defect_cases
│   │   │                         #   search_equipment_manual
│   │   │                         #   recommend_process_params
│   │   │                         #   search_process_guide
│   │   └── graph.py              # LangGraph StateGraph
│   │                             # + MemorySaver + SystemPrompt
│   │
│   ├── docs/                     # 지식베이스 (Knowledge Base)
│   │   ├── cvd_process_guide.txt
│   │   ├── etching_process_guide.txt
│   │   ├── equipment_manuals.txt
│   │   ├── defect_case_history.txt
│   │   └── process_parameters.txt
│   │
│   └── chroma_db/                # ChromaDB 영구 저장소 (자동 생성)
│
├── frontend/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── .env                      # BACKEND_URL
│   └── streamlit_app.py          # Streamlit UI
│
└── refer/
    ├── prompt.md                 # 서비스 기획 원본
    └── KDT 생성형AI_3.생성형AI 서비스 개발의 이해_2603.pdf
```

---

## 8. 실행 방법

### 사전 요구사항

- Docker Desktop 설치
- OpenAI API Key

### 환경변수 설정

프로젝트 루트의 `.env` 파일:

```env
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
```

### Docker Compose로 실행 (권장)

```bash
cd langgraph-rag-service

# 빌드 및 실행
docker-compose up --build

# 백그라운드 실행
docker-compose up -d --build

# 종료
docker-compose down
```

브라우저에서 `http://localhost:8501` 접속.

> **참고**: 첫 실행 시 docs 폴더의 문서를 임베딩하는 시간(수 초~수십 초)이 소요됩니다.
> 백엔드 헬스체크 통과 후 프론트엔드가 자동으로 시작됩니다.

### 로컬 직접 실행 (개발용)

```bash
# 백엔드
cd backend
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000 --reload

# 프론트엔드 (별도 터미널)
cd frontend
pip install -r requirements.txt
BACKEND_URL=http://localhost:8000 streamlit run streamlit_app.py --server.port 8501
```

### 지식베이스 문서 추가/수정

`backend/docs/` 폴더에 `.txt` 파일을 추가하면 서버 재시작 시 자동으로 재색인됩니다.
파일 내용이 변경되면 docs fingerprint가 바뀌어 새 ChromaDB 컬렉션이 생성됩니다.

---

## 9. API 명세

### `GET /health`

서버 상태 확인. Docker healthcheck에서 사용.

**Response:**
```json
{ "status": "ok", "service": "AI 공정 트러블슈팅 Co-Pilot" }
```

---

### `POST /chat`

동기 방식으로 전체 응답을 한 번에 반환.

**Request:**
```json
{
  "thread_id": "uuid-형식-세션-ID",
  "user_input": "CVD 공정에서 particle defect 원인이 뭐야?"
}
```

**Response:**
```json
{
  "reply": "## CVD 공정 Particle Defect 원인\n\n1. **Chamber Contamination**..."
}
```

---

### `POST /chat/stream`

SSE(Server-Sent Events) 방식 실시간 스트리밍.

**Request:** `/chat`과 동일

**Response:** `text/event-stream`

```
data: {"type": "tool_start", "name": "search_defect_cases"}

data: {"type": "tool_end"}

data: {"type": "text", "content": "## CVD 공정 Particle"}

data: {"type": "text", "content": " Defect 원인\n\n"}

data: {"type": "text", "content": "1. **Chamber Contamination**..."}

...

data: [DONE]
```

**이벤트 타입:**

| type | 필드 | 설명 |
|:-----|:----|:----|
| `tool_start` | `name`: 도구명 | 도구 실행 시작 |
| `tool_end` | - | 모든 도구 실행 완료 |
| `text` | `content`: 텍스트 청크 | LLM 텍스트 토큰 |
| `error` | `content`: 오류 메시지 | 서버 오류 발생 |

---

## 10. 데모 시나리오

### 시나리오 1: CVD Particle Defect 긴급 대응

```
👤 엔지니어:
  "PECVD 챔버에서 particle 300ea/wafer 이상 급증했어.
   직전 PM 후에 발생했는데 원인이 뭐야?"

🤖 AI Co-Pilot:
  [🔍 search_defect_cases 실행 중...]
  [✅ 검색 완료]

  ## 원인 분석

  PM 직후 particle 급증 패턴은 [defect_case_history.txt] TR-2024-CVD-001과
  매우 유사합니다.

  1. **Seasoning 부족 (가장 가능성 높음)**
     - PM 시 showerhead 교체 후 seasoning 사이클 부족 시 발생
     - 기준: 30사이클 / 실제 사례: 10사이클만 실시 → particle 급증

  ## 즉시 조치 방법

  Step 1. 해당 챔버 격리 (Quarantine)
  Step 2. CF4/O2 플라즈마로 dry cleaning (30분)
  Step 3. Showerhead 재교체 또는 표면 검사
  Step 4. Seasoning 30사이클 완전 이행
  Step 5. Particle monitoring wafer 측정 (기준: 50ea 이하)

  출처: defect_case_history.txt, equipment_manuals.txt

👤 엔지니어:
  "seasoning 절차 상세하게 알려줘"

🤖 AI Co-Pilot:
  (이전 대화 맥락 유지하며 추가 답변...)
```
![image1](./images/result1.png)


### 시나리오 2: Etching CD Variation 트러블슈팅

```
👤 엔지니어:
  "ICP Etcher에서 CDU 3σ가 8%로 기준(5%) 초과했어.
   Particle map에서 ring 패턴이 보여."

🤖 AI Co-Pilot:
  [🔍 search_defect_cases 실행 중...]
  [🔍 search_equipment_manual 실행 중...]
  [✅ 검색 완료]

  ## Ring 패턴 CDU 불량 분석

  Ring 패턴 CDU 불량은 **RF Matcher 불량**이 주요 원인입니다.

  [TR-2024-ETCH-002] 동일 패턴 사례:
  - RF 반사 전력에서 주기적 spike 패턴 확인
  - RF 매처 내부 커패시터 열화 → 임피던스 매칭 불안정

  ## 진단 절차

  Step 1. RF 반사 전력(reflected power) 로그 확인
          → spike 패턴이 있으면 RF Matcher 불량 확정

  Step 2. RF Matcher 분해 점검
          → ICP Etcher-C 기준: reflected power < 5W 유지 필요

  출처: defect_case_history.txt, equipment_manuals.txt
```
![image2-1](./images/result2-1.png)
![image2-2](./images/result2-2.png)



---

## 기술 스택 요약

| 계층 | 기술 | 역할 |
|:----|:----|:----|
| **Frontend** | Streamlit | 채팅 UI, SSE 스트리밍 소비, 도구 상태 표시 |
| **Backend** | FastAPI | REST API, SSE StreamingResponse |
| **Agent Framework** | LangGraph | StateGraph, MemorySaver, ToolNode, tools_condition |
| **LLM** | ChatOpenAI (gpt-4o-mini) | 도구 선택 + 답변 생성 |
| **RAG** | LangChain | Document Loader, RecursiveCharacterTextSplitter, Retriever |
| **Embedding** | OpenAI text-embedding-3-small | 문서/쿼리 벡터화 |
| **Vector DB** | ChromaDB (PersistentClient) | 임베딩 저장 및 유사도 검색 |
| **Infra** | Docker Compose | 컨테이너 오케스트레이션 |
