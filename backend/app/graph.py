"""
LangGraph Agent 그래프 모듈
----------------------------
강의 자료 개념 반영:
  - StateGraph + MessagesState: 메시지 기반 상태 관리
  - ToolNode + tools_condition: 자동 도구 라우팅
  - MemorySaver: 멀티턴 대화 상태 체크포인팅
  - SystemMessage: 역할 부여 (ChatPromptTemplate의 system 파트 역할)

그래프 구조:
  START → model → (tools_condition) → tools → model → END
                                    ↓ (도구 불필요 시)
                                   END
"""

from langchain_core.messages import SystemMessage, AIMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition

from .config import OPENAI_API_KEY, OPENAI_MODEL
from .tools import TOOLS


# ── 시스템 프롬프트 ────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """당신은 반도체/디스플레이 공정 엔지니어를 위한 AI 공정 트러블슈팅 Co-Pilot입니다.

## 역할
- 공정 문제(Defect, CD Variation, Particle 등)의 원인 분석 및 대응 방안 제시
- 장비 매뉴얼 기반 트러블슈팅 가이드 제공
- 과거 사례(Trouble Report) 기반 유사 문제 검색 및 교훈 공유
- 공정 파라미터 기준값 및 조정 방안 추천

## 사용 가능한 도구
1. search_defect_cases: 과거 Defect 사례 및 Trouble Report 검색
2. search_equipment_manual: 장비 매뉴얼 및 부품 정보 검색
3. recommend_process_params: 공정 파라미터 기준값 및 조정 방안 검색
4. search_process_guide: 공정 가이드, 트러블슈팅 절차, PM 가이드 검색

## 답변 원칙
- 반드시 도구를 활용하여 문서 기반으로 답변한다
- 가능한 원인은 우선순위 번호를 매겨 정리한다
- 조치 방안은 단계별(Step)로 명확히 제시한다
- 출처 파일명을 답변에 명시한다
- 근거 없는 추측은 하지 않는다
- 모르는 내용은 솔직하게 모른다고 말한다
- 한국어로 답변한다
- 구조화된 마크다운 형식으로 답변한다"""


# ── 상태 정의 ─────────────────────────────────────────────────────────────────
class ChatState(MessagesState):
    """LangGraph MessagesState를 그대로 상속.
    messages 필드가 자동으로 append 방식으로 누적된다.
    """


# ── LLM 초기화 ────────────────────────────────────────────────────────────────
llm = ChatOpenAI(
    api_key=OPENAI_API_KEY,
    model=OPENAI_MODEL,
    temperature=0.3,
    streaming=True,  # 스트리밍 지원 활성화
).bind_tools(TOOLS)

tool_node = ToolNode(TOOLS)


# ── 노드 함수 ─────────────────────────────────────────────────────────────────
def call_model(state: ChatState) -> dict:
    """LLM 호출 노드.

    시스템 프롬프트를 항상 맨 앞에 주입하여 역할을 일관되게 유지한다.
    MessagesState의 append 특성상 시스템 메시지를 상태에 저장하지 않고
    LLM 호출 시에만 prepend한다.
    """
    messages = list(state["messages"])

    # 시스템 메시지가 없으면 앞에 추가 (LLM 호출 시에만, 상태에는 저장 안 함)
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

    response = llm.invoke(messages)
    return {"messages": [response]}


# ── 그래프 빌드 ───────────────────────────────────────────────────────────────
def create_graph():
    """LangGraph StateGraph를 빌드하고 컴파일한다.

    강의 자료 LangGraph workflow 구조:
      User → Router → RAG Search → Tool → LLM Reasoning → Answer

    실제 구현:
      START → model → tools_condition → tools → model → END
                                     → END (도구 불필요 시)

    MemorySaver로 thread_id별 멀티턴 대화를 유지한다.
    """
    builder = StateGraph(ChatState)

    # 노드 등록
    builder.add_node("model", call_model)
    builder.add_node("tools", tool_node)

    # 엣지 연결
    builder.add_edge(START, "model")
    # tools_condition: 마지막 AI 메시지에 tool_calls가 있으면 "tools"로,
    # 없으면 END로 라우팅
    builder.add_conditional_edges("model", tools_condition)
    builder.add_edge("tools", "model")

    # MemorySaver: thread_id별로 대화 상태를 인메모리에 체크포인팅
    memory = MemorySaver()
    return builder.compile(checkpointer=memory)


graph = create_graph()
