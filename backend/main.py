"""
FastAPI 백엔드 메인 모듈
------------------------
엔드포인트:
  GET  /health        - 헬스체크
  POST /chat          - 동기 채팅 (전체 응답 한 번에 반환)
  POST /chat/stream   - SSE 스트리밍 채팅 (실시간 토큰 스트리밍)

SSE 이벤트 형식 (/chat/stream):
  data: {"type": "tool_start", "name": "<tool_name>"}   # 도구 실행 시작
  data: {"type": "tool_end"}                             # 도구 실행 완료
  data: {"type": "text", "content": "<chunk>"}           # 텍스트 청크
  data: {"type": "error", "content": "<message>"}        # 오류
  data: [DONE]                                           # 스트림 종료
"""

import json

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from langchain_core.messages import HumanMessage, AIMessage, AIMessageChunk, ToolMessage

from app.graph import graph


# ── Pydantic 모델 ─────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    thread_id: str
    user_input: str


class ChatResponse(BaseModel):
    reply: str


# ── FastAPI 앱 설정 ───────────────────────────────────────────────────────────
app = FastAPI(
    title="AI 공정 트러블슈팅 Co-Pilot API",
    description="반도체/디스플레이 공정 엔지니어를 위한 RAG 기반 AI 에이전트",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://127.0.0.1:8501",
        "http://frontend:8501",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── 헬스체크 ─────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "service": "AI 공정 트러블슈팅 Co-Pilot"}


# ── 동기 채팅 엔드포인트 ──────────────────────────────────────────────────────
@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """전체 응답을 한 번에 반환하는 동기 채팅 엔드포인트."""
    config = {"configurable": {"thread_id": req.thread_id}}

    result_state = graph.invoke(
        {"messages": [HumanMessage(content=req.user_input)]},
        config=config,
    )

    # 마지막 AIMessage 중 content가 있는 것을 반환
    ai_msg = None
    for msg in reversed(result_state["messages"]):
        if isinstance(msg, AIMessage) and msg.content:
            ai_msg = msg
            break

    reply = ai_msg.content if ai_msg else "(응답이 없습니다.)"
    return ChatResponse(reply=reply)


# ── SSE 스트리밍 채팅 엔드포인트 ─────────────────────────────────────────────
@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    """SSE(Server-Sent Events) 방식으로 실시간 스트리밍 채팅을 제공한다.

    LangGraph stream_mode=["messages", "updates"] 활용:
      - "messages": 텍스트 청크 및 tool_call_chunks 감지
      - "updates" : 노드 완료 감지 (tools 노드 완료 → tool_end 이벤트)
    """
    config = {"configurable": {"thread_id": req.thread_id}}

    def generate():
        announced_tools: set[str] = set()  # 중복 tool_start 방지

        try:
            for event_mode, event_data in graph.stream(
                {"messages": [HumanMessage(content=req.user_input)]},
                config=config,
                stream_mode=["messages", "updates"],
            ):
                # ── messages 모드: 텍스트 청크 및 도구 호출 감지 ──────────
                if event_mode == "messages":
                    chunk, metadata = event_data

                    # 텍스트 응답 청크 (도구 호출 없는 순수 텍스트)
                    if isinstance(chunk, AIMessageChunk) and chunk.content:
                        yield f"data: {json.dumps({'type': 'text', 'content': chunk.content})}\n\n"

                    # 도구 호출 시작 감지 (ToolCallChunk의 name 필드가 있을 때)
                    elif isinstance(chunk, AIMessageChunk) and chunk.tool_call_chunks:
                        for tc in chunk.tool_call_chunks:
                            name = tc.get("name", "") if isinstance(tc, dict) else getattr(tc, "name", "")
                            if name and name not in announced_tools:
                                announced_tools.add(name)
                                yield f"data: {json.dumps({'type': 'tool_start', 'name': name})}\n\n"

                # ── updates 모드: 노드 완료 감지 ────────────────────────────
                elif event_mode == "updates":
                    # tools 노드가 완료되면 tool_end 이벤트 발행
                    if "tools" in event_data:
                        announced_tools.clear()
                        yield f"data: {json.dumps({'type': 'tool_end'})}\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'content': str(e)})}\n\n"
        finally:
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
