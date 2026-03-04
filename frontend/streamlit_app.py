"""
AI 공정 트러블슈팅 Co-Pilot - Streamlit 프론트엔드
----------------------------------------------------
반도체/디스플레이 공정 엔지니어를 위한 AI 챗봇 인터페이스

주요 기능:
  - 실시간 SSE 스트리밍 응답 표시
  - 도구 실행 상태 실시간 표시 (search_defect_cases, search_equipment_manual 등)
  - 멀티턴 대화 (thread_id 기반 세션 유지)
  - 예시 질문 빠른 입력
  - 새 세션 시작 (새 thread_id 발급)
"""

import json
import os
import uuid

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

# ── 페이지 설정 ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI 공정 트러블슈팅 Co-Pilot",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS 스타일 ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* 사이드바 배경 */
[data-testid="stSidebar"] {
    background-color: #1a1f2e;
}
[data-testid="stSidebar"] * {
    color: #e0e6f0 !important;
}

/* 예시 질문 버튼 스타일 */
[data-testid="stSidebar"] .stButton button {
    background-color: #2d3550 !important;
    border: 1px solid #3d4a70 !important;
    border-radius: 8px !important;
    color: #c8d6f0 !important;
    text-align: left !important;
    font-size: 0.82em !important;
    padding: 8px 12px !important;
    white-space: normal !important;
    height: auto !important;
    line-height: 1.4 !important;
    transition: all 0.2s ease !important;
}
[data-testid="stSidebar"] .stButton button:hover {
    background-color: #3d4f7a !important;
    border-color: #5a6fa0 !important;
    color: #ffffff !important;
}

/* 새 세션 버튼 */
.new-session-btn button {
    background-color: #0d6efd !important;
    border-color: #0d6efd !important;
    color: white !important;
    border-radius: 8px !important;
}

/* 채팅 메시지 영역 */
.stChatMessage {
    border-radius: 12px;
    margin-bottom: 8px;
}

/* 도구 상태 배지 */
.tool-badge {
    display: inline-block;
    background: linear-gradient(135deg, #1a73e8, #0d47a1);
    color: white;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.82em;
    margin: 2px 4px;
    font-weight: 500;
}

/* 헤더 */
.main-header {
    background: linear-gradient(135deg, #1a1f3c 0%, #2d3a6b 100%);
    padding: 20px 24px;
    border-radius: 12px;
    margin-bottom: 20px;
    border: 1px solid #3d4f80;
}
.main-header h1 {
    color: #ffffff;
    margin: 0;
    font-size: 1.8em;
}
.main-header p {
    color: #a0b8d8;
    margin: 6px 0 0 0;
    font-size: 0.95em;
}

/* 스탯 카드 */
.stat-card {
    background: #f8f9fc;
    border: 1px solid #e0e7f0;
    border-radius: 10px;
    padding: 12px 16px;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# ── 세션 상태 초기화 ──────────────────────────────────────────────────────────
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "chat_messages" not in st.session_state:
    # (role, content, tool_info) 형태로 저장
    st.session_state.chat_messages = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

if "message_count" not in st.session_state:
    st.session_state.message_count = 0


# ── 도구 이름 한글 변환 ───────────────────────────────────────────────────────
TOOL_LABELS = {
    "search_defect_cases": "📋 Defect 사례 검색",
    "search_equipment_manual": "🔧 장비 매뉴얼 검색",
    "recommend_process_params": "⚙️ 파라미터 추천",
    "search_process_guide": "📖 공정 가이드 검색",
}


def get_tool_label(tool_name: str) -> str:
    return TOOL_LABELS.get(tool_name, f"🔍 {tool_name}")


# ── 백엔드 헬스체크 ───────────────────────────────────────────────────────────
@st.cache_data(ttl=30)
def check_backend_health():
    try:
        resp = requests.get(f"{BACKEND_URL}/health", timeout=5)
        return resp.status_code == 200
    except Exception:
        return False


# ── 사이드바 ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏭 AI Co-Pilot")
    st.markdown("**반도체/디스플레이 공정**\n엔지니어 지원 시스템")

    st.divider()

    # 백엔드 상태
    is_healthy = check_backend_health()
    if is_healthy:
        st.success("🟢 서버 연결됨", icon=None)
    else:
        st.error("🔴 서버 연결 안됨", icon=None)

    st.divider()

    # 새 세션 버튼
    st.markdown('<div class="new-session-btn">', unsafe_allow_html=True)
    if st.button("🔄 새 세션 시작", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.chat_messages = []
        st.session_state.message_count = 0
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

    st.caption(f"세션 ID: `{st.session_state.thread_id[:12]}...`")
    st.caption(f"대화 수: {st.session_state.message_count}턴")

    st.divider()

    # 예시 질문
    st.markdown("### 💡 예시 질문")
    st.caption("클릭하면 자동으로 입력됩니다")

    example_questions = [
        ("🔴 CVD particle defect 증가 원인?", "CVD 공정에서 particle defect가 갑자기 증가했어. 원인과 조치 방법을 알려줘."),
        ("🔴 Etching CD variation 발생?", "Etching 공정에서 CD variation이 발생했어. 원인 분석과 트러블슈팅 절차를 알려줘."),
        ("🟡 PECVD seasoning 절차?", "PECVD 챔버 PM 후 seasoning 절차를 단계별로 알려줘."),
        ("🟡 ICP Etcher ESC 교체 기준?", "ICP Etcher의 ESC(Electrostatic Chuck) 교체 기준과 교체 후 조치 방법은?"),
        ("🟢 CVD 증착 속도 감소 파라미터?", "PECVD SiN 증착 속도가 줄었어. 파라미터 조정 방법을 알려줘."),
        ("🟢 RF matcher 점검 방법?", "RF matcher 불량 증상과 점검 방법, 교체 기준을 알려줘."),
        ("🔵 MFC 교정 주기와 방법?", "MFC(Mass Flow Controller) 교정 주기와 불량 판단 기준을 알려줘."),
        ("🔵 Defect 사례 - gas purity?", "가스 순도 문제로 인한 CVD particle 증가 사례를 알려줘."),
    ]

    for emoji_label, full_question in example_questions:
        if st.button(emoji_label, use_container_width=True, key=f"q_{emoji_label}"):
            st.session_state.pending_question = full_question
            st.rerun()

    st.divider()

    # 지원 공정 정보
    st.markdown("### 📚 지식베이스")
    st.markdown("""
- `cvd_process_guide.txt`
- `etching_process_guide.txt`
- `equipment_manuals.txt`
- `defect_case_history.txt`
- `process_parameters.txt`
    """)

    st.divider()
    st.markdown(f"**Backend**: `{BACKEND_URL}`")


# ── 메인 헤더 ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🏭 AI 공정 트러블슈팅 Co-Pilot</h1>
    <p>반도체/디스플레이 공정 Defect 분석 · 장비 매뉴얼 검색 · 파라미터 최적화 지원</p>
</div>
""", unsafe_allow_html=True)

# 초기 안내 메시지 (대화가 없을 때)
if not st.session_state.chat_messages:
    st.info(
        "👋 **공정 문제를 질문해보세요!**\n\n"
        "CVD particle defect, Etching CD variation, 장비 매뉴얼, 파라미터 조정 등 "
        "반도체/디스플레이 공정 관련 모든 질문에 답변드립니다.\n\n"
        "왼쪽 사이드바의 예시 질문을 클릭하거나 직접 입력해보세요.",
        icon="🏭"
    )

# ── 채팅 히스토리 표시 ────────────────────────────────────────────────────────
for i, msg_data in enumerate(st.session_state.chat_messages):
    role = msg_data["role"]
    content = msg_data["content"]
    tools_used = msg_data.get("tools_used", [])

    with st.chat_message(role):
        if role == "assistant" and tools_used:
            # 사용된 도구 배지 표시
            badges = " ".join(
                f'<span class="tool-badge">{get_tool_label(t)}</span>'
                for t in tools_used
            )
            st.markdown(
                f'<div style="margin-bottom:8px; font-size:0.82em; color:#666;">사용한 도구: {badges}</div>',
                unsafe_allow_html=True
            )
        st.markdown(content)


# ── 채팅 입력 처리 ────────────────────────────────────────────────────────────
user_input = st.chat_input("공정 문제를 입력하세요... (예: CVD particle defect 원인?)")

# 예시 질문 처리 (사이드바 버튼 클릭)
if st.session_state.pending_question:
    user_input = st.session_state.pending_question
    st.session_state.pending_question = None

if user_input:
    # 사용자 메시지 저장 및 표시
    st.session_state.chat_messages.append({
        "role": "user",
        "content": user_input,
        "tools_used": []
    })
    with st.chat_message("user"):
        st.markdown(user_input)

    # AI 응답 (스트리밍)
    with st.chat_message("assistant"):
        # 도구 상태 플레이스홀더
        tool_status_placeholder = st.empty()
        # 응답 텍스트 플레이스홀더
        response_placeholder = st.empty()

        full_response = ""
        active_tools: list[str] = []
        used_tools: list[str] = []
        error_occurred = False

        try:
            with requests.post(
                f"{BACKEND_URL}/chat/stream",
                json={
                    "thread_id": st.session_state.thread_id,
                    "user_input": user_input,
                },
                stream=True,
                timeout=180,
            ) as resp:
                resp.raise_for_status()

                for line in resp.iter_lines():
                    if not line:
                        continue

                    decoded = line.decode("utf-8")
                    if not decoded.startswith("data: "):
                        continue

                    data_str = decoded[6:]

                    # 스트림 종료
                    if data_str == "[DONE]":
                        break

                    # JSON 파싱
                    try:
                        event = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    event_type = event.get("type", "")

                    # ── 도구 시작 ──────────────────────────────────────────
                    if event_type == "tool_start":
                        tool_name = event.get("name", "")
                        if tool_name and tool_name not in used_tools:
                            active_tools.append(tool_name)
                            used_tools.append(tool_name)
                        # 상태 표시 업데이트
                        if active_tools:
                            labels = ", ".join(get_tool_label(t) for t in active_tools)
                            tool_status_placeholder.info(f"🔍 {labels} 실행 중...")

                    # ── 도구 완료 ──────────────────────────────────────────
                    elif event_type == "tool_end":
                        active_tools.clear()
                        tool_status_placeholder.success(
                            f"✅ 문서 검색 완료 ({len(used_tools)}개 도구 사용)"
                        )

                    # ── 텍스트 청크 ────────────────────────────────────────
                    elif event_type == "text":
                        # 텍스트 시작 시 도구 상태 숨김
                        if used_tools and not full_response:
                            tool_status_placeholder.empty()
                        full_response += event.get("content", "")
                        # 커서(▌)와 함께 실시간 표시
                        response_placeholder.markdown(full_response + "▌")

                    # ── 오류 ───────────────────────────────────────────────
                    elif event_type == "error":
                        error_occurred = True
                        full_response = f"⚠️ 오류가 발생했습니다: {event.get('content', '')}"
                        response_placeholder.error(full_response)
                        tool_status_placeholder.empty()
                        break

        except requests.exceptions.ConnectionError:
            full_response = "⚠️ 백엔드 서버에 연결할 수 없습니다. 서버가 실행 중인지 확인해주세요."
            response_placeholder.error(full_response)
            tool_status_placeholder.empty()
            error_occurred = True

        except requests.exceptions.Timeout:
            full_response = "⚠️ 응답 시간이 초과되었습니다. 잠시 후 다시 시도해주세요."
            response_placeholder.error(full_response)
            tool_status_placeholder.empty()
            error_occurred = True

        except Exception as e:
            full_response = f"⚠️ 예상치 못한 오류: {str(e)}"
            response_placeholder.error(full_response)
            tool_status_placeholder.empty()
            error_occurred = True

        # 최종 표시 (커서 제거)
        if not error_occurred:
            tool_status_placeholder.empty()
            response_placeholder.markdown(full_response)

            # 사용된 도구 배지 표시
            if used_tools:
                badges = " ".join(
                    f'<span class="tool-badge">{get_tool_label(t)}</span>'
                    for t in used_tools
                )
                st.markdown(
                    f'<div style="margin-top:8px; font-size:0.82em; color:#666;">사용한 도구: {badges}</div>',
                    unsafe_allow_html=True
                )

        # 세션 상태 업데이트
        st.session_state.chat_messages.append({
            "role": "assistant",
            "content": full_response,
            "tools_used": used_tools,
        })
        st.session_state.message_count += 1
