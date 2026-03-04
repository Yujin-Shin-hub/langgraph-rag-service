"""
LangChain Tools 모듈 - 반도체/디스플레이 공정 특화 도구
------------------------------------------------------
강의 자료 개념 반영:
  - @tool 데코레이터로 LangChain Tool 정의
  - RAG Retriever를 도구 내부에서 활용 (LCEL 기반)
  - 각 도구는 명확한 docstring(LLM이 언제 사용할지 판단하는 기준)을 가짐

Tool 목록:
  1. search_defect_cases      - 과거 Defect 사례(Trouble Report) 검색
  2. search_equipment_manual  - 장비 매뉴얼 검색
  3. recommend_process_params - 공정 파라미터 조정 방안 검색
  4. search_process_guide     - 공정 가이드 및 트러블슈팅 절차 검색
"""

from langchain_core.tools import tool

from .rag import get_retriever


def _format_docs(docs: list, label: str = "문서") -> str:
    """검색된 문서 청크를 보기 좋게 포맷팅한다."""
    if not docs:
        return "관련 문서를 찾지 못했습니다."
    snippets = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        snippets.append(f"[{label} {i}] (출처: {source})\n{doc.page_content.strip()}")
    return "\n\n---\n\n".join(snippets)


@tool
def search_defect_cases(query: str) -> str:
    """반도체/디스플레이 공정의 과거 Defect 사례(Trouble Report)를 검색한다.

    사용 시점:
    - 특정 공정에서 Defect(particle, CD variation 등)가 발생한 과거 사례를 찾을 때
    - 유사한 증상의 근본 원인(Root Cause)과 조치 방법을 알고 싶을 때
    - 재발 방지 교훈을 확인하고 싶을 때

    Args:
        query: 검색할 defect 증상, 공정명, 장비명. 예: "CVD particle 급증", "etching CD variation MFC 불량"
    """
    retriever = get_retriever()
    docs = retriever.invoke(f"defect 사례 trouble report {query}")
    return _format_docs(docs[:3], label="사례")


@tool
def search_equipment_manual(equipment_query: str) -> str:
    """장비 매뉴얼에서 특정 장비 또는 부품의 정보를 검색한다.

    사용 시점:
    - 특정 장비(PECVD, ICP Etcher, LPCVD 등)의 사양이나 운영 방법을 알고 싶을 때
    - 장비 부품(showerhead, ESC, RF matcher, MFC 등)의 교체 기준/절차를 확인할 때
    - PM(Preventive Maintenance) 체크리스트가 필요할 때

    Args:
        equipment_query: 장비명 또는 부품명. 예: "PECVD showerhead 교체", "ICP Etcher ESC", "RF matcher 점검"
    """
    retriever = get_retriever()
    docs = retriever.invoke(f"장비 매뉴얼 equipment {equipment_query}")
    return _format_docs(docs[:3], label="매뉴얼")


@tool
def recommend_process_params(issue: str) -> str:
    """공정 문제에 대한 파라미터 기준값 및 조정 방안을 검색한다.

    사용 시점:
    - 공정 결과(두께, 굴절률, CD, 스트레스 등)가 기준에서 벗어났을 때
    - 특정 파라미터(RF Power, 가스 유량, 압력, 온도 등) 조정이 필요할 때
    - DOE(Design of Experiment) 기준값이나 허용 범위를 확인할 때

    Args:
        issue: 공정 문제. 예: "PECVD SiN 증착 속도 감소", "etching CD bias 양의 방향", "CVD 막 두께 불균일"
    """
    retriever = get_retriever()
    docs = retriever.invoke(f"파라미터 기준값 조정 {issue}")
    return _format_docs(docs[:3], label="파라미터")


@tool
def search_process_guide(query: str) -> str:
    """공정 가이드 문서에서 트러블슈팅 절차, PM 가이드, 공정 개요 등을 검색한다.

    사용 시점:
    - CVD, Etching 공정의 전반적인 트러블슈팅 절차가 필요할 때
    - PM(Preventive Maintenance) 주기와 seasoning 절차를 확인할 때
    - 공정 원인 분류(particle map 패턴 분석 등)가 필요할 때
    - 위 세 도구로 해결되지 않는 일반적인 공정 정보가 필요할 때

    Args:
        query: 검색 키워드. 예: "CVD particle 트러블슈팅 절차", "etching PM 체크리스트", "seasoning 방법"
    """
    retriever = get_retriever()
    docs = retriever.invoke(query)
    return _format_docs(docs[:4], label="가이드")


# LLM에 바인딩할 Tool 목록
TOOLS = [
    search_defect_cases,
    search_equipment_manual,
    recommend_process_params,
    search_process_guide,
]
