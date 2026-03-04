"""
RAG (Retrieval-Augmented Generation) 모듈
-----------------------------------------
강의 자료 개념 반영:
  - Document Loader: docs/ 폴더의 모든 txt 파일을 로드 (DirectoryLoader 방식)
  - Text Splitter: RecursiveCharacterTextSplitter (청크 크기·오버랩 설정)
  - Embedding: OpenAIEmbeddings (text-embedding-3-small)
  - Vector Store: ChromaDB (persist_directory로 온디스크 저장)
  - Retriever: top-k similarity search, 메타데이터(source 파일명) 포함
"""

import hashlib
import json
import shutil
from functools import lru_cache
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

from .config import OPENAI_API_KEY, OPENAI_EMBEDDING_MODEL


BASE_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = BASE_DIR / "docs"
CHROMA_DIR = BASE_DIR / "chroma_db"

# 청킹 설정 (강의자료: 200~800 tokens 일반적, 오버랩 10~20%)
CHUNK_SIZE = 600
CHUNK_OVERLAP = 100


def _get_docs_fingerprint() -> str:
    """docs 폴더 내 파일 목록과 크기를 기반으로 지문(fingerprint)을 생성.
    파일이 변경되면 지문이 바뀌어 벡터스토어를 재생성한다.
    """
    files_info = []
    if DOCS_DIR.exists():
        for f in sorted(DOCS_DIR.glob("*.txt")):
            files_info.append(f"{f.name}:{f.stat().st_size}")
    return hashlib.md5(json.dumps(files_info).encode()).hexdigest()[:12]


def load_documents() -> List[Document]:
    """docs/ 폴더의 모든 .txt 파일을 로드하고 청킹(Chunking)한다.

    강의 자료 개념:
      - RecursiveCharacterTextSplitter: 자연스러운 분할(단락 → 문장 → 단어 순)
      - chunk_size=600, chunk_overlap=100 으로 문맥 끊김 최소화
      - 메타데이터에 source 파일명을 추가하여 출처 추적 가능
    """
    if not DOCS_DIR.exists():
        return [Document(
            page_content="문서 디렉터리(docs/)가 없습니다.",
            metadata={"source": "none"}
        )]

    txt_files = sorted(DOCS_DIR.glob("*.txt"))
    if not txt_files:
        return [Document(
            page_content="docs/ 폴더에 문서가 없습니다.",
            metadata={"source": "none"}
        )]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        is_separator_regex=False,
    )

    all_docs: List[Document] = []
    for file_path in txt_files:
        text = file_path.read_text(encoding="utf-8")
        chunks = splitter.split_text(text)
        for chunk in chunks:
            all_docs.append(Document(
                page_content=chunk,
                metadata={"source": file_path.name}
            ))

    return all_docs


@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:
    """Chroma 벡터스토어를 생성하거나 기존 것을 로드한다.

    강의 자료 개념:
      - Embedding: OpenAIEmbeddings로 문서 청크를 벡터화
      - Vector DB: ChromaDB에 persist하여 재시작 시에도 재사용
      - 파일 변경 감지: docs 지문(fingerprint)으로 컬렉션 명을 결정,
        변경되면 자동으로 새 컬렉션 생성
    """
    fingerprint = _get_docs_fingerprint()
    collection_name = f"process_docs_{fingerprint}"

    embeddings = OpenAIEmbeddings(
        api_key=OPENAI_API_KEY,
        model=OPENAI_EMBEDDING_MODEL,
    )

    # 기존 컬렉션이 있으면 재사용 (chromadb 1.x 호환)
    if CHROMA_DIR.exists():
        try:
            import chromadb
            client = chromadb.PersistentClient(path=str(CHROMA_DIR))
            existing = [c.name for c in client.list_collections()]
            if collection_name in existing:
                col = client.get_collection(collection_name)
                if col.count() > 0:
                    return Chroma(
                        client=client,
                        collection_name=collection_name,
                        embedding_function=embeddings,
                    )
        except Exception:
            pass

    # 새 벡터스토어 생성
    docs = load_documents()
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    vectordb = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=str(CHROMA_DIR),
    )
    return vectordb


@lru_cache(maxsize=1)
def get_retriever():
    """top-k=5 유사도 검색 리트리버를 반환한다.

    강의 자료: Retrieval → top-k 후보 → ReRank 순서.
    여기서는 top-k=5로 충분한 후보를 가져온다.
    """
    vectordb = get_vectorstore()
    return vectordb.as_retriever(search_kwargs={"k": 5})
