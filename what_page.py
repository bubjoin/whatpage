# Required Packages with WinPython
# .\win_python\win_python_64_31140_dot\python-3.11.4.amd64\python.exe -m pip install 
# langchain==0.2.14 
# langchain-community==0.2.10 
# chromadb==0.5.3 
# pypdf==4.2.0 
# sentence-transformers==2.7.0 
# onnxruntime==1.17.3 
# pymupdf==1.23.8

"""
============================================================
 What Page Plus — RAG + Multi-LLM + Rich Console UI
============================================================

📁 프로젝트 폴더 구조 (필수)
------------------------------------------------------------
what_page_plus/
 ├─ what_page.py                ← 메인 실행 파일
 ├─ data/                       ← PDF 원본 보관 폴더
 │    └─ *.pdf
 ├─ embeddings/                 ← ChromaDB 벡터스토어 저장 폴더
 ├─ models/
 │    └─ jhgan_ko-sroberta-multitask/   ← 로컬 임베딩 모델
 ├─ .env/                       ← 환경설정 파일 모음 (확장자 없음)
 │    ├─ OPENAI_API_KEY         ← OpenAI API 키(BOM 금지)
 │    ├─ MODEL_PROVIDER          ← openai / ollama / offline
 │    └─ MODEL_NAME              ← gpt-4.1-mini 또는 gemma2:2b 등
 └─ win_python/                 ← WinPython 또는 venv (선택)

------------------------------------------------------------
.env 폴더 내부 파일 구조
------------------------------------------------------------

 .env/
  ├─ OPENAI_API_KEY
  ├─ MODEL_PROVIDER
  └─ MODEL_NAME

※ 각 파일은 "텍스트 파일 1줄"만 저장 (확장자 없음)
※ UTF-8 without BOM 권장. (BOM 제거 로직 포함됨)

------------------------------------------------------------
.env 파일 예시
------------------------------------------------------------

● OPENAI_API_KEY
sk-xxxxxx1234567890abcdef

● MODEL_PROVIDER
openai
(또는)
ollama
(또는)
offline

● MODEL_NAME
gpt-4.1-mini
(또는)
gpt-4o-mini
(또는)
gemma2:2b
(또는)
llama3.1:8b

------------------------------------------------------------
동작 방식
------------------------------------------------------------

1. MODEL_PROVIDER = openai
   → OpenAI 신 SDK 우선, 실패하면 구 SDK로 자동 전환.

2. MODEL_PROVIDER = ollama
   → ollama.exe 로컬 모델 자동 연결.

3. MODEL_PROVIDER = offline
   → LLM 없이 RAG 검색 결과만 출력.

4. PDF 업데이트는 콘솔에서 "업데이트" 입력.

5. LLM 답변 생성 시:
   - 검색된 문서를 컨텍스트로 제공
   - LLM이 [1], [1,2] 같은 번호를 사용해 출처 표기
   - 이후 자동으로 "파일명 p.xx" 형태로 변환하여 표시
   - 마지막 "참조 출처" 블록은 LLM이 작성할 경우 그대로 유지

------------------------------------------------------------
주의사항
------------------------------------------------------------

● .env 파일은 반드시 "파일명 그대로" 사용
   OPENAI_API_KEY
   MODEL_PROVIDER
   MODEL_NAME

● .env 안에 확장자(.txt) 붙이면 인식되지 않음.

● UTF-8 with BOM 파일일 경우 키가 인식되지 않는 문제 발생 가능
   → 코드에서 BOM 제거 기능 포함.

● data/ 에 PDF 추가 후 반드시 "업데이트" 필요

============================================================
"""

import os
import logging
import warnings
import hashlib
from pathlib import Path
from typing import List
import textwrap
import re

import fitz  # PyMuPDF
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.schema import Document
from langchain_community.embeddings import HuggingFaceEmbeddings

# Optional OpenAI new SDK
try:
    from openai import OpenAI
except:
    OpenAI = None

# Optional OpenAI old SDK
try:
    import openai
except:
    openai = None

# Optional Ollama
try:
    from ollama import Client as OllamaClient
except:
    OllamaClient = None

# ===== ANSI 색상 =====
RESET = "\033[0m"
COLORS = [
    "\033[94m", "\033[92m", "\033[93m",
    "\033[96m", "\033[95m", "\033[91m"
]
BOX_COLOR = "\033[90m"


def highlight_keyword(text: str, keyword: str) -> str:
    """검색어 하이라이팅 (노란 배경)"""
    if not keyword:
        return text
    pattern = re.compile(re.escape(keyword), re.IGNORECASE)
    return pattern.sub(f"\033[43m\\g<0>{RESET}", text)


# ===== 기본 환경 =====
os.environ["CHROMA_TELEMETRY"] = "False"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
logging.getLogger("chromadb.telemetry").setLevel(logging.CRITICAL)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def app_root() -> Path:
    return Path(__file__).resolve().parent


BASE_DIR = app_root()
PDF_DIR = BASE_DIR / "data"
DB_DIR = BASE_DIR / "embeddings"
MODEL_DIR = BASE_DIR / "models" / "jhgan_ko-sroberta-multitask"
ENV_DIR = BASE_DIR / ".env"


# ===========================
# .env SECRET READER (강화)
# ===========================
def read_secret(name: str) -> str:
    """ .env/<NAME> 파일 읽기 (BOM 제거 포함) """
    try:
        file = ENV_DIR / name
        if not file.exists():
            return ""
        raw = file.read_text(encoding="utf-8", errors="ignore")
        clean = raw.replace("\ufeff", "").strip()
        return clean.splitlines()[0].strip()
    except:
        return ""


# ===========================
# Embedding Service
# ===========================
class EmbeddingService:
    _emb = None

    @classmethod
    def get(cls):
        if cls._emb is None:
            print(f"임베딩 로딩중 (1회): {MODEL_DIR}")
            cls._emb = HuggingFaceEmbeddings(
                model_name=str(MODEL_DIR),
                encode_kwargs={"batch_size": 512},
            )
        return cls._emb


# ===========================
# OpenAI Provider (신/구 SDK 자동)
# ===========================
class OpenAIProvider:
    def __init__(self, model_name):
        self.model = model_name
        self.client_new = None
        self.sdk_mode = None

    def ensure(self):
        key = read_secret("OPENAI_API_KEY")
        if not key:
            return None

        # New SDK
        if OpenAI:
            try:
                self.client_new = OpenAI(api_key=key)
                self.sdk_mode = "new"
                return self.client_new
            except:
                pass

        # Old SDK
        if openai:
            try:
                openai.api_key = key
                self.sdk_mode = "old"
                return openai
            except:
                pass

        return None

    def run(self, messages: list, timeout=40):
        client = self.ensure()
        if client is None:
            return None

        try:
            if self.sdk_mode == "new":
                resp = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    timeout=timeout,
                )
                return resp.choices[0].message.content.strip()

            elif self.sdk_mode == "old":
                resp = client.ChatCompletion.create(
                    model=self.model,
                    messages=messages,
                    timeout=timeout,
                )
                return resp["choices"][0]["message"]["content"]

        except Exception as e:
            print(f"[OpenAI 오류] {type(e).__name__}: {e}")
            return None


# ===========================
# Ollama Provider
# ===========================
class OllamaProvider:
    def __init__(self, model_name):
        self.model = model_name
        self.client = OllamaClient() if OllamaClient else None

    def run(self, messages: list, timeout=50):
        if not self.client:
            return None
        try:
            out = self.client.chat(model=self.model, messages=messages)
            return out["message"]["content"]
        except Exception as e:
            print(f"[Ollama 오류] {e}")
            return None


# ===========================
# Offline Provider
# ===========================
class OfflineProvider:
    def run(self, messages: list, timeout=5):
        return "(오프라인 모드: GPT 응답 없음)"


# ===========================
# LLM Router (Provider 선택)
# ===========================
class LLMService:
    @classmethod
    def select_provider(cls):
        provider = read_secret("MODEL_PROVIDER").replace("\ufeff", "").strip().lower()
        model = read_secret("MODEL_NAME").strip()

        if provider == "openai":
            return OpenAIProvider(model)
        if provider == "ollama":
            return OllamaProvider(model)
        return OfflineProvider()

    @classmethod
    def chat(cls, messages: list):
        provider = cls.select_provider()
        try:
            return provider.run(messages)
        except Exception as e:
            print(f"[LLM 처리 오류] {type(e).__name__}: {e}")
            return None
# ===========================
# RAG VectorStore Service
# ===========================
class RAGService:
    _db = None

    @classmethod
    def get_db(cls):
        if cls._db is None:
            os.makedirs(DB_DIR, exist_ok=True)
            cls._db = Chroma(
                persist_directory=str(DB_DIR),
                embedding_function=EmbeddingService.get(),
            )
        return cls._db

    @staticmethod
    def is_empty(vdb):
        try:
            got = vdb.get(limit=1, include=[])
            return len(got.get("ids", [])) == 0
        except:
            return True

    @classmethod
    def search_with_scores(cls, query: str):
        vdb = cls.get_db()
        if cls.is_empty(vdb):
            print("\n데이터베이스 비어있음 → 먼저 '업데이트' 실행 필요")
            return []
        return vdb.similarity_search_with_score(query, k=10)


# ===========================
# PDF INDEXER
# ===========================
class PDFIndexer:
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 600
    BATCH = 256
    PERSIST_EVERY = 8

    @staticmethod
    def load_pdf(pdf_path: str) -> List[Document]:
        pdf = fitz.open(pdf_path)
        pages = []
        for i in range(len(pdf)):
            text = pdf[i].get_text("text") or "[이 페이지에는 텍스트가 없습니다]"
            text = text.replace("\n", " ")
            pages.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": os.path.basename(pdf_path),
                        "page": i,
                        "page_label": str(i + 1),
                    }
                )
            )
        return pages

    @staticmethod
    def make_id(doc: Document, idx: int):
        h = hashlib.md5(doc.page_content.encode("utf-8")).hexdigest()[:12]
        return f"{doc.metadata['source']}:{doc.metadata['page']}:{idx}:{h}"

    @classmethod
    def update(cls):
        print("\n=== PDF 업데이트 시작 ===")
        vdb = RAGService.get_db()
        emb = EmbeddingService.get()

        pdf_files = {f.name for f in PDF_DIR.glob("*.pdf")}
        existing = {
            m.get("source")
            for m in vdb.get(include=["metadatas"]).get("metadatas", [])
            if isinstance(m, dict)
        }

        # =======================
        # 삭제된 PDF 제거
        # =======================
        deleted = existing - pdf_files
        for f in deleted:
            d = vdb.get(where={"source": f})
            ids = d.get("ids", [])
            if ids:
                vdb._collection.delete(ids=ids)
        if deleted:
            print(f"삭제된 PDF: {deleted}")
            vdb.persist()

        # =======================
        # 신규 PDF 추가
        # =======================
        added = sorted(list(pdf_files - existing))
        if not added:
            print("추가/삭제 없음.")
            print("=== 업데이트 종료 ===")
            return

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=cls.CHUNK_SIZE,
            chunk_overlap=cls.CHUNK_OVERLAP,
        )

        for idx, fname in enumerate(added, 1):
            print(f"[{idx}/{len(added)}] {fname}")
            pages = cls.load_pdf(str(PDF_DIR / fname))
            splits = splitter.split_documents(pages)

            texts = [d.page_content for d in splits]
            metas = [d.metadata for d in splits]
            embeds = emb.embed_documents(texts)

            done = 0
            for i in range(0, len(texts), cls.BATCH):
                t = texts[i:i + cls.BATCH]
                m = metas[i:i + cls.BATCH]
                e = embeds[i:i + cls.BATCH]

                ids = [
                    cls.make_id(Document(page_content=tj, metadata=mj), i + j)
                    for j, (tj, mj) in enumerate(zip(t, m))
                ]

                vdb._collection.upsert(
                    ids=ids, embeddings=e, metadatas=m, documents=t
                )

                done += len(t)
                if (done // cls.BATCH) % cls.PERSIST_EVERY == 0:
                    vdb.persist()

            vdb.persist()
            print(f" → 완료 ({len(splits)} chunks)")

        print("=== 업데이트 종료 ===")


# ===========================
# 검색 결과 PRINT UI
# ===========================
def print_search_results(results, query):
    print(f"\n{BOX_COLOR}┌──────────────────────────────────────────────┐{RESET}")
    print(f"{BOX_COLOR}│               검색된 문서 목록               │{RESET}")
    print(f"{BOX_COLOR}└──────────────────────────────────────────────┘{RESET}")

    for i, (doc, score) in enumerate(results, 1):
        color = COLORS[i % len(COLORS)]
        src = doc.metadata["source"]
        page = doc.metadata["page_label"]

        snip = doc.page_content.strip().replace("\n", " ")
        snip = highlight_keyword(snip, query)
        snip = snip[:300]
        snip = textwrap.fill(snip, width=80)

        print(f"{color}[{i}] {src}  p.{page}   (score: {score:.4f}){RESET}")
        print(f"    {snip}\n")

# ===========================
# RAG VectorStore Service
# ===========================
class RAGService:
    _db = None

    @classmethod
    def get_db(cls):
        if cls._db is None:
            os.makedirs(DB_DIR, exist_ok=True)
            cls._db = Chroma(
                persist_directory=str(DB_DIR),
                embedding_function=EmbeddingService.get(),
            )
        return cls._db

    @staticmethod
    def is_empty(vdb):
        try:
            got = vdb.get(limit=1, include=[])
            return len(got.get("ids", [])) == 0
        except:
            return True

    @classmethod
    def search_with_scores(cls, query: str):
        vdb = cls.get_db()
        if cls.is_empty(vdb):
            print("\n데이터베이스 비어있음 → 먼저 '업데이트' 실행 필요")
            return []
        return vdb.similarity_search_with_score(query, k=10)


# ===========================
# PDF INDEXER
# ===========================
class PDFIndexer:
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 600
    BATCH = 256
    PERSIST_EVERY = 8

    @staticmethod
    def load_pdf(pdf_path: str) -> List[Document]:
        pdf = fitz.open(pdf_path)
        pages = []
        for i in range(len(pdf)):
            text = pdf[i].get_text("text") or "[이 페이지에는 텍스트가 없습니다]"
            text = text.replace("\n", " ")
            pages.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": os.path.basename(pdf_path),
                        "page": i,
                        "page_label": str(i + 1),
                    }
                )
            )
        return pages

    @staticmethod
    def make_id(doc: Document, idx: int):
        h = hashlib.md5(doc.page_content.encode("utf-8")).hexdigest()[:12]
        return f"{doc.metadata['source']}:{doc.metadata['page']}:{idx}:{h}"

    @classmethod
    def update(cls):
        print("\n=== PDF 업데이트 시작 ===")
        vdb = RAGService.get_db()
        emb = EmbeddingService.get()

        pdf_files = {f.name for f in PDF_DIR.glob("*.pdf")}
        existing = {
            m.get("source")
            for m in vdb.get(include=["metadatas"]).get("metadatas", [])
            if isinstance(m, dict)
        }

        # =======================
        # 삭제된 PDF 제거
        # =======================
        deleted = existing - pdf_files
        for f in deleted:
            d = vdb.get(where={"source": f})
            ids = d.get("ids", [])
            if ids:
                vdb._collection.delete(ids=ids)
        if deleted:
            print(f"삭제된 PDF: {deleted}")
            vdb.persist()

        # =======================
        # 신규 PDF 추가
        # =======================
        added = sorted(list(pdf_files - existing))
        if not added:
            print("추가/삭제 없음.")
            print("=== 업데이트 종료 ===")
            return

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=cls.CHUNK_SIZE,
            chunk_overlap=cls.CHUNK_OVERLAP,
        )

        for idx, fname in enumerate(added, 1):
            print(f"[{idx}/{len(added)}] {fname}")
            pages = cls.load_pdf(str(PDF_DIR / fname))
            splits = splitter.split_documents(pages)

            texts = [d.page_content for d in splits]
            metas = [d.metadata for d in splits]
            embeds = emb.embed_documents(texts)

            done = 0
            for i in range(0, len(texts), cls.BATCH):
                t = texts[i:i + cls.BATCH]
                m = metas[i:i + cls.BATCH]
                e = embeds[i:i + cls.BATCH]

                ids = [
                    cls.make_id(Document(page_content=tj, metadata=mj), i + j)
                    for j, (tj, mj) in enumerate(zip(t, m))
                ]

                vdb._collection.upsert(
                    ids=ids, embeddings=e, metadatas=m, documents=t
                )

                done += len(t)
                if (done // cls.BATCH) % cls.PERSIST_EVERY == 0:
                    vdb.persist()

            vdb.persist()
            print(f" → 완료 ({len(splits)} chunks)")

        print("=== 업데이트 종료 ===")


# ===========================
# 검색 결과 PRINT UI
# ===========================
def print_search_results(results, query):
    print(f"\n{BOX_COLOR}┌──────────────────────────────────────────────┐{RESET}")
    print(f"{BOX_COLOR}│               검색된 문서 목록               │{RESET}")
    print(f"{BOX_COLOR}└──────────────────────────────────────────────┘{RESET}")

    for i, (doc, score) in enumerate(results, 1):
        color = COLORS[i % len(COLORS)]
        src = doc.metadata["source"]
        page = doc.metadata["page_label"]

        snip = doc.page_content.strip().replace("\n", " ")
        snip = highlight_keyword(snip, query)
        snip = snip[:300]
        snip = textwrap.fill(snip, width=80)

        print(f"{color}[{i}] {src}  p.{page}   (score: {score:.4f}){RESET}")
        print(f"    {snip}\n")

# ===========================
# RAG Answer 생성 (핵심)
# ===========================
def rag_answer(question: str, docs: List[Document]) -> str:
    MAX_CTX = 6000
    ctx_lines = []
    ctx_size = 0

    # ======================
    # 1) 컨텍스트 구성
    # ======================
    for i, doc in enumerate(docs, 1):
        # 컨텍스트 라인: [번호] (파일명 p.xx) 내용
        line = f"[{i}] ({doc.metadata['source']} p.{doc.metadata['page_label']}) {doc.page_content}"
        if ctx_size + len(line) > MAX_CTX:
            break
        ctx_lines.append(line)
        ctx_size += len(line)

    context = "\n".join(ctx_lines)

    # ======================
    # 2) 번호 → 실제 출처 매핑 테이블 생성
    # ======================
    index_to_ref = {
        i: f"{doc.metadata['source']} p.{doc.metadata['page_label']}"
        for i, doc in enumerate(docs, 1)
    }

    # ======================
    # 3) LLM 메시지 작성
    # ======================
    messages = [
        {
            "role": "system",
            "content": (
                "너는 RAG 기반으로만 답변하는 시스템이다. "
                "컨텍스트 안의 내용만 사용하고 외부 지식은 절대 금지한다.\n"
                "문장 끝에는 반드시 출처번호([1], [2,3])를 붙여라.\n"
                "나중에 출처번호는 실제 파일명으로 자동 변환된다.\n"
                "참조 출처 블록은 네가 만들어도 되고 생략해도 된다."
            )
        },
        {
            "role": "user",
            "content": (
                f"질문: {question}\n\n"
                f"컨텍스트:\n{context}\n\n"
                "규칙:\n"
                "1) 컨텍스트 밖 내용 금지\n"
                "2) 문장 끝에 반드시 출처번호([1], [2,3]) 형식 사용\n"
                "3) 마지막에 '참조 출처:' 블록을 생성해도 됨\n"
            )
        }
    ]

    raw = LLMService.chat(messages)
    if not raw:
        return None

    # ==============================
    # 4) "참조 출처" 블록 분리
    # ==============================
    has_ref_block = False
    ref_block = ""
    main_text = raw

    if "참조 출처" in raw:
        has_ref_block = True
        main_text, ref_block = raw.split("참조 출처", 1)

    # ==============================
    # 5) 본문 번호 → "파일명 p.xx" 변환
    # ==============================

    # --- (1) [1, 2] 형태 변환 ---
    def replace_multi(match):
        numbers = match.group(1)
        nums = [n.strip() for n in numbers.split(",")]
        refs = []
        for n in nums:
            if n.isdigit() and int(n) in index_to_ref:
                refs.append(f"[{index_to_ref[int(n)]}]")
        return " ".join(refs) if refs else match.group(0)

    main_text = re.sub(r"\[([\d\s,]+)\]", replace_multi, main_text)

    # --- (2) [1] 단일 번호 변환 ---
    def replace_single(match):
        idx = int(match.group(1))
        if idx in index_to_ref:
            return f"[{index_to_ref[idx]}]"
        return match.group(0)

    main_text = re.sub(
        r"(?<![\w\-.])\[(\d+)\](?![\w\-.])",
        replace_single,
        main_text
    )

    # ==============================
    # 6) 최종 조립 (참조출처 블록 유지)
    # ==============================
    if has_ref_block:
        return main_text.strip() + "\n\n참조 출처" + ref_block
    else:
        return main_text.strip()
# ===========================
# 환경 상태 출력
# ===========================
def check_environment():
    provider = read_secret("MODEL_PROVIDER").replace("\ufeff", "").strip().lower()
    model = read_secret("MODEL_NAME").strip()
    key = read_secret("OPENAI_API_KEY")

    if provider == "openai":
        status = f"OpenAI({'ON' if key else 'OFF'})"
    elif provider == "ollama":
        status = "Ollama(ON)" if OllamaClient else "Ollama(OFF)"
    else:
        status = "Offline"

    print("\n# What Page Plus — RAG + Multi-LLM + Rich Console UI")
    print(f"환경 상태  →  Provider: {status} | Model: {model}\n")

# ===========================
# MAIN LOOP
# ===========================
if __name__ == "__main__":
    check_environment()

    while True:
        q = input("검색어 ('업데이트', '끝'): ").strip()

        if q == "끝":
            break

        if q == "업데이트":
            PDFIndexer.update()
            continue

        # --- 검색 수행 ---
        results = RAGService.search_with_scores(q)
        print_search_results(results, q)

        docs_only = [doc for doc, _ in results]

        # --- LLM 답변 ---
        print("\n💭 LLM 답변 생성중…")
        ans = rag_answer(q, docs_only)

        print("\n===== 최종 답변 =====\n")
        print(ans or "(LLM 답변 없음)")
