"""Elementy wspólne dla skryptów z kolejnych kroków (od kroku 3).

W kroku 2 wszystko było w jednym pliku. Teraz te same kawałki (embeddingi,
wczytanie i podział korpusu) są potrzebne w kilku skryptach, więc trafiają tutaj.
"""
import asyncio
import os
import re
import sys
from pathlib import Path
from threading import Thread

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_postgres import PGEngine, PGVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy import create_engine, inspect
from sqlalchemy.ext.asyncio import create_async_engine

load_dotenv()

CORPUS = Path(__file__).parent.parent / "data" / "test.txt"
OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen3:8b")
NUM_CTX = int(os.getenv("NUM_CTX", "8192"))  # okno kontekstu modelu czatu (w tokenach)
DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql+psycopg://raglab:raglab@localhost:6025/raglab"
)


def make_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL)


def make_chat_model(**kwargs) -> ChatOllama:
    """Model czatu z ustawieniami domyślnymi dla RAG Lab (od kroku 4).

    reasoning=False wyłącza tryb „myślenia” Qwen3 (szybciej, czystszy tekst),
    temperature=0 sprawia, że te same dane dają (prawie) tę samą odpowiedź.
    """
    params = dict(
        model=CHAT_MODEL,
        base_url=OLLAMA_URL,
        reasoning=False,
        temperature=0,
        num_ctx=NUM_CTX,
    )
    params.update(kwargs)
    return ChatOllama(**params)


def load_chunks(chunk_size: int, overlap: int) -> list[Document]:
    """Wczytuje korpus i dzieli go na fragmenty – dokładnie jak w kroku 2."""
    text = CORPUS.read_text(encoding="utf-8")
    doc = Document(page_content=text, metadata={"source": CORPUS.name})
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=overlap, add_start_index=True
    )
    return splitter.split_documents([doc])


def table_name(chunk_size: int, overlap: int) -> str:
    """Każdy wariant indeksu to osobna tabela, np. chunks_bge_m3_c1000_o200.

    Model jest w nazwie, bo różne modele dają wektory o różnym wymiarze
    i nie da się ich trzymać w jednej kolumnie ani porównywać ze sobą.
    """
    model = re.sub(r"[^a-z0-9]+", "_", EMBED_MODEL.lower()).strip("_")
    return f"chunks_{model}_c{chunk_size}_o{overlap}"


def make_pg_engine() -> PGEngine:
    """Pula połączeń do Postgresa dla PGVectorStore.

    PGVectorStore działa asynchronicznie w pętli zdarzeń na osobnym wątku.
    Tworzymy ją sami jako SelectorEventLoop, bo psycopg w trybie async nie działa
    z domyślną pętlą Windowsa (ProactorEventLoop). Na Linuksie i macOS to i tak
    domyślny typ pętli, więc ten sam kod działa wszędzie.
    """
    loop = asyncio.SelectorEventLoop()
    Thread(target=loop.run_forever, daemon=True).start()
    return PGEngine.from_engine(create_async_engine(DATABASE_URL), loop=loop)


def open_store(chunk_size: int, overlap: int) -> PGVectorStore:
    """Otwiera istniejący indeks z kroku 3 albo kończy program z podpowiedzią."""
    name = table_name(chunk_size, overlap)
    try:
        exists = inspect(create_engine(DATABASE_URL)).has_table(name)
    except Exception as e:  # noqa: BLE001
        sys.exit(f"❌ Brak połączenia z bazą ({DATABASE_URL}): {e}\n   Uruchom: docker compose up -d")
    if not exists:
        sys.exit(
            f"❌ Nie ma indeksu {name}. Zbuduj go:\n"
            f"   python kroki/k03_pgvector.py index --chunk-size {chunk_size} --overlap {overlap}"
        )
    return PGVectorStore.create_sync(
        engine=make_pg_engine(), table_name=name, embedding_service=make_embeddings()
    )


def one_line(text: str, limit: int) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"
