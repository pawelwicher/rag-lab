"""Elementy wspólne dla skryptów z kolejnych kroków (od kroku 3).

W kroku 2 wszystko było w jednym pliku. Teraz te same kawałki (embeddingi,
wczytanie i podział korpusu) są potrzebne w kilku skryptach, więc trafiają tutaj.
"""
import asyncio
import os
import re
from pathlib import Path
from threading import Thread

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_postgres import PGEngine
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy.ext.asyncio import create_async_engine

load_dotenv()

CORPUS = Path(__file__).parent.parent / "data" / "test.txt"
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql+psycopg://raglab:raglab@localhost:6025/raglab"
)


def make_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(
        model=EMBED_MODEL,
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    )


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


def one_line(text: str, limit: int) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"
