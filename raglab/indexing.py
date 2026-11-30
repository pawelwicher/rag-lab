"""Budowa indeksu: wczytanie korpusu → podział na fragmenty → embeddingi → zapis.

Dwa sposoby użycia:
    build_index(...)  – zwykła funkcja (skrypt scripts/build_index.py),
    graph             – graf dla serwera LangGraph (frontend), który na bieżąco
                        wysyła postęp przez stream_mode="custom".
"""
import time
from collections.abc import Callable
from functools import lru_cache
from typing import TypedDict

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from raglab.settings import settings
from raglab.store import create_index, table_name


@lru_cache
def corpus_text() -> str:
    """Cały korpus jako tekst (wczytany raz). Pozycje start_index odnoszą się do niego."""
    return settings.corpus.read_text(encoding="utf-8")


def load_chunks(chunk_size: int, overlap: int) -> list[Document]:
    """Korpus podzielony na fragmenty. start_index w metadanych mówi, skąd pochodzi fragment."""
    doc = Document(page_content=corpus_text(), metadata={"source": settings.corpus.name})
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=overlap, add_start_index=True
    )
    return splitter.split_documents([doc])


def build_index(
    chunk_size: int,
    overlap: int,
    reset: bool = False,
    batch: int = 64,
    on_progress: Callable[[int, int], None] | None = None,
) -> int:
    """Buduje wariant indeksu i zwraca liczbę zapisanych fragmentów.

    on_progress(zapisane, wszystkie) – wołane po każdej partii.
    """
    store = create_index(chunk_size, overlap, reset=reset)
    chunks = load_chunks(chunk_size, overlap)
    for i in range(0, len(chunks), batch):
        store.add_documents(chunks[i : i + batch])
        if on_progress:
            on_progress(min(i + batch, len(chunks)), len(chunks))
    return len(chunks)


# ---------------------------------------------------------------------------
# Graf dla serwera
# ---------------------------------------------------------------------------

class IndexJob(TypedDict, total=False):
    chunk_size: int     # wejście
    overlap: int        # wejście
    reset: bool         # wejście (opcjonalnie)
    table: str          # wynik
    chunks: int         # wynik
    seconds: float      # wynik


def build(job: IndexJob) -> dict:
    """Buduje indeks i po każdej partii wysyła {"done": …, "total": …}."""
    writer = get_stream_writer()
    start = time.perf_counter()
    count = build_index(
        job["chunk_size"], job["overlap"], reset=job.get("reset", False),
        on_progress=lambda done, total: writer({"done": done, "total": total}),
    )
    return {
        "table": table_name(job["chunk_size"], job["overlap"]),
        "chunks": count,
        "seconds": time.perf_counter() - start,
    }


graph = (
    StateGraph(IndexJob)
    .add_node(build)
    .add_edge(START, "build")
    .add_edge("build", END)
    .compile()
)
