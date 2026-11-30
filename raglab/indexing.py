"""Budowa indeksu: wczytanie korpusu → podział na fragmenty → embeddingi → zapis (kroki 2–3)."""
from collections.abc import Callable

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from raglab.settings import settings
from raglab.store import create_index


def load_chunks(chunk_size: int, overlap: int) -> list[Document]:
    """Korpus podzielony na fragmenty. start_index w metadanych mówi, skąd pochodzi fragment."""
    text = settings.corpus.read_text(encoding="utf-8")
    doc = Document(page_content=text, metadata={"source": settings.corpus.name})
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

    on_progress(zapisane, wszystkie) – opcjonalnie, np. do paska postępu w skrypcie.
    """
    store = create_index(chunk_size, overlap, reset=reset)
    chunks = load_chunks(chunk_size, overlap)
    for i in range(0, len(chunks), batch):
        store.add_documents(chunks[i : i + batch])
        if on_progress:
            on_progress(min(i + batch, len(chunks)), len(chunks))
    return len(chunks)
