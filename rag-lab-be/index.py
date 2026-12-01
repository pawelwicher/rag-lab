"""Indeks: korpus → fragmenty → embeddingi → plik w data/.

    python index.py                                 # fragmenty po 1000 znaków, zakładka 200
    python index.py --chunk-size 300 --overlap 50   # inny wariant

Graf (graph.py) wczytuje gotowy plik funkcją load_index().
"""
import argparse
import re
import time
from functools import lru_cache
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CORPUS, DATA_DIR, EMBED_MODEL, embeddings


def index_path(chunk_size: int, overlap: int) -> Path:
    # Model embeddingów jest w nazwie: wektory z różnych modeli nie są porównywalne.
    model = re.sub(r"[^a-z0-9]+", "_", EMBED_MODEL.lower())
    return DATA_DIR / f"index_{model}_c{chunk_size}_o{overlap}.json"


def build_index(chunk_size: int, overlap: int) -> int:
    """Dzieli korpus, liczy embeddingi i zapisuje indeks. Zwraca liczbę fragmentów."""
    text = CORPUS.read_text(encoding="utf-8")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        add_start_index=True,   # w metadanych: od którego znaku zaczyna się fragment
    )
    chunks = splitter.split_documents([Document(page_content=text)])

    store = InMemoryVectorStore(embeddings())
    for i in range(0, len(chunks), 64):   # partiami, żeby widzieć postęp
        store.add_documents(chunks[i : i + 64])
        print(f"\r   Osadzono {min(i + 64, len(chunks))}/{len(chunks)}", end="", flush=True)
    print()
    store.dump(str(index_path(chunk_size, overlap)))   # wektory + teksty do pliku JSON
    return len(chunks)


@lru_cache  # każdy wariant wczytujemy z dysku tylko raz
def load_index(chunk_size: int, overlap: int) -> InMemoryVectorStore:
    path = index_path(chunk_size, overlap)
    if not path.exists():
        raise FileNotFoundError(
            f"Brak indeksu {path.name}. Zbuduj go: "
            f"python index.py --chunk-size {chunk_size} --overlap {overlap}"
        )
    return InMemoryVectorStore.load(str(path), embeddings())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Budowa indeksu")
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--overlap", type=int, default=200)
    args = parser.parse_args()

    print(f"Indeksowanie: {index_path(args.chunk_size, args.overlap).name}")
    start = time.perf_counter()
    count = build_index(args.chunk_size, args.overlap)
    print(f"Gotowe: {count} fragmentów w {time.perf_counter() - start:.0f} s")
