"""Indeksy w Postgresie z pgvector: nazwy, tworzenie, otwieranie, lista, usuwanie.

Każdy wariant indeksu (model embeddingów + parametry podziału) to osobna tabela,
np. chunks_bge_m3_c1000_o200. Funkcje rzucają wyjątki zamiast kończyć program –
o tym, co pokazać użytkownikowi, decyduje skrypt albo API, które je wywołało.
"""
import asyncio
import re
from functools import lru_cache
from threading import Thread
from typing import TypedDict

from langchain_postgres import PGEngine, PGVectorStore
from sqlalchemy import inspect, text
from sqlalchemy.ext.asyncio import create_async_engine

from raglab import models
from raglab.db import DatabaseUnavailableError, engine
from raglab.settings import settings

TABLE_PATTERN = re.compile(r"^chunks_(?P<model>[a-z0-9_]+)_c(?P<chunk_size>\d+)_o(?P<overlap>\d+)$")


class IndexNotFoundError(LookupError):
    """Nie ma tabeli dla żądanego wariantu indeksu."""


class IndexInfo(TypedDict):
    table: str
    model: str          # model embeddingów (w postaci z nazwy tabeli)
    chunk_size: int
    overlap: int
    chunks: int         # liczba fragmentów
    usable: bool        # czy pasuje do bieżącego EMBED_MODEL


def model_slug(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")


def table_name(chunk_size: int, overlap: int) -> str:
    """Nazwa tabeli dla wariantu indeksu.

    Model embeddingów jest w nazwie, bo wektory z różnych modeli mają różne
    wymiary i nie są ze sobą porównywalne.
    """
    return f"chunks_{model_slug(settings.embed_model)}_c{chunk_size}_o{overlap}"


@lru_cache
def _pg_engine() -> PGEngine:
    """Pula połączeń dla PGVectorStore, który działa asynchronicznie w osobnym wątku.

    Pętlę zdarzeń tworzymy sami jako SelectorEventLoop, bo psycopg w trybie async
    nie działa z domyślną pętlą Windowsa (ProactorEventLoop).
    """
    loop = asyncio.SelectorEventLoop()
    Thread(target=loop.run_forever, daemon=True).start()
    return PGEngine.from_engine(create_async_engine(settings.database_url), loop=loop)


def _table_names() -> list[str]:
    try:
        return inspect(engine()).get_table_names()
    except Exception as e:  # noqa: BLE001
        raise DatabaseUnavailableError(
            f"Brak połączenia z bazą ({settings.database_url}). Uruchom: docker compose up -d"
        ) from e


def list_indexes() -> list[IndexInfo]:
    """Wszystkie warianty indeksu w bazie."""
    current = model_slug(settings.embed_model)
    result: list[IndexInfo] = []
    names = sorted(_table_names())
    with engine().connect() as conn:
        for name in names:
            match = TABLE_PATTERN.match(name)
            if not match:
                continue
            result.append(IndexInfo(
                table=name,
                model=match["model"],
                chunk_size=int(match["chunk_size"]),
                overlap=int(match["overlap"]),
                chunks=conn.execute(text(f'SELECT count(*) FROM "{name}"')).scalar_one(),
                usable=match["model"] == current,
            ))
    return result


@lru_cache
def open_index(chunk_size: int, overlap: int) -> PGVectorStore:
    """Otwiera istniejący indeks. Pamiętany – kolejne wywołania zwracają ten sam obiekt."""
    name = table_name(chunk_size, overlap)
    if name not in _table_names():
        raise IndexNotFoundError(
            f"Nie ma indeksu {name}. Zbuduj go: "
            f"python scripts/build_index.py --chunk-size {chunk_size} --overlap {overlap}"
        )
    return PGVectorStore.create_sync(
        engine=_pg_engine(), table_name=name, embedding_service=models.embeddings()
    )


def create_index(chunk_size: int, overlap: int, reset: bool = False) -> PGVectorStore:
    """Zakłada pustą tabelę dla wariantu indeksu i zwraca magazyn do zapisu.

    reset=True usuwa istniejącą tabelę. Bez tego istniejąca tabela to błąd –
    ponowne dopisanie tych samych fragmentów zrobiłoby duplikaty.
    """
    name = table_name(chunk_size, overlap)
    if name in _table_names() and not reset:
        raise FileExistsError(f"Indeks {name} już istnieje (reset buduje go od nowa).")
    vector_size = len(models.embeddings().embed_query("wymiar"))  # bge-m3 → 1024
    _pg_engine().init_vectorstore_table(
        table_name=name, vector_size=vector_size, overwrite_existing=reset
    )
    open_index.cache_clear()  # stary obiekt mógł wskazywać na usuniętą tabelę
    return PGVectorStore.create_sync(
        engine=_pg_engine(), table_name=name, embedding_service=models.embeddings()
    )


def drop_index(table: str) -> None:
    """Usuwa wariant indeksu. Nazwa musi pasować do wzorca chunks_…_c…_o…"""
    if not TABLE_PATTERN.match(table):
        raise ValueError(f"To nie jest nazwa indeksu: {table!r}")
    if table not in _table_names():
        raise IndexNotFoundError(f"Nie ma indeksu {table}.")
    with engine().begin() as conn:
        conn.execute(text(f'DROP TABLE "{table}"'))
    open_index.cache_clear()


def all_chunks(chunk_size: int, overlap: int) -> list[dict]:
    """Wszystkie fragmenty wariantu indeksu jako {text, start, end}, w kolejności w korpusie."""
    name = table_name(chunk_size, overlap)
    if name not in _table_names():
        raise IndexNotFoundError(f"Nie ma indeksu {name}.")
    with engine().connect() as conn:
        rows = conn.execute(text(
            f"SELECT content, (langchain_metadata->>'start_index')::int AS start "
            f'FROM "{name}" ORDER BY start'
        )).all()
    return [{"text": row.content, "start": row.start, "end": row.start + len(row.content)}
            for row in rows]
