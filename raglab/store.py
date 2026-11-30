"""Indeksy w Postgresie z pgvector: nazwy tabel, tworzenie, otwieranie, lista.

Każdy wariant indeksu (model embeddingów + parametry podziału) to osobna tabela,
np. chunks_bge_m3_c1000_o200. Funkcje rzucają wyjątki zamiast kończyć program –
o tym, co pokazać użytkownikowi, decyduje skrypt, który je wywołał.
"""
import asyncio
import re
from functools import lru_cache
from threading import Thread

from langchain_postgres import PGEngine, PGVectorStore
from sqlalchemy import Engine, create_engine, inspect, text
from sqlalchemy.ext.asyncio import create_async_engine

from raglab.models import embeddings
from raglab.settings import settings


class DatabaseUnavailableError(RuntimeError):
    """Nie da się połączyć z bazą (zwykle: kontener nie działa)."""


class IndexNotFoundError(LookupError):
    """Nie ma tabeli dla żądanego wariantu indeksu."""


def table_name(chunk_size: int, overlap: int) -> str:
    """Nazwa tabeli dla wariantu indeksu.

    Model embeddingów jest w nazwie, bo wektory z różnych modeli mają różne
    wymiary i nie są ze sobą porównywalne (krok 3).
    """
    model = re.sub(r"[^a-z0-9]+", "_", settings.embed_model.lower()).strip("_")
    return f"chunks_{model}_c{chunk_size}_o{overlap}"


@lru_cache
def _admin() -> Engine:
    """Zwykłe, synchroniczne połączenie do drobnych zapytań (czy tabela istnieje itp.)."""
    return create_engine(settings.database_url)


@lru_cache
def _pg_engine() -> PGEngine:
    """Pula połączeń dla PGVectorStore, który działa asynchronicznie w osobnym wątku.

    Pętlę zdarzeń tworzymy sami jako SelectorEventLoop, bo psycopg w trybie async
    nie działa z domyślną pętlą Windowsa (ProactorEventLoop).
    """
    loop = asyncio.SelectorEventLoop()
    Thread(target=loop.run_forever, daemon=True).start()
    return PGEngine.from_engine(create_async_engine(settings.database_url), loop=loop)


def _table_exists(name: str) -> bool:
    try:
        return inspect(_admin()).has_table(name)
    except Exception as e:  # noqa: BLE001
        raise DatabaseUnavailableError(
            f"Brak połączenia z bazą ({settings.database_url}). "
            f"Uruchom: docker compose up -d"
        ) from e


def list_indexes() -> list[tuple[str, int]]:
    """Wszystkie warianty indeksu w bazie: (nazwa tabeli, liczba fragmentów)."""
    try:
        names = [t for t in inspect(_admin()).get_table_names() if t.startswith("chunks_")]
    except Exception as e:  # noqa: BLE001
        raise DatabaseUnavailableError(f"Brak połączenia z bazą ({settings.database_url})") from e
    with _admin().connect() as conn:
        return [
            (name, conn.execute(text(f'SELECT count(*) FROM "{name}"')).scalar())
            for name in sorted(names)
        ]


@lru_cache
def open_index(chunk_size: int, overlap: int) -> PGVectorStore:
    """Otwiera istniejący indeks. Pamiętany – kolejne wywołania zwracają ten sam obiekt."""
    name = table_name(chunk_size, overlap)
    if not _table_exists(name):
        raise IndexNotFoundError(
            f"Nie ma indeksu {name}. Zbuduj go: "
            f"python scripts/build_index.py --chunk-size {chunk_size} --overlap {overlap}"
        )
    return PGVectorStore.create_sync(
        engine=_pg_engine(), table_name=name, embedding_service=embeddings()
    )


def create_index(chunk_size: int, overlap: int, reset: bool = False) -> PGVectorStore:
    """Zakłada pustą tabelę dla wariantu indeksu i zwraca magazyn do zapisu.

    reset=True usuwa istniejącą tabelę. Bez tego istniejąca tabela to błąd –
    ponowne dopisanie tych samych fragmentów zrobiłoby duplikaty.
    """
    name = table_name(chunk_size, overlap)
    if _table_exists(name) and not reset:
        raise FileExistsError(f"Indeks {name} już istnieje (--reset buduje go od nowa).")
    vector_size = len(embeddings().embed_query("wymiar"))  # zależy od modelu: bge-m3 → 1024
    _pg_engine().init_vectorstore_table(
        table_name=name, vector_size=vector_size, overwrite_existing=reset
    )
    open_index.cache_clear()  # stary obiekt mógł wskazywać na usuniętą tabelę
    return PGVectorStore.create_sync(
        engine=_pg_engine(), table_name=name, embedding_service=embeddings()
    )
