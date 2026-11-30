"""Połączenie z Postgresem i schemat tabel aplikacji.

Indeksy (tabele chunks_*) tworzy i obsługuje langchain-postgres – patrz store.py.
Tutaj są tabele samej aplikacji: historia przebiegów, zbiory testowe i ewaluacje.
Schemat zakładamy przy pierwszym użyciu (CREATE TABLE IF NOT EXISTS).
"""
from functools import lru_cache

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Engine,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    Table,
    Text,
    Uuid,
    create_engine,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB

from raglab.settings import settings


class DatabaseUnavailableError(RuntimeError):
    """Nie da się połączyć z bazą (zwykle: kontener nie działa)."""


metadata = MetaData()

# Każdy przebieg grafu lab: pytanie, ustawienia, wyniki i pomiary.
runs = Table(
    "lab_runs", metadata,
    Column("id", Uuid, primary_key=True, server_default=text("gen_random_uuid()")),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("label", Text),                       # np. nazwa presetu albo "eval:basic"
    Column("question", Text, nullable=False),
    Column("config", JSONB, nullable=False),     # PipelineConfig
    Column("queries", JSONB, nullable=False),
    Column("context", JSONB, nullable=False),    # fragmenty, które dostał model
    Column("rejected", JSONB, nullable=False),   # fragmenty odrzucone przez gradera
    Column("answer", Text, nullable=False),
    Column("budget", JSONB),
    Column("timings", JSONB, nullable=False),
    Column("usage", JSONB, nullable=False),
)

datasets = Table(
    "lab_datasets", metadata,
    Column("id", Uuid, primary_key=True, server_default=text("gen_random_uuid()")),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("name", Text, nullable=False, unique=True),
    Column("description", Text),
)

# Pytanie testowe. sources = zakresy znaków w korpusie [{start, end}], w których
# jest odpowiedź. Zakresy, a nie id fragmentów – dzięki temu ten sam zbiór działa
# dla każdego wariantu indeksu (inny chunking = inne fragmenty, te same znaki).
dataset_items = Table(
    "lab_dataset_items", metadata,
    Column("id", Uuid, primary_key=True, server_default=text("gen_random_uuid()")),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("dataset_id", Uuid, ForeignKey("lab_datasets.id", ondelete="CASCADE"), nullable=False),
    Column("question", Text, nullable=False),
    Column("reference_answer", Text),
    Column("sources", JSONB, nullable=False),
    Column("origin", Text, nullable=False),      # "synthetic" albo "manual"
)

evaluations = Table(
    "lab_evaluations", metadata,
    Column("id", Uuid, primary_key=True, server_default=text("gen_random_uuid()")),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("finished_at", DateTime(timezone=True)),
    Column("dataset_id", Uuid, ForeignKey("lab_datasets.id", ondelete="CASCADE"), nullable=False),
    Column("configs", JSONB, nullable=False),    # {nazwa presetu: PipelineConfig}
    Column("judge", Boolean, nullable=False),
    Column("status", Text, nullable=False),      # running / done / failed
    Column("summary", JSONB),                    # agregaty na preset
)

evaluation_results = Table(
    "lab_evaluation_results", metadata,
    Column("id", Uuid, primary_key=True, server_default=text("gen_random_uuid()")),
    Column("evaluation_id", Uuid, ForeignKey("lab_evaluations.id", ondelete="CASCADE"),
           nullable=False),
    Column("item_id", Uuid, ForeignKey("lab_dataset_items.id", ondelete="CASCADE"),
           nullable=False),
    Column("preset", Text, nullable=False),
    Column("run_id", Uuid, ForeignKey("lab_runs.id", ondelete="SET NULL")),
    Column("hit", Boolean, nullable=False),
    Column("reciprocal_rank", Float, nullable=False),
    Column("recall", Float, nullable=False),
    Column("correct", Boolean),                  # None = bez oceny sędziego
    Column("judge_reason", Text),
    Column("seconds", Float, nullable=False),
    Column("llm_calls", Integer, nullable=False),
    Column("input_tokens", Integer, nullable=False),
    Column("output_tokens", Integer, nullable=False),
)


@lru_cache
def engine() -> Engine:
    """Synchroniczne połączenie z bazą (pula połączeń SQLAlchemy)."""
    return create_engine(settings.database_url, pool_pre_ping=True)


@lru_cache
def ensure_schema() -> Engine:
    """Zakłada brakujące tabele aplikacji i zwraca połączenie. Raz na proces."""
    try:
        metadata.create_all(engine())
    except Exception as e:  # noqa: BLE001
        raise DatabaseUnavailableError(
            f"Brak połączenia z bazą ({settings.database_url}). Uruchom: docker compose up -d"
        ) from e
    return engine()
