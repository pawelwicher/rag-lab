"""Zapis i odczyt danych aplikacji: przebiegi, zbiory testowe, ewaluacje.

Funkcje zwracają zwykłe słowniki gotowe do wysłania jako JSON
(UUID i daty zamienione na tekst).
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from typing import TYPE_CHECKING, Any
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from raglab.db import (
    dataset_items,
    datasets,
    ensure_schema,
    evaluation_results,
    evaluations,
    runs,
)

if TYPE_CHECKING:
    from raglab.pipeline.config import PipelineConfig
    from raglab.pipeline.state import LabState


def _uuid(value: str | UUID) -> UUID:
    return value if isinstance(value, UUID) else UUID(str(value))


def _jsonable(row: Any) -> dict:
    """Wiersz z bazy → słownik z UUID i datami jako tekst."""
    result = {}
    for key, value in dict(row._mapping).items():
        if isinstance(value, UUID):
            value = str(value)
        elif isinstance(value, datetime):
            value = value.isoformat()
        result[key] = value
    return result


def _totals(timings: dict, usage: dict) -> dict:
    return {
        "seconds": sum(timings.values()),
        "llm_calls": sum(u["llm_calls"] for u in usage.values()),
        "input_tokens": sum(u["input_tokens"] for u in usage.values()),
        "output_tokens": sum(u["output_tokens"] for u in usage.values()),
    }


# ---------------------------------------------------------------------------
# Przebiegi grafu lab
# ---------------------------------------------------------------------------

def save_run(state: LabState, cfg: PipelineConfig) -> str:
    """Zapisuje przebieg i zwraca jego id."""
    with ensure_schema().begin() as conn:
        run_id = conn.execute(
            runs.insert().values(
                label=state.get("label"),
                question=state["question"],
                config=asdict(cfg),
                queries=state.get("queries", []),
                context=state.get("context", []),
                rejected=state.get("rejected", []),
                answer=state.get("answer", ""),
                budget=state.get("budget"),
                timings=state.get("timings", {}),
                usage=state.get("usage", {}),
            ).returning(runs.c.id)
        ).scalar_one()
    return str(run_id)


def list_runs(limit: int = 50, offset: int = 0) -> list[dict]:
    """Najnowsze przebiegi – skrót: pytanie, etykieta, ustawienia, sumy pomiarów."""
    query = (
        select(runs.c.id, runs.c.created_at, runs.c.label, runs.c.question,
               runs.c.config, runs.c.timings, runs.c.usage)
        .order_by(runs.c.created_at.desc()).limit(limit).offset(offset)
    )
    with ensure_schema().connect() as conn:
        rows = [_jsonable(row) for row in conn.execute(query)]
    for row in rows:
        row.update(_totals(row.pop("timings"), row.pop("usage")))
    return rows


def get_run(run_id: str | UUID) -> dict | None:
    with ensure_schema().connect() as conn:
        row = conn.execute(select(runs).where(runs.c.id == _uuid(run_id))).first()
    if row is None:
        return None
    result = _jsonable(row)
    result["totals"] = _totals(result["timings"], result["usage"])
    return result


# ---------------------------------------------------------------------------
# Zbiory testowe
# ---------------------------------------------------------------------------

def create_dataset(name: str, description: str | None = None) -> dict:
    try:
        with ensure_schema().begin() as conn:
            row = conn.execute(
                datasets.insert().values(name=name, description=description).returning(datasets)
            ).one()
    except IntegrityError as e:
        raise ValueError(f"Zbiór o nazwie {name!r} już istnieje.") from e
    return _jsonable(row)


def list_datasets() -> list[dict]:
    query = (
        select(datasets, func.count(dataset_items.c.id).label("item_count"))
        .select_from(datasets.outerjoin(dataset_items))
        .group_by(datasets.c.id)
        .order_by(datasets.c.created_at.desc())
    )
    with ensure_schema().connect() as conn:
        return [_jsonable(row) for row in conn.execute(query)]


def get_dataset(dataset_id: str | UUID) -> dict | None:
    """Zbiór razem z pytaniami (w kolejności dodania)."""
    with ensure_schema().connect() as conn:
        row = conn.execute(select(datasets).where(datasets.c.id == _uuid(dataset_id))).first()
        if row is None:
            return None
        items = conn.execute(
            select(dataset_items)
            .where(dataset_items.c.dataset_id == row.id)
            .order_by(dataset_items.c.created_at)
        )
        result = _jsonable(row)
        result["items"] = [_jsonable(item) for item in items]
    return result


def delete_dataset(dataset_id: str | UUID) -> bool:
    with ensure_schema().begin() as conn:
        deleted = conn.execute(datasets.delete().where(datasets.c.id == _uuid(dataset_id)))
    return deleted.rowcount > 0


def add_item(
    dataset_id: str | UUID,
    question: str,
    reference_answer: str | None,
    sources: list[dict],
    origin: str,
) -> dict:
    """Dodaje pytanie testowe. sources: [{"start": …, "end": …}] – zakresy znaków w korpusie."""
    with ensure_schema().begin() as conn:
        row = conn.execute(
            dataset_items.insert().values(
                dataset_id=_uuid(dataset_id), question=question,
                reference_answer=reference_answer, sources=sources, origin=origin,
            ).returning(dataset_items)
        ).one()
    return _jsonable(row)


def delete_item(dataset_id: str | UUID, item_id: str | UUID) -> bool:
    with ensure_schema().begin() as conn:
        deleted = conn.execute(
            dataset_items.delete().where(
                dataset_items.c.id == _uuid(item_id),
                dataset_items.c.dataset_id == _uuid(dataset_id),
            )
        )
    return deleted.rowcount > 0


# ---------------------------------------------------------------------------
# Ewaluacje
# ---------------------------------------------------------------------------

def create_evaluation(dataset_id: str | UUID, configs: dict[str, dict], judge: bool) -> str:
    with ensure_schema().begin() as conn:
        evaluation_id = conn.execute(
            evaluations.insert().values(
                dataset_id=_uuid(dataset_id), configs=configs, judge=judge, status="running",
            ).returning(evaluations.c.id)
        ).scalar_one()
    return str(evaluation_id)


def add_result(evaluation_id: str, item_id: str, preset: str, run_id: str | None,
               **values: Any) -> None:
    """Wynik jednego pytania dla jednego presetu (metryki, ocena sędziego, pomiary)."""
    with ensure_schema().begin() as conn:
        conn.execute(evaluation_results.insert().values(
            evaluation_id=_uuid(evaluation_id), item_id=_uuid(item_id), preset=preset,
            run_id=_uuid(run_id) if run_id else None, **values,
        ))


def finish_evaluation(evaluation_id: str, status: str, summary: dict | None) -> None:
    with ensure_schema().begin() as conn:
        conn.execute(
            evaluations.update()
            .where(evaluations.c.id == _uuid(evaluation_id))
            .values(status=status, summary=summary, finished_at=func.now())
        )


def evaluation_results_for(evaluation_id: str | UUID) -> list[dict]:
    """Wyniki ewaluacji z pytaniami, w kolejności zapisu."""
    query = (
        select(evaluation_results, dataset_items.c.question)
        .join(dataset_items, dataset_items.c.id == evaluation_results.c.item_id)
        .where(evaluation_results.c.evaluation_id == _uuid(evaluation_id))
        .order_by(dataset_items.c.created_at, evaluation_results.c.preset)
    )
    with ensure_schema().connect() as conn:
        return [_jsonable(row) for row in conn.execute(query)]


def list_evaluations() -> list[dict]:
    query = (
        select(evaluations, datasets.c.name.label("dataset_name"))
        .join(datasets, datasets.c.id == evaluations.c.dataset_id)
        .order_by(evaluations.c.created_at.desc())
    )
    with ensure_schema().connect() as conn:
        return [_jsonable(row) for row in conn.execute(query)]


def get_evaluation(evaluation_id: str | UUID) -> dict | None:
    query = (
        select(evaluations, datasets.c.name.label("dataset_name"))
        .join(datasets, datasets.c.id == evaluations.c.dataset_id)
        .where(evaluations.c.id == _uuid(evaluation_id))
    )
    with ensure_schema().connect() as conn:
        row = conn.execute(query).first()
    if row is None:
        return None
    result = _jsonable(row)
    result["results"] = evaluation_results_for(evaluation_id)
    return result
