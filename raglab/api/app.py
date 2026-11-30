"""REST API dla frontendu.

Serwer LangGraph (`langgraph dev`) obsługuje grafy: uruchamianie, streaming,
wątki. Ta aplikacja dokłada obok trasy na dane, które grafy tworzą albo czytają:
opcje i presety, indeksy, historię przebiegów, zbiory testowe i ewaluacje.
Wszystkie trasy mają prefiks /lab, żeby nie kolidować z trasami serwera
(np. /docs, /threads, /runs).

Długie zadania (budowa indeksu, generowanie zbioru, ewaluacja) to grafy –
frontend uruchamia je przez SDK LangGraph i dostaje postęp ze streamu "custom".
"""
from dataclasses import asdict
from uuid import UUID

from fastapi import APIRouter, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, model_validator

from raglab import repository
from raglab.db import DatabaseUnavailableError
from raglab.indexing import corpus_text
from raglab.pipeline.config import PRESET_DESCRIPTIONS, PRESETS, PipelineConfig, preset
from raglab.pipeline.fusion import FUSIONS
from raglab.pipeline.query_transforms import QUERY_TRANSFORMS
from raglab.settings import settings
from raglab.store import IndexNotFoundError, drop_index, list_indexes

app = FastAPI(title="RAG Lab API")
router = APIRouter(prefix="/lab")

MAX_EXCERPT = 20_000  # najdłuższy fragment korpusu zwracany jednym żądaniem


@app.exception_handler(DatabaseUnavailableError)
def _database_unavailable(request: Request, exc: DatabaseUnavailableError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(IndexNotFoundError)
def _index_not_found(request: Request, exc: IndexNotFoundError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": str(exc)})


def _not_found(what: str) -> HTTPException:
    return HTTPException(status_code=404, detail=f"Nie ma {what}.")


# ---------------------------------------------------------------------------
# Modele żądań
# ---------------------------------------------------------------------------

class DatasetIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str | None = None


class SourceIn(BaseModel):
    start: int = Field(ge=0)
    end: int = Field(gt=0)

    @model_validator(mode="after")
    def _ordered(self) -> "SourceIn":
        if self.end <= self.start:
            raise ValueError("end musi być większe od start")
        return self


class ItemIn(BaseModel):
    question: str = Field(min_length=1)
    reference_answer: str | None = None
    sources: list[SourceIn] = Field(min_length=1)


# ---------------------------------------------------------------------------
# Opcje
# ---------------------------------------------------------------------------

@router.get("/options")
def options() -> dict:
    """Wszystko, czego frontend potrzebuje do zbudowania formularza ustawień."""
    return {
        "defaults": asdict(PipelineConfig()),
        "presets": {
            name: {"description": PRESET_DESCRIPTIONS.get(name, ""), "config": asdict(preset(name))}
            for name in PRESETS
        },
        "query_transforms": list(QUERY_TRANSFORMS),
        "fusions": list(FUSIONS),
        "models": {"chat": settings.chat_model, "embeddings": settings.embed_model},
        "num_ctx": settings.num_ctx,
        "answer_reserve": settings.answer_reserve,
    }


# ---------------------------------------------------------------------------
# Indeksy
# ---------------------------------------------------------------------------

@router.get("/indexes")
def indexes() -> list[dict]:
    return list_indexes()


@router.delete("/indexes/{table}", status_code=204)
def delete_index(table: str) -> Response:
    try:
        drop_index(table)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return Response(status_code=204)


# ---------------------------------------------------------------------------
# Korpus
# ---------------------------------------------------------------------------

@router.get("/corpus")
def corpus_excerpt(start: int = Query(ge=0), end: int = Query(gt=0)) -> dict:
    """Fragment korpusu [start, end) – np. do pokazania źródła pytania testowego."""
    text = corpus_text()
    if end <= start or end - start > MAX_EXCERPT:
        raise HTTPException(status_code=400,
                            detail=f"Zakres musi mieć od 1 do {MAX_EXCERPT} znaków.")
    if start >= len(text):
        raise HTTPException(status_code=400, detail=f"Korpus ma {len(text)} znaków.")
    return {"start": start, "end": min(end, len(text)), "text": text[start:end]}


# ---------------------------------------------------------------------------
# Historia przebiegów
# ---------------------------------------------------------------------------

@router.get("/runs")
def runs(limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)) -> list[dict]:
    return repository.list_runs(limit=limit, offset=offset)


@router.get("/runs/{run_id}")
def run(run_id: UUID) -> dict:
    found = repository.get_run(run_id)
    if found is None:
        raise _not_found("takiego przebiegu")
    return found


# ---------------------------------------------------------------------------
# Zbiory testowe
# ---------------------------------------------------------------------------

@router.get("/datasets")
def datasets() -> list[dict]:
    return repository.list_datasets()


@router.post("/datasets", status_code=201)
def create_dataset(body: DatasetIn) -> dict:
    try:
        return repository.create_dataset(body.name, body.description)
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e


@router.get("/datasets/{dataset_id}")
def dataset(dataset_id: UUID) -> dict:
    found = repository.get_dataset(dataset_id)
    if found is None:
        raise _not_found("takiego zbioru")
    return found


@router.delete("/datasets/{dataset_id}", status_code=204)
def delete_dataset(dataset_id: UUID) -> Response:
    if not repository.delete_dataset(dataset_id):
        raise _not_found("takiego zbioru")
    return Response(status_code=204)


@router.post("/datasets/{dataset_id}/items", status_code=201)
def add_item(dataset_id: UUID, body: ItemIn) -> dict:
    if repository.get_dataset(dataset_id) is None:
        raise _not_found("takiego zbioru")
    return repository.add_item(
        dataset_id, body.question, body.reference_answer,
        [source.model_dump() for source in body.sources], origin="manual",
    )


@router.delete("/datasets/{dataset_id}/items/{item_id}", status_code=204)
def delete_item(dataset_id: UUID, item_id: UUID) -> Response:
    if not repository.delete_item(dataset_id, item_id):
        raise _not_found("takiego pytania w tym zbiorze")
    return Response(status_code=204)


# ---------------------------------------------------------------------------
# Ewaluacje
# ---------------------------------------------------------------------------

@router.get("/evaluations")
def evaluations() -> list[dict]:
    return repository.list_evaluations()


@router.get("/evaluations/{evaluation_id}")
def evaluation(evaluation_id: UUID) -> dict:
    found = repository.get_evaluation(evaluation_id)
    if found is None:
        raise _not_found("takiej ewaluacji")
    return found


app.include_router(router)
