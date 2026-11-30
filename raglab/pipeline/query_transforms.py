"""Techniki przekształcania pytania – rejestr.

Każda technika to funkcja (pytanie, ustawienia) → lista zapytań, w której
pierwsze jest zawsze oryginalne pytanie (q0). Nowa technika = nowa funkcja
+ wpis w QUERY_TRANSFORMS. Węzeł grafu i walidacja ustawień same ją zobaczą.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from raglab.models import chat_model
from raglab.pipeline.prompts import MULTI_QUERY_PROMPT

if TYPE_CHECKING:  # tylko dla podpowiedzi typów – unika importu cyklicznego z config.py
    from raglab.pipeline.config import PipelineConfig

log = logging.getLogger(__name__)

QueryTransform = Callable[[str, "PipelineConfig"], list[str]]


def no_transform(question: str, cfg: PipelineConfig) -> list[str]:
    """Bez przekształcenia – szukamy samym pytaniem (basic RAG)."""
    return [question]


class _Queries(BaseModel):
    """Kształt odpowiedzi modelu dla multi-query (structured output)."""
    queries: list[str] = Field(description="Alternatywne wersje pytania użytkownika")


def multi_query(question: str, cfg: PipelineConfig) -> list[str]:
    """Pytanie + n_queries jego wersji wygenerowanych przez model (krok 5).

    Gdy model zwróci coś niepoprawnego, zostaje samo pytanie – potok działa
    dalej jak basic, zamiast się wysypać.
    """
    prompt = MULTI_QUERY_PROMPT.invoke({"question": question, "n": cfg.n_queries})
    try:
        result = chat_model().with_structured_output(_Queries).invoke(prompt)
    except Exception as e:  # noqa: BLE001 – mały model czasem zwróci niepoprawny JSON
        log.warning("Nie udało się wygenerować wersji pytania (%s) – szukam samym pytaniem.", e)
        return [question]
    alternatives = [q.strip() for q in result.queries if q.strip()]
    return [question] + alternatives[: cfg.n_queries]


QUERY_TRANSFORMS: dict[str, QueryTransform] = {
    "none": no_transform,
    "multi_query": multi_query,
}
