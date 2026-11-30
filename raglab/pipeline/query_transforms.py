"""Techniki przekształcania pytania – rejestr.

Każda technika to funkcja (pytanie, ustawienia) → lista zapytań, którymi szukamy
w indeksie (q0, q1, …). Nowa technika = nowa funkcja + wpis w QUERY_TRANSFORMS;
węzeł grafu, walidacja ustawień i API same ją zobaczą.

Gdy model zawiedzie, każda technika wraca do samego pytania – potok działa
dalej jak basic, zamiast się wysypać.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from raglab import models
from raglab.pipeline.prompts import HYDE_PROMPT, MULTI_QUERY_PROMPT, REWRITE_PROMPT

if TYPE_CHECKING:  # tylko dla podpowiedzi typów – unika importu cyklicznego z config.py
    from raglab.pipeline.config import PipelineConfig

log = logging.getLogger(__name__)

QueryTransform = Callable[[str, "PipelineConfig"], list[str]]


def _generate_text(prompt: ChatPromptTemplate, **values: object) -> str | None:
    """Jedno wywołanie modelu, odpowiedź jako czysty tekst (None przy błędzie)."""
    try:
        reply = models.chat_model().invoke(prompt.invoke(values))
    except Exception as e:  # noqa: BLE001
        log.warning("Model nie odpowiedział (%s) – szukam samym pytaniem.", e)
        return None
    text = str(reply.content).strip().strip("\"'„”").strip()
    return text or None


def no_transform(question: str, cfg: PipelineConfig) -> list[str]:
    """Bez przekształcenia – szukamy samym pytaniem (basic RAG)."""
    return [question]


def rewrite(question: str, cfg: PipelineConfig) -> list[str]:
    """Jedno zapytanie przepisane pod wyszukiwarkę: po angielsku, z nazwanymi wprost
    osobami i pojęciami. Pomaga, gdy pytanie jest potoczne albo po polsku."""
    text = _generate_text(REWRITE_PROMPT, question=question)
    return [text] if text else [question]


def hyde(question: str, cfg: PipelineConfig) -> list[str]:
    """HyDE: model pisze hipotetyczny fragment z odpowiedzią i to nim szukamy.

    Fragment podobny do odpowiedzi leży w przestrzeni wektorów bliżej prawdziwych
    fragmentów niż krótkie pytanie – nawet jeśli zawiera błędy merytoryczne.
    """
    text = _generate_text(HYDE_PROMPT, question=question)
    return [text] if text else [question]


class _Queries(BaseModel):
    """Kształt odpowiedzi modelu dla multi-query (structured output)."""
    queries: list[str] = Field(description="Alternatywne wersje pytania użytkownika")


def multi_query(question: str, cfg: PipelineConfig) -> list[str]:
    """Pytanie + n_queries jego wersji wygenerowanych przez model."""
    prompt = MULTI_QUERY_PROMPT.invoke({"question": question, "n": cfg.n_queries})
    try:
        result = models.chat_model().with_structured_output(_Queries).invoke(prompt)
    except Exception as e:  # noqa: BLE001 – mały model czasem zwróci niepoprawny JSON
        log.warning("Nie udało się wygenerować wersji pytania (%s) – szukam samym pytaniem.", e)
        return [question]
    alternatives = [q.strip() for q in result.queries if q.strip()]
    return [question] + alternatives[: cfg.n_queries]


QUERY_TRANSFORMS: dict[str, QueryTransform] = {
    "none": no_transform,
    "rewrite": rewrite,
    "hyde": hyde,
    "multi_query": multi_query,
}
