"""Łączenie rankingów z kilku zapytań w jeden – rejestr (kroki 5–6).

Każdy sposób to funkcja (rankingi, ustawienia) → lista fragmentów od najlepszego,
bez duplikatów. Dla jednego rankingu obie zwracają go w niezmienionej kolejności,
więc basic nie potrzebuje specjalnego przypadku.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from raglab.pipeline.state import Chunk

if TYPE_CHECKING:
    from raglab.pipeline.config import PipelineConfig

Fusion = Callable[[list[list[Chunk]], "PipelineConfig"], list[Chunk]]


def merge(rankings: list[list[Chunk]]) -> dict[str, Chunk]:
    """Każdy fragment raz (w kolejności pierwszego pojawienia się).

    found_by łączy wszystkie miejsca, w których go znaleziono, a similarity
    to najlepsze podobieństwo. Zwraca kopie – rankingi wejściowe zostają nietknięte.
    """
    merged: dict[str, Chunk] = {}
    for ranking in rankings:
        for chunk in ranking:
            if chunk["id"] not in merged:
                merged[chunk["id"]] = {**chunk, "found_by": list(chunk["found_by"])}
            else:
                seen = merged[chunk["id"]]
                seen["found_by"] += chunk["found_by"]
                seen["similarity"] = max(seen["similarity"], chunk["similarity"])
    return merged


def max_similarity(rankings: list[list[Chunk]], cfg: PipelineConfig) -> list[Chunk]:
    """Kolejność według najlepszego podobieństwa (krok 5)."""
    chunks = [{**c, "score": c["similarity"]} for c in merge(rankings).values()]
    return sorted(chunks, key=lambda c: c["score"], reverse=True)


def reciprocal_rank_fusion(rankings: list[list[Chunk]], cfg: PipelineConfig) -> list[Chunk]:
    """Reciprocal Rank Fusion (krok 6): wynik = suma 1 / (rrf_k + pozycja).

    Liczą się tylko pozycje, nie wartości podobieństwa, a fragment znaleziony przez
    kilka zapytań dostaje kilka składników sumy. Duplikat w tym samym rankingu
    liczy się raz. Przy remisie wygrywa fragment, który pojawił się wcześniej
    (sorted() jest stabilne).
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for position, chunk in enumerate(ranking, 1):
            if chunk["id"] in seen:
                continue
            seen.add(chunk["id"])
            scores[chunk["id"]] = scores.get(chunk["id"], 0.0) + 1 / (cfg.rrf_k + position)
    chunks = [{**c, "score": scores[c["id"]]} for c in merge(rankings).values()]
    return sorted(chunks, key=lambda c: c["score"], reverse=True)


FUSIONS: dict[str, Fusion] = {
    "max": max_similarity,
    "rrf": reciprocal_rank_fusion,
}
