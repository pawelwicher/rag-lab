"""Wyszukiwanie fragmentów dla listy zapytań (kroki 3 i 5)."""
from __future__ import annotations

from typing import TYPE_CHECKING

from raglab.models import embeddings
from raglab.pipeline.state import Chunk
from raglab.store import open_index

if TYPE_CHECKING:
    from raglab.pipeline.config import PipelineConfig


def search(queries: list[str], cfg: PipelineConfig) -> list[list[Chunk]]:
    """Dla każdego zapytania ranking k najbliższych fragmentów, od najlepszego.

    Wszystkie zapytania zamieniamy na wektory jednym wywołaniem modelu embeddingów,
    potem pytamy bazę osobno dla każdego wektora. Tu – i tylko tu – wyniki z bazy
    (Document, odległość) zamieniają się na Chunk, którym posługuje się reszta potoku.
    """
    store = open_index(cfg.chunk_size, cfg.overlap)
    vectors = embeddings().embed_documents(queries)
    rankings = []
    for query_no, vector in enumerate(vectors):
        results = store.similarity_search_with_score_by_vector(vector, k=cfg.k)
        rankings.append([
            Chunk(
                id=doc.id,
                text=doc.page_content,
                start_index=doc.metadata.get("start_index", -1),
                similarity=1 - distance,   # pgvector zwraca odległość kosinusową
                score=1 - distance,
                found_by=[f"q{query_no}#{position}"],
            )
            for position, (doc, distance) in enumerate(results, 1)
        ])
    return rankings
