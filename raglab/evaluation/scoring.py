"""Metryki wyszukiwania i agregaty – czyste funkcje, bez modelu i bazy."""
from statistics import mean
from typing import TypedDict

from raglab.pipeline.state import Chunk

# Ile znaków fragment musi mieć wspólnych ze źródłem, żeby uznać go za trafny.
# Sama zakładka między fragmentami (np. 20 znaków nagłówka) się nie liczy.
MIN_OVERLAP = 100


class Span(TypedDict):
    """Zakres znaków w korpusie, w którym jest odpowiedź."""
    start: int
    end: int


class RetrievalMetrics(TypedDict):
    hit: bool                # czy którykolwiek fragment kontekstu trafia w źródło
    reciprocal_rank: float   # 1 / pozycja pierwszego trafnego fragmentu (0, gdy brak)
    recall: float            # jaka część źródeł została trafiona


def overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    """Liczba wspólnych znaków dwóch zakresów [start, end)."""
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def covers(chunk: Chunk, source: Span) -> bool:
    """Czy fragment trafia w źródło: wspólne co najmniej MIN_OVERLAP znaków,
    a przy krótkim źródle – co najmniej jego połowa."""
    chunk_end = chunk["start_index"] + len(chunk["text"])
    needed = min(MIN_OVERLAP, max(1, (source["end"] - source["start"]) // 2))
    return overlap(chunk["start_index"], chunk_end, source["start"], source["end"]) >= needed


def retrieval_metrics(context: list[Chunk], sources: list[Span]) -> RetrievalMetrics:
    """Jak dobrze kontekst (to, co dostał model) pokrywa źródła odpowiedzi."""
    relevant_positions = [
        position for position, chunk in enumerate(context, 1)
        if any(covers(chunk, source) for source in sources)
    ]
    hit_sources = sum(1 for s in sources if any(covers(c, s) for c in context))
    return RetrievalMetrics(
        hit=bool(relevant_positions),
        reciprocal_rank=1 / relevant_positions[0] if relevant_positions else 0.0,
        recall=hit_sources / len(sources) if sources else 0.0,
    )


def aggregate(results: list[dict]) -> dict[str, dict]:
    """Średnie na preset, w kolejności pierwszego pojawienia się presetu.

    accuracy liczymy tylko z wyników ocenionych przez sędziego (correct nie jest None);
    gdy żadnego nie oceniono – None.
    """
    by_preset: dict[str, list[dict]] = {}
    for result in results:
        by_preset.setdefault(result["preset"], []).append(result)

    summary = {}
    for name, rows in by_preset.items():
        judged = [r["correct"] for r in rows if r["correct"] is not None]
        summary[name] = {
            "n": len(rows),
            "hit_rate": mean(float(r["hit"]) for r in rows),
            "mrr": mean(r["reciprocal_rank"] for r in rows),
            "recall": mean(r["recall"] for r in rows),
            "judged": len(judged),
            "accuracy": mean(float(c) for c in judged) if judged else None,
            "avg_seconds": mean(r["seconds"] for r in rows),
            "avg_llm_calls": mean(r["llm_calls"] for r in rows),
            "avg_input_tokens": mean(r["input_tokens"] for r in rows),
            "avg_output_tokens": mean(r["output_tokens"] for r in rows),
        }
    return summary
