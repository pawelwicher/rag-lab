"""Dane krążące w grafie. Zwykłe słowniki – łatwe do wysłania jako JSON."""
from typing import Annotated, NotRequired, TypedDict


class Chunk(TypedDict):
    """Fragment znaleziony w indeksie."""
    id: str
    text: str
    start_index: int      # pozycja w korpusie (znak, od którego zaczyna się fragment)
    similarity: float     # najlepsze podobieństwo do któregoś z zapytań (0–1)
    score: float          # wynik, według którego ustalono kolejność (zależy od fuzji)
    found_by: list[str]   # gdzie go znaleziono: "q2#3" = zapytanie q2, pozycja 3
    relevant: NotRequired[bool]   # ocena gradera (tylko gdy grade=True)


class Budget(TypedDict):
    """Jak kontekst zmieścił się w oknie modelu (szacunek przed wywołaniem modelu)."""
    limit: int      # ile tokenów mogą zająć fragmenty
    overhead: int   # ile zajmuje reszta promptu (instrukcje + pytanie)
    used: int       # ile zajęły wybrane fragmenty
    dropped: int    # ile fragmentów odrzucono, bo się nie zmieściły


class Usage(TypedDict):
    """Użycie modelu czatu w jednym węźle."""
    llm_calls: int
    input_tokens: int
    output_tokens: int


def add_timings(left: dict[str, float], right: dict[str, float]) -> dict[str, float]:
    """Reducer: sumuje czasy węzłów (węzeł wykonany dwa razy – np. po ponowieniu – sumuje się)."""
    merged = dict(left or {})
    for node, seconds in right.items():
        merged[node] = merged.get(node, 0.0) + seconds
    return merged


def add_usage(left: dict[str, Usage], right: dict[str, Usage]) -> dict[str, Usage]:
    """Reducer: sumuje wywołania i tokeny modelu w każdym węźle."""
    merged = {node: dict(usage) for node, usage in (left or {}).items()}
    for node, usage in right.items():
        current = merged.setdefault(node, {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0})
        for key, value in usage.items():
            current[key] += value
    return merged


class LabState(TypedDict, total=False):
    """Stan grafu lab. Na wejściu question (i opcjonalnie label), resztę dopisują węzły."""
    question: str
    label: str                    # opis przebiegu do historii, np. nazwa presetu

    queries: list[str]            # transform_query / retry_search: zapytania do wyszukania
    attempts: int                 # retry_search: ile razy ponowiono wyszukiwanie
    rankings: list[list[Chunk]]   # retrieve: wyniki osobno dla każdego zapytania
    context: list[Chunk]          # fuse → grade_context → fit_context: to dostaje model
    rejected: list[Chunk]         # grade_context: fragmenty odrzucone przez gradera
    budget: Budget                # fit_context
    answer: str                   # generate
    run_id: str                   # record_run: id w historii przebiegów

    # Pomiary. Pola z reducerem: nowa wartość nie nadpisuje starej, tylko jest
    # z nią sumowana – każdy węzeł dopisuje swój wpis.
    timings: Annotated[dict[str, float], add_timings]   # węzeł → sekundy
    usage: Annotated[dict[str, Usage], add_usage]       # węzeł → wywołania i tokeny
