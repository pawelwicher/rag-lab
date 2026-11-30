"""Dane krążące w grafie. Zwykłe słowniki – łatwe do wysłania jako JSON (krok 9)."""
import operator
from typing import Annotated, TypedDict


class Chunk(TypedDict):
    """Fragment znaleziony w indeksie."""
    id: str
    text: str
    start_index: int      # pozycja w korpusie (znak, od którego zaczyna się fragment)
    similarity: float     # najlepsze podobieństwo do któregoś z zapytań (0–1)
    score: float          # wynik, według którego ustalono kolejność (zależy od fuzji)
    found_by: list[str]   # gdzie go znaleziono: "q2#3" = zapytanie q2, pozycja 3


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


class LabState(TypedDict, total=False):
    """Stan grafu. Na starcie jest tylko question, resztę dopisują kolejne węzły.

    total=False: żadne pole nie jest wymagane od początku.
    """
    question: str
    queries: list[str]            # transform_query: pytanie i jego wersje (q0 = oryginał)
    rankings: list[list[Chunk]]   # retrieve: wyniki osobno dla każdego zapytania
    context: list[Chunk]          # fuse: połączone i przycięte do top; fit_context: do budżetu
    budget: Budget                # fit_context
    answer: str                   # generate: odpowiedź z przypisami

    # Pomiary (krok 8). Pola z reducerem: nowa wartość nie nadpisuje starej, tylko
    # jest z nią łączona (dict | dict) – każdy węzeł dopisuje swój wpis.
    timings: Annotated[dict[str, float], operator.or_]   # węzeł → sekundy
    usage: Annotated[dict[str, Usage], operator.or_]     # węzeł → wywołania i tokeny
