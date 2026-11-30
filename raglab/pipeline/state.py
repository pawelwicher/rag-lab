"""Dane krążące w grafie. Zwykłe słowniki – łatwe do wysłania jako JSON (krok 9)."""
from typing import TypedDict


class Chunk(TypedDict):
    """Fragment znaleziony w indeksie."""
    id: str
    text: str
    start_index: int      # pozycja w korpusie (znak, od którego zaczyna się fragment)
    similarity: float     # najlepsze podobieństwo do któregoś z zapytań (0–1)
    score: float          # wynik, według którego ustalono kolejność (zależy od fuzji)
    found_by: list[str]   # gdzie go znaleziono: "q2#3" = zapytanie q2, pozycja 3


class LabState(TypedDict, total=False):
    """Stan grafu. Na starcie jest tylko question, resztę dopisują kolejne węzły.

    total=False: żadne pole nie jest wymagane od początku.
    """
    question: str
    queries: list[str]            # transform_query: pytanie i jego wersje (q0 = oryginał)
    rankings: list[list[Chunk]]   # retrieve: wyniki osobno dla każdego zapytania
    context: list[Chunk]          # fuse: połączone i przycięte – to dostaje model
    answer: str                   # generate: odpowiedź z przypisami
