"""Mieszczenie kontekstu w oknie modelu (krok 8).

Gdy prompt przekroczy num_ctx, Ollama po cichu go przycina – model nie zobaczy
części fragmentów, a nikt się o tym nie dowie. Dlatego przed wywołaniem modelu
szacujemy liczbę tokenów i odrzucamy fragmenty, które się nie mieszczą.
"""
import math

from raglab.pipeline.state import Chunk

# Ostrożny szacunek. Dokładną liczbę zna tylko tokenizer modelu, a Ollama
# nie udostępnia go osobno. Dla angielskiego wychodzi ok. 4 znaków na token,
# dla polskiego ok. 2,5–3 – bierzemy 3, żeby raczej przeszacować niż niedoszacować.
CHARS_PER_TOKEN = 3
# Numer [n] i puste linie między fragmentami.
PER_CHUNK_OVERHEAD = 4


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def fit_to_budget(chunks: list[Chunk], limit: int) -> tuple[list[Chunk], int]:
    """Bierze fragmenty od najlepszego, dopóki mieszczą się w limicie tokenów.

    Zatrzymuje się na pierwszym, który się nie mieści – nie przeskakuje do
    krótszych dalej w rankingu, żeby nie zmieniać kolejności ważności.
    Zwraca (zachowane fragmenty, ile tokenów zajmują).
    """
    kept: list[Chunk] = []
    used = 0
    for chunk in chunks:
        cost = estimate_tokens(chunk["text"]) + PER_CHUNK_OVERHEAD
        if used + cost > limit:
            break
        kept.append(chunk)
        used += cost
    return kept, used
