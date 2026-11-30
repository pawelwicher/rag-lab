"""Ustawienia potoku i presety. Strategia to po prostu zestaw wartości tych pól."""
from dataclasses import dataclass

from raglab.pipeline.fusion import FUSIONS
from raglab.pipeline.query_transforms import QUERY_TRANSFORMS


@dataclass(frozen=True)
class PipelineConfig:
    """Ustawienia jednego przebiegu grafu.

    Graf dostaje je jako kontekst (context=...), a nie w stanie: to dane wejściowe,
    które nie zmieniają się w trakcie przebiegu. frozen=True pilnuje, żeby żaden
    węzeł ich nie zmodyfikował.
    """
    # Który indeks (krok 3)
    chunk_size: int = 1000
    overlap: int = 200
    # Przekształcenie pytania – klucz z QUERY_TRANSFORMS
    query_transform: str = "none"
    n_queries: int = 3
    # Wyszukiwanie: ile fragmentów na jedno zapytanie
    k: int = 4
    # Łączenie rankingów – klucz z FUSIONS
    fusion: str = "max"
    rrf_k: int = 60
    # Ile fragmentów trafia do modelu
    top: int = 6

    def __post_init__(self) -> None:
        """Sprawdza ustawienia od razu – literówka nie przejdzie po cichu."""
        if self.query_transform not in QUERY_TRANSFORMS:
            raise ValueError(f"Nieznane query_transform={self.query_transform!r}, "
                             f"dostępne: {', '.join(QUERY_TRANSFORMS)}")
        if self.fusion not in FUSIONS:
            raise ValueError(f"Nieznane fusion={self.fusion!r}, dostępne: {', '.join(FUSIONS)}")
        for name in ("chunk_size", "n_queries", "k", "rrf_k", "top"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} musi być dodatnie")
        if not 0 <= self.overlap < self.chunk_size:
            raise ValueError("overlap musi być w przedziale [0, chunk_size)")


# Preset = zmiany względem wartości domyślnych. Pusty słownik – wszystko domyślne.
PRESETS: dict[str, dict] = {
    "basic":       {},
    "multi_query": {"query_transform": "multi_query", "fusion": "max"},
    "rag_fusion":  {"query_transform": "multi_query", "fusion": "rrf"},
}


def preset(name: str, **overrides) -> PipelineConfig:
    """Ustawienia presetu z opcjonalnymi zmianami.

    Kolejność: wartości domyślne → zmiany z presetu → zmiany z wywołania.
        preset("basic", k=6)          basic, ale 6 fragmentów z wyszukiwania
        preset("rag_fusion", top=4)   RAG-Fusion, ale model dostaje 4 fragmenty
    """
    if name not in PRESETS:
        raise ValueError(f"Nieznany preset {name!r}, dostępne: {', '.join(PRESETS)}")
    return PipelineConfig(**{**PRESETS[name], **overrides})
