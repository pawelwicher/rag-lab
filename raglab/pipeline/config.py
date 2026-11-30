"""Ustawienia potoku i presety. Strategia to po prostu zestaw wartości tych pól."""
from dataclasses import dataclass

from raglab.pipeline.fusion import FUSIONS
from raglab.pipeline.query_transforms import QUERY_TRANSFORMS


@dataclass(frozen=True)
class PipelineConfig:
    """Ustawienia jednego przebiegu grafu lab.

    Graf dostaje je jako kontekst (context=...), a nie w stanie: to dane wejściowe,
    które nie zmieniają się w trakcie przebiegu. frozen=True pilnuje, żeby żaden
    węzeł ich nie zmodyfikował. Serwer LangGraph zamienia słownik z żądania
    na ten obiekt sam – brakujące pola dostają wartości domyślne.
    """
    # Który indeks
    chunk_size: int = 1000
    overlap: int = 200
    # Przekształcenie pytania – klucz z QUERY_TRANSFORMS
    query_transform: str = "none"
    n_queries: int = 3                  # tylko multi_query
    # Wyszukiwanie: ile fragmentów na jedno zapytanie
    k: int = 4
    # Łączenie rankingów – klucz z FUSIONS
    fusion: str = "max"
    rrf_k: int = 60                     # tylko rrf
    # Ile fragmentów trafia do modelu
    top: int = 6
    # Grader: model odrzuca fragmenty nie na temat; gdy odrzuci wszystkie,
    # wyszukiwanie jest ponawiane raz przepisanym pytaniem
    grade: bool = False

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
    "rewrite":     {"query_transform": "rewrite"},
    "hyde":        {"query_transform": "hyde"},
    "multi_query": {"query_transform": "multi_query", "fusion": "max"},
    "rag_fusion":  {"query_transform": "multi_query", "fusion": "rrf"},
    "crag":        {"grade": True},
}

PRESET_DESCRIPTIONS: dict[str, str] = {
    "basic": "Szukanie samym pytaniem.",
    "rewrite": "Model przepisuje pytanie na zapytanie dla wyszukiwarki.",
    "hyde": "Model pisze hipotetyczny fragment z odpowiedzią i to nim szukamy.",
    "multi_query": "Kilka wersji pytania, wyniki sortowane po najlepszym podobieństwie.",
    "rag_fusion": "Kilka wersji pytania, wyniki łączone przez RRF.",
    "crag": "Grader odrzuca fragmenty nie na temat; gdy nic nie zostanie – ponowne szukanie.",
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
