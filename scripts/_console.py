"""Wspólne drobiazgi skryptów konsolowych."""
import logging


def setup_logging() -> None:
    """Ostrzeżenia z pakietu (np. nieudane multi-query) pokazujemy w konsoli."""
    logging.basicConfig(level=logging.WARNING, format="   ⚠ %(message)s")


def one_line(text: str, limit: int) -> str:
    """Tekst w jednej linii, przycięty do limitu znaków."""
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def add_config_overrides(parser) -> None:
    """Opcje zmieniające pojedyncze ustawienia presetu."""
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--overlap", type=int)
    parser.add_argument("--n", dest="n_queries", type=int, help="wersji pytania (multi_query)")
    parser.add_argument("--k", type=int, help="fragmentów na zapytanie")
    parser.add_argument("--rrf-k", type=int)
    parser.add_argument("--top", type=int, help="fragmentów do modelu")
    parser.add_argument("--grade", action="store_true", default=None, help="włącz gradera")


def config_overrides(args) -> dict:
    """Ustawienia podane w wierszu poleceń (pominięte = wartość z presetu)."""
    names = ("chunk_size", "overlap", "n_queries", "k", "rrf_k", "top", "grade")
    return {name: value for name in names if (value := getattr(args, name)) is not None}
