"""Ustawienia aplikacji z pliku .env (albo zmiennych środowiskowych) – w jednym miejscu."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    ollama_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    chat_model: str = os.getenv("CHAT_MODEL", "qwen3:8b")
    embed_model: str = os.getenv("EMBED_MODEL", "bge-m3")
    num_ctx: int = int(os.getenv("NUM_CTX", "8192"))  # okno kontekstu modelu czatu (tokeny)
    # Ile tokenów z okna kontekstu zostawiamy na odpowiedź (i maksymalna długość odpowiedzi).
    answer_reserve: int = int(os.getenv("ANSWER_RESERVE", "1024"))
    database_url: str = os.getenv(
        "DATABASE_URL", "postgresql+psycopg://raglab:raglab@localhost:6025/raglab"
    )
    corpus: Path = PROJECT_ROOT / "data" / "test.txt"


settings = Settings()
