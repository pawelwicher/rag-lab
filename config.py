"""Ustawienia i modele – wspólne dla index.py, graph.py i chat.py.

Wartości można zmienić w pliku .env (wzór: .env.example).
"""
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")

OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
NUM_CTX = int(os.getenv("NUM_CTX", "8192"))   # okno kontekstu modelu (tokeny)

CORPUS = ROOT / "data" / "test.txt"   # tekst, w którym szukamy
DATA_DIR = ROOT / "data"              # tu index.py zapisuje indeksy


@lru_cache  # obiekt powstaje przy pierwszym wywołaniu, potem zwracany jest ten sam
def llm() -> ChatOllama:
    # reasoning=False wyłącza „myślenie” Qwen3, temperature=0 daje powtarzalne odpowiedzi
    return ChatOllama(model=CHAT_MODEL, base_url=OLLAMA_URL, reasoning=False,
                      temperature=0, num_ctx=NUM_CTX)


@lru_cache
def embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL)
