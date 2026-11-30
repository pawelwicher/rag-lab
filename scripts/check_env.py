"""Sprawdza środowisko: Python, Ollama i modele, baza danych, korpus, indeksy.

    python scripts/check_env.py
"""
import sys
import time

import ollama

from raglab import models
from raglab.db import DatabaseUnavailableError, ensure_schema
from raglab.settings import settings
from raglab.store import list_indexes


def ok(message: str) -> None:
    print(f"✅ {message}")


def fail(message: str) -> None:
    sys.exit(f"❌ {message}")


version = sys.version.split()[0]
if sys.version_info < (3, 11):
    fail(f"Python {version} – potrzebny 3.11 lub nowszy (wymaga tego langgraph dev)")
ok(f"Python {version}")

try:
    installed = [m.model for m in ollama.Client(host=settings.ollama_url).list().models]
except Exception as e:  # noqa: BLE001
    fail(f"Brak połączenia z Ollamą ({settings.ollama_url}): {e}")
for name in (settings.chat_model, settings.embed_model):
    if not any(m == name or m.split(":")[0] == name for m in installed):
        fail(f"Brak modelu {name} – pobierz go:  ollama pull {name}")
ok(f"Ollama ({settings.ollama_url}), modele: {settings.chat_model}, {settings.embed_model}")

start = time.perf_counter()
dimension = len(models.embeddings().embed_query("Sokrates był filozofem."))
ok(f"Embeddingi: wymiar {dimension} ({time.perf_counter() - start:.1f} s)")

start = time.perf_counter()
answer = models.chat_model().invoke("Odpowiedz jednym słowem: jaka jest stolica Polski?").content
ok(f"Czat: {str(answer).strip()} ({time.perf_counter() - start:.1f} s)")

if not settings.corpus.exists():
    fail(f"Brak korpusu {settings.corpus}")
ok(f"Korpus: {settings.corpus.name} ({settings.corpus.stat().st_size / 1024:.0f} KB)")

try:
    ensure_schema()
    indexes = list_indexes()
except DatabaseUnavailableError as e:
    fail(str(e))
ok(f"Baza danych ({settings.database_url})")
usable = [i for i in indexes if i["usable"]]
if usable:
    ok("Indeksy: " + ", ".join(f"{i['table']} ({i['chunks']})" for i in usable))
else:
    print("⚠ Brak indeksów dla bieżącego modelu – zbuduj: python scripts/build_index.py")

print("\nŚrodowisko gotowe.")
