"""Krok 0: sprawdzenie środowiska RAG Lab.

Uruchom:  python check.py

Sprawdza po kolei: wersję Pythona, połączenie z Ollamą, obecność obu modeli,
embedding jednego zdania, odpowiedź modelu czatu i korpus w katalogu data/.
"""
import os
import sys
import time
from pathlib import Path

import ollama
from dotenv import load_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings

load_dotenv()  # opcjonalny plik .env (wzór w .env.example)

OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
CORPUS = Path(__file__).parent / "data" / "test.txt"


def ok(message: str) -> None:
    print(f"✅ {message}")


def fail(message: str) -> None:
    sys.exit(f"❌ {message}")


# 1. Python – LangGraph CLI (krok 9) wymaga wersji 3.11 lub nowszej
version = sys.version.split()[0]
if sys.version_info < (3, 11):
    fail(f"Python {version} – potrzebny 3.11 lub nowszy")
ok(f"Python {version}")

# 2. Ollama działa i ma oba modele
client = ollama.Client(host=OLLAMA_URL)
try:
    installed = [m.model for m in client.list().models]
except Exception as e:  # noqa: BLE001
    fail(f"Brak połączenia z Ollamą ({OLLAMA_URL}): {e}\n   Uruchom aplikację Ollama.")
ok(f"Ollama działa ({OLLAMA_URL})")

for name in (CHAT_MODEL, EMBED_MODEL):
    if not any(m == name or m.split(":")[0] == name for m in installed):
        fail(f"Brak modelu {name} – pobierz go:  ollama pull {name}")
ok(f"Modele są pobrane: {CHAT_MODEL}, {EMBED_MODEL}")

# 3. Embedding – tekst zamienia się w wektor liczb (więcej o tym w kroku 1)
embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL)
start = time.perf_counter()
vector = embeddings.embed_query("Sokrates był filozofem.")
elapsed = time.perf_counter() - start
ok(f"Embedding: wektor o wymiarze {len(vector)} ({elapsed:.1f} s)")
print(f"   Pierwsze 5 liczb: {[round(x, 3) for x in vector[:5]]}")

# 4. Model czatu
llm = ChatOllama(model=CHAT_MODEL, base_url=OLLAMA_URL, reasoning=False, temperature=0)
start = time.perf_counter()
answer = llm.invoke("Odpowiedz jednym słowem: jaka jest stolica Polski?")
elapsed = time.perf_counter() - start
ok(f"Czat: {answer.content.strip()} ({elapsed:.1f} s)")

# 5. Korpus, na którym będziemy pracować od kroku 2
if not CORPUS.exists():
    fail(f"Brak pliku {CORPUS} – skopiuj test.txt z folderu z przykładami z książki")
ok(f"Korpus: data/{CORPUS.name} ({CORPUS.stat().st_size / 1024:.0f} KB)")

print("\nŚrodowisko gotowe – można przejść do kroku 1.")
