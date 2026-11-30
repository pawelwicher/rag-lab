"""Porównanie presetów na jednym pytaniu (krok 8) – laboratorium w konsoli.

    python scripts/compare.py "Kim byli sofiści?"
    python scripts/compare.py "Kim byli sofiści?" --presets basic rag_fusion --k 6
    python scripts/compare.py "Kim byli sofiści?" --answers        # pełne odpowiedzi

Każdy preset dostaje to samo pytanie, po kolei (nie równolegle – wtedy dzieliłyby
GPU i czasy byłyby przekłamane). Zmiany ustawień (--k, --top, …) dotyczą wszystkich.
"""
import argparse
import logging
import sys

from raglab.models import chat_model, embeddings
from raglab.pipeline.config import PRESETS, preset
from raglab.pipeline.graph import graph
from raglab.pipeline.metrics import summarize
from raglab.store import DatabaseUnavailableError, IndexNotFoundError

logging.basicConfig(level=logging.WARNING, format="   ⚠ %(message)s")

parser = argparse.ArgumentParser(description="Porównanie presetów na jednym pytaniu")
parser.add_argument("question", nargs="?", help="pytanie (bez niego skrypt zapyta)")
parser.add_argument("--presets", nargs="+", choices=list(PRESETS), default=list(PRESETS))
parser.add_argument("--answers", action="store_true", help="pokaż pełne odpowiedzi")
parser.add_argument("--no-warmup", action="store_true", help="bez rozgrzewania modeli")
parser.add_argument("--chunk-size", type=int)
parser.add_argument("--overlap", type=int)
parser.add_argument("--n", dest="n_queries", type=int)
parser.add_argument("--k", type=int)
parser.add_argument("--rrf-k", type=int)
parser.add_argument("--top", type=int)
args = parser.parse_args()

overrides = {
    name: value
    for name in ("chunk_size", "overlap", "n_queries", "k", "rrf_k", "top")
    if (value := getattr(args, name)) is not None
}
question = args.question or input("Pytanie> ").strip()

if not args.no_warmup:
    # Pierwsze wywołanie ładuje model do pamięci GPU. Bez rozgrzewki ten koszt
    # doliczyłby się do pierwszego presetu i zafałszował porównanie.
    print("Rozgrzewanie modeli…")
    embeddings().embed_query("rozgrzewka")
    chat_model().invoke("Odpowiedz jednym słowem: ok")

results = {}
for name in args.presets:
    print(f"Uruchamiam {name}…")
    try:
        results[name] = graph.invoke({"question": question}, context=preset(name, **overrides))
    except (DatabaseUnavailableError, IndexNotFoundError) as e:
        sys.exit(f"❌ {e}")

first = args.presets[0]
first_ids = {c["id"] for c in results[first]["context"]}

print(f'\n== Porównanie: "{question}" ==')
print(f"   {'preset':<14}{'czas':>8}{'LLM':>5}{'tok. we':>9}{'tok. wy':>9}"
      f"{'fragm.':>8}{'odrzuc.':>9}{f'wspólne z {first}':>20}")
for name, state in results.items():
    total = summarize(state)
    ids = {c["id"] for c in state["context"]}
    print(f"   {name:<14}{total['seconds']:>7.1f}s{total['llm_calls']:>5}"
          f"{total['input_tokens']:>9}{total['output_tokens']:>9}"
          f"{len(ids):>8}{state['budget']['dropped']:>9}{len(ids & first_ids):>20}")

print("\n== Odpowiedzi ==")
for name, state in results.items():
    answer = state["answer"].strip()
    if not args.answers and len(answer) > 300:
        answer = answer[:299] + "…"
    print(f"\n--- {name} ---\n{answer}")
