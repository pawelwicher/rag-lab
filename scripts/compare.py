"""Porównanie presetów na jednym pytaniu.

    python scripts/compare.py "Kim byli sofiści?"
    python scripts/compare.py "Kim byli sofiści?" --presets basic hyde rag_fusion --k 6
    python scripts/compare.py "Kim byli sofiści?" --answers        # pełne odpowiedzi

Presety idą po kolei (równolegle dzieliłyby GPU i czasy byłyby przekłamane).
Zmiany ustawień (--k, --top, …) dotyczą wszystkich presetów.
"""
import argparse
import sys

from _console import add_config_overrides, config_overrides, setup_logging

from raglab import models
from raglab.db import DatabaseUnavailableError
from raglab.pipeline.config import PRESETS, preset
from raglab.pipeline.graph import graph
from raglab.pipeline.metrics import summarize
from raglab.store import IndexNotFoundError

setup_logging()
parser = argparse.ArgumentParser(description="Porównanie presetów na jednym pytaniu")
parser.add_argument("question", nargs="?", help="pytanie (bez niego skrypt zapyta)")
parser.add_argument("--presets", nargs="+", choices=list(PRESETS), default=list(PRESETS))
parser.add_argument("--answers", action="store_true", help="pokaż pełne odpowiedzi")
parser.add_argument("--no-warmup", action="store_true", help="bez rozgrzewania modeli")
add_config_overrides(parser)
args = parser.parse_args()

question = args.question or input("Pytanie> ").strip()
overrides = config_overrides(args)

if not args.no_warmup:
    print("Rozgrzewanie modeli…")
    models.warm_up()

results = {}
for name in args.presets:
    print(f"Uruchamiam {name}…")
    try:
        results[name] = graph.invoke({"question": question, "label": f"compare:{name}"},
                                     context=preset(name, **overrides))
    except (DatabaseUnavailableError, IndexNotFoundError) as e:
        sys.exit(f"❌ {e}")

first = args.presets[0]
first_ids = {c["id"] for c in results[first]["context"]}

print(f'\n== Porównanie: "{question}" ==')
print(f"   {'preset':<13}{'czas':>8}{'LLM':>5}{'tok. we':>9}{'tok. wy':>9}"
      f"{'fragm.':>8}{'odrzuc.':>9}{f'wspólne z {first}':>20}")
for name, state in results.items():
    total = summarize(state)
    ids = {c["id"] for c in state["context"]}
    dropped = state["budget"]["dropped"] + len(state.get("rejected", []))
    print(f"   {name:<13}{total['seconds']:>7.1f}s{total['llm_calls']:>5}"
          f"{total['input_tokens']:>9}{total['output_tokens']:>9}"
          f"{len(ids):>8}{dropped:>9}{len(ids & first_ids):>20}")

print("\n== Odpowiedzi ==")
for name, state in results.items():
    answer = state["answer"].strip()
    if not args.answers and len(answer) > 300:
        answer = answer[:299] + "…"
    print(f"\n--- {name} ---\n{answer}")
