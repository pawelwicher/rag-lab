"""Uruchamia graf RAG Lab w konsoli (dawny kroki/k07_graf.py).

    python scripts/run_graph.py --draw                    # schemat grafu (Mermaid)
    python scripts/run_graph.py                           # preset basic
    python scripts/run_graph.py --preset rag_fusion
    python scripts/run_graph.py --preset multi_query --k 6 --top 8

Pokazuje na żywo, który węzeł skończył i co dopisał do stanu,
a odpowiedź wypisuje token po tokenie.
"""
import argparse
import logging
import sys
import time
from dataclasses import asdict

from raglab.pipeline.config import PRESETS, preset
from raglab.pipeline.graph import graph
from raglab.settings import settings
from raglab.store import DatabaseUnavailableError, IndexNotFoundError

# Ostrzeżenia z pakietu (np. nieudane multi-query) pokazujemy w konsoli.
logging.basicConfig(level=logging.WARNING, format="   ⚠ %(message)s")

parser = argparse.ArgumentParser(description="Graf RAG Lab w konsoli")
parser.add_argument("--preset", choices=list(PRESETS), default="basic")
parser.add_argument("--draw", action="store_true", help="wypisz schemat grafu i zakończ")
# Zmiany pojedynczych ustawień presetu (pominięte = wartość z presetu)
parser.add_argument("--chunk-size", type=int)
parser.add_argument("--overlap", type=int)
parser.add_argument("--n", dest="n_queries", type=int)
parser.add_argument("--k", type=int)
parser.add_argument("--rrf-k", type=int)
parser.add_argument("--top", type=int)
args = parser.parse_args()

if args.draw:
    print(graph.get_graph().draw_mermaid())
    print("Wklej powyższy tekst na https://mermaid.live, żeby zobaczyć rysunek.")
    raise SystemExit

overrides = {
    name: value
    for name in ("chunk_size", "overlap", "n_queries", "k", "rrf_k", "top")
    if (value := getattr(args, name)) is not None
}
config = preset(args.preset, **overrides)


def one_line(text: str, limit: int) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def describe(node: str, update: dict, seconds: float) -> None:
    """Co węzeł dopisał do stanu."""
    if node == "transform_query":
        queries = update["queries"]
        print(f"✓ transform_query ({seconds:.1f} s): zapytań: {len(queries)}")
        if len(queries) > 1:
            for i, q in enumerate(queries):
                print(f"     q{i}  {q}")
    elif node == "retrieve":
        hits = sum(len(r) for r in update["rankings"])
        print(f"✓ retrieve ({seconds:.2f} s): trafień razem: {hits}")
    elif node == "fuse":
        print(f"✓ fuse ({seconds:.2f} s): fragmentów do modelu: {len(update['context'])}")
        print("     #   wynik   podob.  znaleziony przez   fragment")
        for i, chunk in enumerate(update["context"], 1):
            where = " ".join(chunk["found_by"])
            print(f"     [{i}] {chunk['score']:.4f}  {chunk['similarity']:.3f}   "
                  f"{where:<18} {one_line(chunk['text'], 60)}")
        print(f"\n== Odpowiedź ({settings.chat_model}) ==")
    elif node == "generate":
        print(f"\n✓ generate ({seconds:.1f} s)")


def run(question: str) -> None:
    start = last = time.perf_counter()
    # Dwa strumienie naraz: "updates" – stan po każdym węźle, "messages" – tokeny modelu.
    for mode, data in graph.stream(
        {"question": question}, context=config, stream_mode=["updates", "messages"]
    ):
        if mode == "messages":
            token, metadata = data
            # Model jest wołany też w transform_query (structured output, czyli JSON).
            # Na ekran wypisujemy tylko tokeny odpowiedzi z węzła generate.
            if metadata.get("langgraph_node") == "generate" and token.content:
                print(token.content, end="", flush=True)
        else:
            for node, update in data.items():  # {nazwa węzła: pola, które zmienił}
                now = time.perf_counter()
                describe(node, update, now - last)
                last = now
    print(f"Całość: {time.perf_counter() - start:.1f} s")


print(f"== Graf RAG Lab: preset {args.preset} ==")
print("   " + ", ".join(f"{k}={v}" for k, v in asdict(config).items()))
print("Pytaj po polsku. Pusta linia kończy.")
while True:
    try:
        question = input("\nPytanie> ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if not question:
        break
    try:
        run(question)
    except (DatabaseUnavailableError, IndexNotFoundError) as e:
        sys.exit(f"\n❌ {e}")
