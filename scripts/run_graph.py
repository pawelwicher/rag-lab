"""Uruchamia graf RAG Lab w konsoli.

    python scripts/run_graph.py --draw                    # schemat grafu (Mermaid)
    python scripts/run_graph.py                           # preset basic
    python scripts/run_graph.py --preset rag_fusion
    python scripts/run_graph.py --preset multi_query --k 6 --top 8

Pokazuje na żywo, który węzeł skończył i co dopisał do stanu, odpowiedź wypisuje
token po tokenie, a na końcu – raport z czasami i tokenami (krok 8).
"""
import argparse
import logging
import sys
from dataclasses import asdict

from raglab.pipeline.config import PRESETS, preset
from raglab.pipeline.graph import graph
from raglab.pipeline.metrics import summarize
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

# Powyżej tego progu wykorzystania okna ostrzegamy, że Ollama mogła przyciąć prompt.
NEAR_LIMIT = 0.9


def one_line(text: str, limit: int) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def describe(node: str, update: dict) -> None:
    """Co węzeł dopisał do stanu."""
    seconds = update["timings"][node]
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
        print(f"✓ fuse ({seconds:.2f} s): po połączeniu i przycięciu do top: {len(update['context'])}")
    elif node == "fit_context":
        budget = update["budget"]
        print(f"✓ fit_context ({seconds:.2f} s): fragmenty zajmą ~{budget['used']} "
              f"z {budget['limit']} tokenów, odrzucono: {budget['dropped']}")
        print("     #   wynik   podob.  znaleziony przez   fragment")
        for i, chunk in enumerate(update["context"], 1):
            where = " ".join(chunk["found_by"])
            print(f"     [{i}] {chunk['score']:.4f}  {chunk['similarity']:.3f}   "
                  f"{where:<18} {one_line(chunk['text'], 60)}")
        print(f"\n== Odpowiedź ({settings.chat_model}) ==")
    elif node == "generate":
        print(f"\n✓ generate ({seconds:.1f} s)")


def report(state: dict) -> None:
    """Tabela czasów i tokenów po węzłach + kontrola okna kontekstu."""
    print("\n== Raport ==")
    print(f"   {'węzeł':<16}{'czas':>8}{'wywołań LLM':>13}{'tokeny we':>11}{'tokeny wy':>11}")
    for node, seconds in state["timings"].items():
        usage = state["usage"][node]
        calls = usage["llm_calls"] or "–"
        tokens_in = usage["input_tokens"] or "–"
        tokens_out = usage["output_tokens"] or "–"
        print(f"   {node:<16}{seconds:>7.2f}s{calls:>13}{tokens_in:>11}{tokens_out:>11}")
    total = summarize(state)
    print(f"   {'razem':<16}{total['seconds']:>7.2f}s{total['llm_calls']:>13}"
          f"{total['input_tokens']:>11}{total['output_tokens']:>11}")

    # Szacunek sprzed wywołania vs to, co zgłosiła Ollama
    budget = state["budget"]
    estimated = budget["overhead"] + budget["used"]
    actual = state["usage"]["generate"]["input_tokens"]
    print(f"\n   Prompt odpowiedzi: szacunek ~{estimated} tokenów, rzeczywiście {actual} "
          f"z num_ctx {settings.num_ctx} ({actual / settings.num_ctx:.0%})")
    if actual >= NEAR_LIMIT * settings.num_ctx:
        print("   ⚠ Prompt blisko limitu okna – Ollama mogła go po cichu przyciąć.")


def run(question: str) -> None:
    final: dict = {}
    # Trzy strumienie naraz: "updates" – zmiany po każdym węźle, "messages" – tokeny
    # modelu, "values" – pełny stan (ostatni = stan końcowy, potrzebny do raportu).
    for mode, data in graph.stream(
        {"question": question}, context=config, stream_mode=["updates", "messages", "values"]
    ):
        if mode == "messages":
            token, metadata = data
            # Model jest wołany też w transform_query (structured output, czyli JSON).
            # Na ekran wypisujemy tylko tokeny odpowiedzi z węzła generate.
            if metadata.get("langgraph_node") == "generate" and token.content:
                print(token.content, end="", flush=True)
        elif mode == "updates":
            for node, update in data.items():  # {nazwa węzła: pola, które zmienił}
                describe(node, update)
        else:
            final = data
    report(final)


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
