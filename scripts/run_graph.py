"""Graf lab w konsoli: odpowiedź token po tokenie, przebieg węzłów i raport.

    python scripts/run_graph.py --draw                    # schemat grafu (Mermaid)
    python scripts/run_graph.py                           # preset basic
    python scripts/run_graph.py --preset rag_fusion
    python scripts/run_graph.py --preset hyde --k 6 --top 6
    python scripts/run_graph.py --preset rag_fusion --grade
"""
import argparse
import sys
from dataclasses import asdict

from _console import add_config_overrides, config_overrides, one_line, setup_logging

from raglab.db import DatabaseUnavailableError
from raglab.pipeline.config import PRESETS, preset
from raglab.pipeline.graph import graph
from raglab.pipeline.metrics import summarize
from raglab.settings import settings
from raglab.store import IndexNotFoundError

setup_logging()
parser = argparse.ArgumentParser(description="Graf lab w konsoli")
parser.add_argument("--preset", choices=list(PRESETS), default="basic")
parser.add_argument("--draw", action="store_true", help="wypisz schemat grafu i zakończ")
add_config_overrides(parser)
args = parser.parse_args()

if args.draw:
    print(graph.get_graph().draw_mermaid())
    print("Wklej powyższy tekst na https://mermaid.live, żeby zobaczyć rysunek.")
    raise SystemExit

config = preset(args.preset, **config_overrides(args))
NEAR_LIMIT = 0.9  # powyżej tego wykorzystania okna ostrzegamy o możliwym przycięciu


def show_chunks(chunks: list[dict]) -> None:
    print("     #   wynik   podob.  znaleziony przez   fragment")
    for i, chunk in enumerate(chunks, 1):
        where = " ".join(chunk["found_by"])
        print(f"     [{i}] {chunk['score']:.4f}  {chunk['similarity']:.3f}   "
              f"{where:<18} {one_line(chunk['text'], 60)}")


def describe(node: str, update: dict) -> None:
    """Co węzeł dopisał do stanu."""
    seconds = update["timings"][node]
    if node in ("transform_query", "retry_search"):
        queries = update["queries"]
        print(f"✓ {node} ({seconds:.1f} s): zapytań: {len(queries)}")
        if queries:
            for i, query in enumerate(queries):
                print(f"     q{i}  {one_line(query, 100)}")
    elif node == "retrieve":
        print(f"✓ retrieve ({seconds:.2f} s): trafień razem: {sum(map(len, update['rankings']))}")
    elif node == "fuse":
        print(f"✓ fuse ({seconds:.2f} s): po połączeniu, top {len(update['context'])}")
    elif node == "grade_context" and "context" in update:
        print(f"✓ grade_context ({seconds:.1f} s): przydatnych {len(update['context'])}, "
              f"odrzuconych {len(update['rejected'])}")
    elif node == "fit_context":
        budget = update["budget"]
        print(f"✓ fit_context ({seconds:.2f} s): fragmenty zajmą ~{budget['used']} "
              f"z {budget['limit']} tokenów, odrzucono: {budget['dropped']}")
        show_chunks(update["context"])
        print(f"\n== Odpowiedź ({settings.chat_model}) ==")
    elif node == "generate":
        print(f"\n✓ generate ({seconds:.1f} s)")


def report(state: dict) -> None:
    """Tabela czasów i tokenów po węzłach + kontrola okna kontekstu."""
    print("\n== Raport ==")
    print(f"   {'węzeł':<16}{'czas':>8}{'wywołań LLM':>13}{'tokeny we':>11}{'tokeny wy':>11}")
    for node, seconds in state["timings"].items():
        usage = state["usage"][node]
        print(f"   {node:<16}{seconds:>7.2f}s{usage['llm_calls'] or '–':>13}"
              f"{usage['input_tokens'] or '–':>11}{usage['output_tokens'] or '–':>11}")
    total = summarize(state)
    print(f"   {'razem':<16}{total['seconds']:>7.2f}s{total['llm_calls']:>13}"
          f"{total['input_tokens']:>11}{total['output_tokens']:>11}")

    budget = state["budget"]
    actual = state["usage"]["generate"]["input_tokens"]
    if actual:
        print(f"\n   Prompt odpowiedzi: szacunek ~{budget['overhead'] + budget['used']} tokenów, "
              f"rzeczywiście {actual} z num_ctx {settings.num_ctx} "
              f"({actual / settings.num_ctx:.0%})")
        if actual >= NEAR_LIMIT * settings.num_ctx:
            print("   ⚠ Prompt blisko limitu okna – Ollama mogła go po cichu przyciąć.")
    print(f"   Zapisano w historii: {state['run_id']}")


def run(question: str) -> None:
    final: dict = {}
    streamed = False  # czy odpowiedź przyszła tokenami (bez fragmentów model nie jest wołany)
    # Trzy strumienie naraz: "updates" – zmiany po każdym węźle, "messages" – tokeny
    # modelu, "values" – pełny stan (ostatni = stan końcowy, potrzebny do raportu).
    for mode, data in graph.stream(
        {"question": question, "label": args.preset},
        context=config, stream_mode=["updates", "messages", "values"],
    ):
        if mode == "messages":
            token, metadata = data
            # Model jest wołany też w innych węzłach (wersje pytania, grader).
            # Na ekran wypisujemy tylko tokeny odpowiedzi.
            if metadata.get("langgraph_node") == "generate" and token.content:
                print(token.content, end="", flush=True)
                streamed = True
        elif mode == "updates":
            for node, update in data.items():
                if node == "generate" and not streamed:
                    print(update["answer"], end="")
                describe(node, update)
        else:
            final = data
    report(final)


print(f"== Graf lab: preset {args.preset} ==")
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
