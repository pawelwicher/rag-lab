"""Graf lab w konsoli.

    python chat.py                                  # preset basic, pytania w pętli
    python chat.py --preset rag_fusion
    python chat.py --preset hyde --k 6 --top 6      # preset ze zmienionymi ustawieniami
    python chat.py --compare "Kim byli sofiści?"    # wszystkie presety po kolei
    python chat.py --draw                           # schemat grafu (Mermaid)
"""
import argparse
import time

from graph import PRESETS, graph, preset


def short(text: str, limit: int = 90) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def show_step(node: str, update: dict, seconds: float) -> None:
    """Co węzeł dopisał do stanu."""
    print(f"✓ {node} ({seconds:.1f} s)")
    if node in ("transform_query", "retry"):
        for i, query in enumerate(update["queries"]):
            print(f"     q{i}  {short(query)}")
    elif node == "fuse" or (node == "grade" and update.get("rejected")):
        for i, chunk in enumerate(update["context"], 1):
            print(f"     [{i}] {chunk['score']:.3f}  {' '.join(chunk['found_by']):<16} "
                  f"{short(chunk['text'], 60)}")
        if node == "grade":
            print(f"     odrzucone: {len(update['rejected'])}")


def ask(question: str, settings) -> None:
    """Uruchamia graf i na bieżąco pokazuje kroki oraz odpowiedź."""
    start = last = time.perf_counter()
    answering = False
    # Dwa strumienie naraz: "updates" – co zmienił każdy węzeł, "messages" – tokeny modelu.
    for mode, data in graph.stream({"question": question}, context=settings,
                                   stream_mode=["updates", "messages"]):
        if mode == "messages":
            token, metadata = data
            # Model odpowiada też w innych węzłach (np. multi_query) – pokazujemy tylko odpowiedź.
            if metadata["langgraph_node"] == "generate":
                if not answering:
                    print("\n== Odpowiedź ==")
                    answering = True
                print(token.content, end="", flush=True)
        else:
            now = time.perf_counter()
            for node, update in data.items():
                if node == "generate":
                    if not answering:            # bez fragmentów model nie był wołany
                        print(f"\n== Odpowiedź ==\n{update['answer']}", end="")
                    print(f"\n\n✓ generate ({now - last:.1f} s), "
                          f"tokeny: wejście {update['tokens'].get('input', '–')}, "
                          f"wyjście {update['tokens'].get('output', '–')}")
                else:
                    show_step(node, update, now - last)
            last = now
    print(f"Razem: {time.perf_counter() - start:.1f} s")


def compare(question: str, changes: dict) -> None:
    """To samo pytanie przez wszystkie presety, po kolei."""
    results = {}
    for name in PRESETS:
        print(f"Uruchamiam {name}…")
        start = time.perf_counter()
        state = graph.invoke({"question": question}, context=preset(name, **changes))
        results[name] = (time.perf_counter() - start, state)

    basic_ids = {c["id"] for c in results["basic"][1]["context"]}
    print(f"\n{'preset':<13}{'czas':>7}{'fragm.':>8}{'wspólne z basic':>17}{'tokeny we':>11}")
    for name, (seconds, state) in results.items():
        ids = {c["id"] for c in state["context"]}
        print(f"{name:<13}{seconds:>6.1f}s{len(ids):>8}{len(ids & basic_ids):>17}"
              f"{state['tokens'].get('input', 0):>11}")
    for name, (_, state) in results.items():
        print(f"\n--- {name} ---\n{short(state['answer'], 400)}")


parser = argparse.ArgumentParser(description="Graf lab w konsoli")
parser.add_argument("--preset", choices=list(PRESETS), default="basic")
parser.add_argument("--compare", metavar="PYTANIE", help="porównaj wszystkie presety")
parser.add_argument("--draw", action="store_true", help="wypisz schemat grafu")
parser.add_argument("--k", type=int, help="fragmentów na jedno zapytanie")
parser.add_argument("--top", type=int, help="fragmentów dla modelu")
parser.add_argument("--n", dest="n_queries", type=int, help="wersji pytania (multi_query)")
parser.add_argument("--chunk-size", type=int, help="wariant indeksu")
parser.add_argument("--overlap", type=int, help="wariant indeksu")
args = parser.parse_args()

# Ustawienia podane w wierszu poleceń (pominięte = wartość z presetu)
changes = {name: getattr(args, name) for name in ("k", "top", "n_queries", "chunk_size", "overlap")
           if getattr(args, name) is not None}

try:
    if args.draw:
        print(graph.get_graph().draw_mermaid())
        print("Wklej powyższy tekst na https://mermaid.live")
    elif args.compare:
        compare(args.compare, changes)
    else:
        settings = preset(args.preset, **changes)
        print(f"Preset {args.preset}: {settings}")
        while question := input("\nPytanie (pusta linia kończy)> ").strip():
            ask(question, settings)
except FileNotFoundError as e:   # brak indeksu dla wybranego wariantu
    print(f"\n❌ {e}")
