"""Krok 6: RRF – lepsze łączenie wyników z kilku zapytań.

Wymaga indeksu z kroku 3 (python kroki/k03_pgvector.py index).

    python kroki/k06_rrf.py                         # dwa rankingi obok siebie
    python kroki/k06_rrf.py --answer                # + odpowiedź z top fragmentów RRF
    python kroki/k06_rrf.py --answer --fusion max   # + odpowiedź z top fragmentów „po staremu”
    python kroki/k06_rrf.py --rrf-k 1               # inne wygładzenie RRF
    pytest -v                                       # testy funkcji łączenia

W kroku 5 fragmenty z kilku zapytań sortowaliśmy po najlepszym podobieństwie.
Ma to dwie wady: fragment znaleziony przez wiele zapytań nie dostaje za to premii,
a zapytania o „wyższej skali” podobieństw (po angielsku) wypychają wyniki pozostałych.
Reciprocal Rank Fusion patrzy tylko na pozycje w rankingach i nagradza zgodność.
Sam algorytm jest w fusion.py, a jego testy w tests/test_fusion.py.
"""
import argparse

from fusion import max_score_fusion, reciprocal_rank_fusion
from multi_query import generate_queries, search_all
from wspolne import (
    CHAT_MODEL,
    RAG_PROMPT,
    format_docs,
    make_chat_model,
    make_embeddings,
    one_line,
    open_store,
    print_answer_stats,
    stream_answer,
)

parser = argparse.ArgumentParser(description="RRF vs najlepsze podobieństwo")
parser.add_argument("--chunk-size", type=int, default=1000)
parser.add_argument("--overlap", type=int, default=200)
parser.add_argument("--k", type=int, default=4, help="ile fragmentów na jedno zapytanie")
parser.add_argument("--n", type=int, default=3, help="ile alternatywnych wersji pytania")
parser.add_argument("--rrf-k", type=int, default=60, help="wygładzenie RRF")
parser.add_argument("--top", type=int, default=6, help="ile fragmentów trafia do modelu")
parser.add_argument("--answer", action="store_true", help="wygeneruj też odpowiedź")
parser.add_argument("--fusion", choices=["rrf", "max"], default="rrf",
                    help="z którego rankingu brać fragmenty do odpowiedzi")
args = parser.parse_args()

store = open_store(args.chunk_size, args.overlap)
embeddings = make_embeddings()
llm = make_chat_model()


def show_ranking(title: str, ranking: list[tuple[str, float]], score_label: str,
                 positions: dict[str, list[tuple[int, int]]], texts: dict[str, str]) -> None:
    print(f"\n== {title} ==")
    print(f"   #  {score_label:<7} pozycje w zapytaniach   fragment")
    for place, (item, score) in enumerate(ranking, 1):
        marker = "▶" if place <= args.top else " "   # ▶ = trafia do modelu
        where = " ".join(f"q{q}#{pos}" for q, pos in positions[item])
        print(f" {marker}{place:>2}  {score:<7.4f} {where:<22} {one_line(texts[item], 70)}")


def run(question: str) -> None:
    queries = generate_queries(llm, question, args.n)
    print("\n== Zapytania ==")
    for i, q in enumerate(queries):
        print(f"  q{i}  {q}")

    all_results = search_all(store, embeddings, queries, args.k)

    # Te same wyniki w trzech postaciach: rankingi id (dla RRF),
    # pary (id, podobieństwo) (dla sposobu z kroku 5) i pozycje do wyświetlenia.
    rankings = [[doc.id for doc, _ in results] for results in all_results]
    scored = [[(doc.id, 1 - dist) for doc, dist in results] for results in all_results]
    docs = {doc.id: doc for results in all_results for doc, _ in results}
    positions: dict[str, list[tuple[int, int]]] = {}
    for q, ranking in enumerate(rankings):
        for pos, item in enumerate(ranking, 1):
            positions.setdefault(item, []).append((q, pos))
    texts = {item: doc.page_content for item, doc in docs.items()}

    by_max = max_score_fusion(scored)
    by_rrf = reciprocal_rank_fusion(rankings, k=args.rrf_k)

    show_ranking("A. Najlepsze podobieństwo (jak w kroku 5)", by_max, "podob.", positions, texts)
    show_ranking(f"B. RRF (k={args.rrf_k})", by_rrf, "RRF", positions, texts)

    # Jak policzono wynik zwycięzcy RRF
    winner, winner_score = by_rrf[0]
    parts = " + ".join(f"1/({args.rrf_k}+{pos})" for _, pos in positions[winner])
    print(f"\nZwycięzca RRF: {parts} = {winner_score:.4f}")

    top_max = {item for item, _ in by_max[: args.top]}
    top_rrf = {item for item, _ in by_rrf[: args.top]}
    print(f"\nDo modelu (top {args.top}): wspólnych {len(top_max & top_rrf)}, "
          f"tylko w RRF {len(top_rrf - top_max)}, tylko w A {len(top_max - top_rrf)}")
    for item in top_rrf - top_max:
        print(f"   + RRF dorzuca:  {one_line(texts[item], 90)}")
    for item in top_max - top_rrf:
        print(f"   − RRF pomija:   {one_line(texts[item], 90)}")

    if args.answer:
        chosen = by_rrf if args.fusion == "rrf" else by_max
        context_docs = [docs[item] for item, _ in chosen[: args.top]]
        prompt = RAG_PROMPT.invoke({"context": format_docs(context_docs), "question": question})
        print(f"\n== Odpowiedź ({CHAT_MODEL}, ranking {args.fusion}, top {args.top}) ==")
        print_answer_stats(stream_answer(llm, prompt))


print(f"== RRF (n={args.n}, k={args.k}, rrf-k={args.rrf_k}, top={args.top}) ==")
print("Pytaj po polsku. Pusta linia kończy.")
while True:
    try:
        question = input("\nPytanie> ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if not question:
        break
    run(question)
