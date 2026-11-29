"""Krok 5: multi-query – kilka wersji pytania zamiast jednej.

Wymaga indeksu z kroku 3 (python kroki/k03_pgvector.py index).

    python kroki/k05_multi_query.py                 # porównanie: basic vs multi-query
    python kroki/k05_multi_query.py --answer        # + odpowiedź na podstawie sumy wyników
    python kroki/k05_multi_query.py --n 5 --k 3

Jedno pytanie to jeden wektor, a więc jeden „punkt widzenia”. Jeśli użytkownik
sformułuje je inaczej niż autor tekstu, część trafnych fragmentów zostanie daleko.
Multi-query prosi model o kilka przeformułowań, szuka dla każdego z nich
i łączy wyniki. Zyskujemy szersze pokrycie kosztem dodatkowego wywołania LLM.
"""
import argparse
import time
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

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

parser = argparse.ArgumentParser(description="Multi-query: basic vs wiele zapytań")
parser.add_argument("--chunk-size", type=int, default=1000)
parser.add_argument("--overlap", type=int, default=200)
parser.add_argument("--k", type=int, default=4, help="ile fragmentów na jedno zapytanie")
parser.add_argument("--n", type=int, default=3, help="ile alternatywnych wersji pytania")
parser.add_argument("--answer", action="store_true", help="wygeneruj też odpowiedź")
parser.add_argument("--max-docs", type=int, default=6, help="ile fragmentów dać modelowi")
args = parser.parse_args()


# Structured output: zamiast prosić o „pytania w osobnych liniach” i ciąć tekst
# po \n (jak w książce), opisujemy oczekiwany kształt odpowiedzi klasą Pydantic.
# Ollama dostaje z tego JSON Schema i zwraca dokładnie taki obiekt.
class Queries(BaseModel):
    queries: list[str] = Field(description="Alternatywne wersje pytania użytkownika")


QUERY_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Pomagasz wyszukiwać fragmenty w bazie tekstów o starożytnej Grecji i filozofii "
     "greckiej. Teksty w bazie są po angielsku.\n"
     "Na podstawie pytania użytkownika napisz {n} różne wersje tego pytania, które "
     "pomogą znaleźć więcej pasujących fragmentów. Różnicuj je: użyj synonimów, ujmij "
     "temat ogólniej i bardziej szczegółowo, nazwij wprost osoby i pojęcia, o które chodzi.\n"
     "Pisz wersje po angielsku. Nie powtarzaj pytania oryginalnego."),
    ("human", "{question}"),
])


@dataclass
class Hit:
    """Fragment znaleziony przez co najmniej jedno zapytanie."""
    doc: Document
    best: float = 0.0                                   # najwyższe podobieństwo
    found_by: list[int] = field(default_factory=list)   # numery zapytań, które go znalazły


store = open_store(args.chunk_size, args.overlap)
embeddings = make_embeddings()
llm = make_chat_model()
query_llm = llm.with_structured_output(Queries)


def generate_queries(question: str) -> list[str]:
    try:
        result = query_llm.invoke(QUERY_PROMPT.invoke({"question": question, "n": args.n}))
        alternatives = [q.strip() for q in result.queries if q.strip()]
    except Exception as e:  # noqa: BLE001 – mały model czasem zwróci coś niepoprawnego
        print(f"   ⚠ Nie udało się wygenerować wersji pytania ({e}), szukam tylko oryginałem.")
        alternatives = []
    return [question] + alternatives[: args.n]


def search_all(queries: list[str]) -> list[list[tuple[Document, float]]]:
    # Wszystkie zapytania zamieniamy na wektory jednym wywołaniem modelu embeddingów.
    vectors = embeddings.embed_documents(queries)
    return [store.similarity_search_with_score_by_vector(v, k=args.k) for v in vectors]


def merge(all_results: list[list[tuple[Document, float]]]) -> list[Hit]:
    """Suma wyników bez duplikatów. Ten sam fragment rozpoznajemy po id z bazy."""
    hits: dict[str, Hit] = {}
    for query_no, results in enumerate(all_results):
        for doc, distance in results:
            hit = hits.setdefault(doc.id, Hit(doc=doc))
            hit.best = max(hit.best, 1 - distance)
            hit.found_by.append(query_no)
    # Na razie sortujemy po najlepszym podobieństwie. W kroku 6 zobaczysz lepszy sposób (RRF).
    return sorted(hits.values(), key=lambda h: h.best, reverse=True)


def run(question: str) -> None:
    start = time.perf_counter()
    queries = generate_queries(question)
    generate_s = time.perf_counter() - start

    print(f"\n== Zapytania (generowanie {generate_s:.1f} s) ==")
    for i, q in enumerate(queries):
        note = "   ← oryginał (tylko tego używa basic RAG)" if i == 0 else ""
        print(f"  q{i}  {q}{note}")

    start = time.perf_counter()
    all_results = search_all(queries)
    search_s = time.perf_counter() - start

    union = merge(all_results)
    basic_ids = {doc.id for doc, _ in all_results[0]}
    new_count = sum(1 for h in union if h.doc.id not in basic_ids)
    total_hits = sum(len(r) for r in all_results)

    print(f"\n== Wyniki (wyszukiwanie {search_s:.2f} s) ==")
    print(f"Basic: {len(all_results[0])} fragmenty. Multi-query: {len(queries)}×{args.k} = "
          f"{total_hits} trafień → {len(union)} unikalnych, w tym {new_count} nowych (★)")
    print(f"\n  podob.  zapytania       fragment")
    for hit in union:
        marker = " " if hit.doc.id in basic_ids else "★"
        found = " ".join(f"q{i}" for i in sorted(set(hit.found_by)))
        print(f"  {hit.best:.3f}  {found:<14} {marker} {one_line(hit.doc.page_content, 80)}")

    if args.answer:
        docs = [hit.doc for hit in union[: args.max_docs]]
        prompt = RAG_PROMPT.invoke({"context": format_docs(docs), "question": question})
        print(f"\n== Odpowiedź ({CHAT_MODEL}, {len(docs)} najlepszych fragmentów) ==")
        print_answer_stats(stream_answer(llm, prompt))


print(f"== Multi-query (n={args.n}, k={args.k}) ==")
print("Pytaj po polsku. Pusta linia kończy.")
while True:
    try:
        question = input("\nPytanie> ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if not question:
        break
    run(question)
