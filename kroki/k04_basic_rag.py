"""Krok 4: basic RAG ze streamingiem.

Wymaga indeksu z kroku 3 (python kroki/k03_pgvector.py index).

    python kroki/k04_basic_rag.py                   # RAG: wyszukanie + odpowiedź
    python kroki/k04_basic_rag.py --show-prompt     # pokaż dokładnie, co dostaje model
    python kroki/k04_basic_rag.py --no-context      # model bez fragmentów, „z głowy”
    python kroki/k04_basic_rag.py --k 2

RAG to trzy kroki: znajdź fragmenty (retrieval), wklej je do promptu (augmentation),
każ modelowi odpowiedzieć na ich podstawie (generation). Wyszukiwanie znasz z kroków
2–3, teraz dochodzi model, który fragmenty czyta.
"""
import argparse
import time

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from wspolne import CHAT_MODEL, NUM_CTX, make_chat_model, one_line, open_store

parser = argparse.ArgumentParser(description="Basic RAG ze streamingiem")
parser.add_argument("--chunk-size", type=int, default=1000)
parser.add_argument("--overlap", type=int, default=200)
parser.add_argument("--k", type=int, default=4, help="ile fragmentów dać modelowi")
parser.add_argument("--show-prompt", action="store_true", help="wypisz pełny prompt")
parser.add_argument("--no-context", action="store_true", help="pytaj model bez fragmentów")
args = parser.parse_args()

# Prompt RAG. Fragmenty są ponumerowane, żeby model mógł się do nich odwoływać –
# to zalążek przypisów, które dokładniej obejrzymy później.
RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Jesteś asystentem, który odpowiada na pytania wyłącznie na podstawie "
     "podanych fragmentów tekstu.\n"
     "Zasady:\n"
     "- Odpowiadaj po polsku, nawet jeśli fragmenty są po angielsku.\n"
     "- Korzystaj tylko z informacji zawartych we fragmentach, nie dodawaj własnej wiedzy.\n"
     "- Po każdym stwierdzeniu podaj w nawiasie kwadratowym numer fragmentu, "
     "z którego pochodzi, np. [2].\n"
     "- Jeśli fragmenty nie zawierają odpowiedzi, napisz: "
     "„Nie znalazłem tego w dostępnych fragmentach.”"),
    ("human", "Fragmenty:\n\n{context}\n\nPytanie: {question}"),
])

# Dla porównania: to samo pytanie bez żadnego kontekstu.
PLAIN_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Odpowiadaj po polsku, zwięźle."),
    ("human", "{question}"),
])


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(f"[{i}] {doc.page_content}" for i, doc in enumerate(docs, 1))


store = None if args.no_context else open_store(args.chunk_size, args.overlap)
llm = make_chat_model()


def answer(question: str) -> None:
    # 1. Retrieval – jak w kroku 3
    if store is not None:
        start = time.perf_counter()
        results = store.similarity_search_with_score(question, k=args.k)
        retrieval_s = time.perf_counter() - start

        print(f"\n== Fragmenty ({retrieval_s:.2f} s) ==")
        for i, (doc, distance) in enumerate(results, 1):
            print(f"[{i}] podob. {1 - distance:.3f}  {one_line(doc.page_content, 100)}")
        docs = [doc for doc, _ in results]

        # 2. Augmentation – fragmenty trafiają do promptu jako zwykły tekst
        prompt = RAG_PROMPT.invoke({"context": format_docs(docs), "question": question})
    else:
        prompt = PLAIN_PROMPT.invoke({"question": question})

    if args.show_prompt:
        print("\n== Prompt wysłany do modelu ==")
        for message in prompt.to_messages():
            print(f"--- {message.type} ---\n{message.content}")

    # 3. Generation – odpowiedź przychodzi token po tokenie
    print(f"\n== Odpowiedź ({CHAT_MODEL}) ==")
    start = time.perf_counter()
    first_token_s = None
    full = None
    for chunk in llm.stream(prompt):
        if first_token_s is None and chunk.content:
            first_token_s = time.perf_counter() - start
        print(chunk.content, end="", flush=True)
        full = chunk if full is None else full + chunk  # kawałki sklejają się w całą wiadomość
    total_s = time.perf_counter() - start

    usage = (full.usage_metadata if full is not None else None) or {}
    tokens_in = usage.get("input_tokens", 0)
    tokens_out = usage.get("output_tokens", 0)
    print("\n" + "-" * 60)
    print(f"Pierwszy token po {first_token_s or 0:.1f} s, całość {total_s:.1f} s")
    print(f"Tokeny: wejście {tokens_in} (z {NUM_CTX} dostępnych, "
          f"{tokens_in / NUM_CTX:.0%}), wyjście {tokens_out}")


mode = "bez kontekstu" if args.no_context else f"RAG, k={args.k}"
print(f"== Basic RAG ({mode}) ==")
print("Pytaj po polsku. Pusta linia kończy.")
while True:
    try:
        question = input("\nPytanie> ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if not question:
        break
    answer(question)
