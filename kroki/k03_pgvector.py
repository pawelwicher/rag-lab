"""Krok 3: trwały indeks w Postgresie z pgvector.

Najpierw uruchom bazę:  docker compose up -d

    python kroki/k03_pgvector.py index              # raz: podział + embeddingi + zapis
    python kroki/k03_pgvector.py search             # ile razy chcesz – bez liczenia embeddingów
    python kroki/k03_pgvector.py tables             # jakie warianty indeksu są w bazie

    python kroki/k03_pgvector.py index --chunk-size 300 --overlap 50
    python kroki/k03_pgvector.py search --chunk-size 300 --overlap 50 --k 3
    python kroki/k03_pgvector.py index --reset      # zbuduj wariant od nowa

W kroku 2 embeddingi znikały po zakończeniu skryptu. Teraz liczymy je raz,
zapisujemy w tabeli, a wyszukiwanie liczy tylko jeden wektor: pytania.
"""
import argparse
import sys
import time

from langchain_postgres import PGVectorStore
from sqlalchemy import create_engine, inspect, text

from wspolne import (
    DATABASE_URL,
    load_chunks,
    make_embeddings,
    make_pg_engine,
    one_line,
    table_name,
)

BATCH = 64

parser = argparse.ArgumentParser(description="Indeks w pgvector")
commands = parser.add_subparsers(dest="command", required=True)
for name, help_text in [
    ("index", "zbuduj indeks (podział + embeddingi + zapis do bazy)"),
    ("search", "wyszukuj w istniejącym indeksie"),
    ("tables", "pokaż warianty indeksu zapisane w bazie"),
]:
    cmd = commands.add_parser(name, help=help_text)
    cmd.add_argument("--chunk-size", type=int, default=1000)
    cmd.add_argument("--overlap", type=int, default=200)
    if name == "index":
        cmd.add_argument("--reset", action="store_true", help="usuń i zbuduj od nowa")
    if name == "search":
        cmd.add_argument("--k", type=int, default=4)
args = parser.parse_args()

# Do drobnych zapytań administracyjnych wystarczy zwykłe, synchroniczne połączenie.
admin = create_engine(DATABASE_URL)
try:
    with admin.connect() as conn:
        conn.execute(text("SELECT 1"))
except Exception as e:  # noqa: BLE001
    sys.exit(f"❌ Brak połączenia z bazą ({DATABASE_URL}): {e}\n   Uruchom: docker compose up -d")

TABLE = table_name(args.chunk_size, args.overlap)
table_exists = inspect(admin).has_table(TABLE)


def list_tables() -> None:
    names = [t for t in inspect(admin).get_table_names() if t.startswith("chunks_")]
    if not names:
        print("Brak indeksów w bazie. Zbuduj pierwszy:  python kroki/k03_pgvector.py index")
        return
    with admin.connect() as conn:
        for t in sorted(names):
            rows = conn.execute(text(f'SELECT count(*) FROM "{t}"')).scalar()
            print(f"   {t:<40} {rows:>6} fragmentów")


if args.command == "tables":
    print("== Indeksy w bazie ==")
    list_tables()

elif args.command == "index":
    if table_exists and not args.reset:
        sys.exit(
            f"Tabela {TABLE} już istnieje. Dopisanie tych samych fragmentów drugi raz\n"
            "zrobiłoby duplikaty. Użyj --reset, żeby zbudować ją od nowa."
        )

    embeddings = make_embeddings()
    vector_size = len(embeddings.embed_query("wymiar"))  # zależy od modelu: bge-m3 → 1024

    engine = make_pg_engine()
    engine.init_vectorstore_table(
        table_name=TABLE, vector_size=vector_size, overwrite_existing=args.reset
    )
    store = PGVectorStore.create_sync(
        engine=engine, table_name=TABLE, embedding_service=embeddings
    )

    chunks = load_chunks(args.chunk_size, args.overlap)
    print(f"== Indeksowanie: {TABLE} ==")
    print(f"Fragmentów: {len(chunks)}, wymiar wektora: {vector_size}")

    start = time.perf_counter()
    for i in range(0, len(chunks), BATCH):
        store.add_documents(chunks[i : i + BATCH])
        print(f"\r   Zapisano {min(i + BATCH, len(chunks))}/{len(chunks)}", end="", flush=True)
    elapsed = time.perf_counter() - start
    print(f"\n   Czas: {elapsed:.1f} s ({len(chunks) / elapsed:.0f} fragmentów/s)")
    print(f"\nGotowe. Teraz:  python kroki/k03_pgvector.py search "
          f"--chunk-size {args.chunk_size} --overlap {args.overlap}")

elif args.command == "search":
    if not table_exists:
        print(f"Nie ma tabeli {TABLE}. Dostępne indeksy:")
        list_tables()
        sys.exit(1)

    embeddings = make_embeddings()
    store = PGVectorStore.create_sync(
        engine=make_pg_engine(), table_name=TABLE, embedding_service=embeddings
    )

    print(f"== Wyszukiwanie w {TABLE} ==")
    print("Pytaj po polsku albo po angielsku. Pusta linia kończy.")
    while True:
        try:
            query = input("\nPytanie> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query:
            break

        # Dwa etapy osobno, żeby zobaczyć, który kosztuje więcej.
        start = time.perf_counter()
        query_vector = embeddings.embed_query(query)
        embed_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        results = store.similarity_search_with_score_by_vector(query_vector, k=args.k)
        db_ms = (time.perf_counter() - start) * 1000

        # PGVectorStore zwraca ODLEGŁOŚĆ kosinusową (mniej = bliżej),
        # a nie podobieństwo jak InMemoryVectorStore w kroku 2. Podobieństwo = 1 - odległość.
        for rank, (chunk, distance) in enumerate(results, 1):
            print(
                f"{rank}. odl. {distance:.3f} (podob. {1 - distance:.3f})  "
                f"{one_line(chunk.page_content, 100)}"
            )
        print(f"   Embedding pytania: {embed_ms:.0f} ms, zapytanie do bazy: {db_ms:.0f} ms")

        best = results[0][0]
        print(f"\n   Najlepszy fragment (start_index {best.metadata.get('start_index')}):")
        print("   " + best.page_content.replace("\n", "\n   "))
