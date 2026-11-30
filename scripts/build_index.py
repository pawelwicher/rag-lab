"""Budowa i lista indeksów w pgvector (logika z kroku 3, teraz w raglab/indexing.py).

    python scripts/build_index.py --list                         # jakie warianty są w bazie
    python scripts/build_index.py                                # wariant domyślny 1000/200
    python scripts/build_index.py --chunk-size 300 --overlap 50
    python scripts/build_index.py --reset                        # zbuduj od nowa
"""
import argparse
import sys
import time

from raglab.indexing import build_index
from raglab.store import DatabaseUnavailableError, list_indexes, table_name

parser = argparse.ArgumentParser(description="Budowa indeksu w pgvector")
parser.add_argument("--chunk-size", type=int, default=1000)
parser.add_argument("--overlap", type=int, default=200)
parser.add_argument("--reset", action="store_true", help="usuń istniejący wariant i zbuduj od nowa")
parser.add_argument("--list", action="store_true", help="pokaż warianty w bazie i zakończ")
args = parser.parse_args()


def show_progress(done: int, total: int) -> None:
    print(f"\r   Zapisano {done}/{total}", end="", flush=True)


try:
    if args.list:
        indexes = list_indexes()
        print("== Indeksy w bazie ==" if indexes else "Brak indeksów w bazie.")
        for name, rows in indexes:
            print(f"   {name:<40} {rows:>6} fragmentów")
    else:
        print(f"== Indeksowanie: {table_name(args.chunk_size, args.overlap)} ==")
        start = time.perf_counter()
        count = build_index(args.chunk_size, args.overlap, reset=args.reset,
                            on_progress=show_progress)
        elapsed = time.perf_counter() - start
        print(f"\n   Gotowe: {count} fragmentów w {elapsed:.1f} s")
except (DatabaseUnavailableError, FileExistsError) as e:
    sys.exit(f"❌ {e}")
