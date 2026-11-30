"""Indeksy w pgvector: lista, budowa, usuwanie.

    python scripts/build_index.py --list                         # jakie warianty są w bazie
    python scripts/build_index.py                                # wariant domyślny 1000/200
    python scripts/build_index.py --chunk-size 300 --overlap 50
    python scripts/build_index.py --reset                        # zbuduj od nowa
    python scripts/build_index.py --drop chunks_bge_m3_c300_o50  # usuń wariant
"""
import argparse
import sys
import time

from raglab.db import DatabaseUnavailableError
from raglab.indexing import build_index
from raglab.store import IndexNotFoundError, drop_index, list_indexes, table_name

parser = argparse.ArgumentParser(description="Indeksy w pgvector")
parser.add_argument("--chunk-size", type=int, default=1000)
parser.add_argument("--overlap", type=int, default=200)
parser.add_argument("--reset", action="store_true", help="usuń istniejący wariant i zbuduj od nowa")
parser.add_argument("--list", action="store_true", help="pokaż warianty w bazie")
parser.add_argument("--drop", metavar="TABELA", help="usuń wariant o podanej nazwie tabeli")
args = parser.parse_args()


def show_progress(done: int, total: int) -> None:
    print(f"\r   Zapisano {done}/{total}", end="", flush=True)


try:
    if args.list:
        indexes = list_indexes()
        if not indexes:
            print("Brak indeksów w bazie.")
        for index in indexes:
            note = "" if index["usable"] else "   (inny model embeddingów)"
            print(f"   {index['table']:<40} {index['chunks']:>6} fragmentów{note}")
    elif args.drop:
        drop_index(args.drop)
        print(f"Usunięto {args.drop}.")
    else:
        print(f"== Indeksowanie: {table_name(args.chunk_size, args.overlap)} ==")
        start = time.perf_counter()
        count = build_index(args.chunk_size, args.overlap, reset=args.reset,
                            on_progress=show_progress)
        print(f"\n   Gotowe: {count} fragmentów w {time.perf_counter() - start:.1f} s")
except (DatabaseUnavailableError, FileExistsError, IndexNotFoundError, ValueError) as e:
    sys.exit(f"❌ {e}")
