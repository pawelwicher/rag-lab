"""Generuje zbiór testowy: pytania i odpowiedzi wzorcowe z losowych fragmentów korpusu.

    python scripts/make_dataset.py "grecja-20" --size 20
    python scripts/make_dataset.py "grecja-50" --size 50 --seed 7 --chunk-size 1000 --overlap 200
"""
import argparse
import sys

from _console import one_line, setup_logging

from raglab.db import DatabaseUnavailableError
from raglab.evaluation.dataset import generate_dataset
from raglab.store import IndexNotFoundError

setup_logging()
parser = argparse.ArgumentParser(description="Generowanie zbioru testowego")
parser.add_argument("name", help="nazwa zbioru (unikalna)")
parser.add_argument("--size", type=int, default=20, help="ile pytań")
parser.add_argument("--seed", type=int, default=42, help="ziarno losowania fragmentów")
parser.add_argument("--chunk-size", type=int, default=1000, help="z którego indeksu losować")
parser.add_argument("--overlap", type=int, default=200)
args = parser.parse_args()


def show_progress(event: dict) -> None:
    print(f"   [{event['done']:>3}/{event['total']}] {one_line(event['question'], 100)}")


try:
    result = generate_dataset(args.name, args.size, chunk_size=args.chunk_size,
                              overlap=args.overlap, seed=args.seed, on_progress=show_progress)
except (DatabaseUnavailableError, IndexNotFoundError, ValueError) as e:
    sys.exit(f"❌ {e}")
print(f"\nGotowe. Pytań: {result['created']}, pominiętych fragmentów: {result['skipped']}.")
print(f"Id zbioru: {result['dataset_id']}")
