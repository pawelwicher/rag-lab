"""Ewaluacja presetów na zbiorze testowym.

    python scripts/evaluate.py --list                             # zbiory testowe
    python scripts/evaluate.py grecja-20                          # wszystkie presety
    python scripts/evaluate.py grecja-20 --presets basic rag_fusion --k 6
    python scripts/evaluate.py grecja-20 --no-judge               # bez oceny odpowiedzi (szybciej)

Zbiór można podać nazwą albo id.
"""
import argparse
import sys

from _console import add_config_overrides, config_overrides, one_line, setup_logging

from raglab import repository
from raglab.db import DatabaseUnavailableError
from raglab.evaluation.runner import run_evaluation
from raglab.pipeline.config import PRESETS
from raglab.store import IndexNotFoundError

setup_logging()
parser = argparse.ArgumentParser(description="Ewaluacja presetów na zbiorze testowym")
parser.add_argument("dataset", nargs="?", help="nazwa albo id zbioru")
parser.add_argument("--list", action="store_true", help="pokaż zbiory testowe")
parser.add_argument("--presets", nargs="+", choices=list(PRESETS), default=list(PRESETS))
parser.add_argument("--no-judge", action="store_true", help="bez LLM-sędziego")
add_config_overrides(parser)
args = parser.parse_args()


def percent(value: float | None) -> str:
    return "–" if value is None else f"{value:.0%}"


def show_progress(event: dict) -> None:
    hit = "trafił" if event["hit"] else "pudło "
    verdict = {True: "dobrze", False: "źle", None: "–"}[event["correct"]]
    print(f"   [{event['done']:>3}/{event['total']}] {event['preset']:<12} {hit}  "
          f"{verdict:<7} {one_line(event['question'], 70)}")


try:
    if args.list or not args.dataset:
        for ds in repository.list_datasets():
            print(f"   {ds['name']:<30} pytań: {ds['item_count']:<5} {ds['id']}")
        raise SystemExit
    found = next((ds for ds in repository.list_datasets()
                  if args.dataset in (ds["name"], ds["id"])), None)
    if found is None:
        sys.exit(f"❌ Nie ma zbioru {args.dataset!r} (lista: --list)")

    print(f"== Ewaluacja: {found['name']} (pytań: {found['item_count']}, "
          f"presetów: {len(args.presets)}) ==")
    result = run_evaluation(found["id"], presets=args.presets, overrides=config_overrides(args),
                            judge=not args.no_judge, on_progress=show_progress)
except (DatabaseUnavailableError, IndexNotFoundError, LookupError, ValueError) as e:
    sys.exit(f"❌ {e}")

print("\n== Wyniki ==")
print(f"   {'preset':<13}{'trafienia':>10}{'MRR':>7}{'recall':>8}{'poprawne':>10}"
      f"{'czas śr.':>10}{'LLM śr.':>9}{'tok. we śr.':>13}")
for name, s in result["summary"].items():
    print(f"   {name:<13}{percent(s['hit_rate']):>10}{s['mrr']:>7.2f}{percent(s['recall']):>8}"
          f"{percent(s['accuracy']):>10}{s['avg_seconds']:>9.1f}s{s['avg_llm_calls']:>9.1f}"
          f"{s['avg_input_tokens']:>13.0f}")
print(f"\nId ewaluacji: {result['evaluation_id']}")
