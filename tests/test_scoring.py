"""Testy metryk ewaluacji (raglab/evaluation/scoring.py)."""
import pytest

from raglab.evaluation.scoring import MIN_OVERLAP, aggregate, covers, overlap, retrieval_metrics


def chunk(start: int, length: int) -> dict:
    return {"id": str(start), "text": "x" * length, "start_index": start,
            "similarity": 0.5, "score": 0.5, "found_by": ["q0#1"]}


SOURCE = {"start": 1000, "end": 2000}


def test_overlap():
    assert overlap(0, 10, 5, 20) == 5
    assert overlap(0, 10, 10, 20) == 0
    assert overlap(0, 100, 20, 30) == 10


def test_fragment_trafia_gdy_wspolne_co_najmniej_min_overlap():
    assert covers(chunk(1000, 1000), SOURCE)                       # ten sam zakres
    assert covers(chunk(2000 - MIN_OVERLAP, 500), SOURCE)          # zahacza dokładnie MIN_OVERLAP
    assert not covers(chunk(2000 - MIN_OVERLAP + 1, 500), SOURCE)  # o znak za mało
    assert not covers(chunk(3000, 500), SOURCE)                    # zupełnie gdzie indziej


def test_krotkie_zrodlo_wystarczy_polowa():
    short = {"start": 0, "end": 40}
    assert covers(chunk(20, 100), short)        # 20 wspólnych = połowa
    assert not covers(chunk(21, 100), short)    # 19 wspólnych


def test_metryki_pozycja_pierwszego_trafienia():
    context = [chunk(5000, 500), chunk(1000, 1000), chunk(1500, 1000)]
    metrics = retrieval_metrics(context, [SOURCE])
    assert metrics == {"hit": True, "reciprocal_rank": 0.5, "recall": 1.0}


def test_metryki_bez_trafienia():
    assert retrieval_metrics([chunk(5000, 500)], [SOURCE]) == \
        {"hit": False, "reciprocal_rank": 0.0, "recall": 0.0}


def test_recall_przy_kilku_zrodlach():
    sources = [SOURCE, {"start": 8000, "end": 9000}]
    assert retrieval_metrics([chunk(1000, 1000)], sources)["recall"] == 0.5


def test_agregaty_na_preset():
    def result(preset, hit, rr, correct, seconds):
        return {"preset": preset, "hit": hit, "reciprocal_rank": rr, "recall": float(hit),
                "correct": correct, "seconds": seconds, "llm_calls": 1,
                "input_tokens": 100, "output_tokens": 10}

    summary = aggregate([
        result("basic", True, 1.0, True, 2.0),
        result("basic", False, 0.0, None, 4.0),
        result("hyde", True, 0.5, False, 3.0),
    ])
    assert list(summary) == ["basic", "hyde"]
    assert summary["basic"]["hit_rate"] == 0.5
    assert summary["basic"]["mrr"] == 0.5
    assert summary["basic"]["judged"] == 1
    assert summary["basic"]["accuracy"] == 1.0
    assert summary["basic"]["avg_seconds"] == pytest.approx(3.0)
    assert summary["hyde"]["accuracy"] == 0.0


def test_agregaty_bez_oceny_sedziego():
    rows = [{"preset": "basic", "hit": True, "reciprocal_rank": 1.0, "recall": 1.0,
             "correct": None, "seconds": 1.0, "llm_calls": 1, "input_tokens": 1,
             "output_tokens": 1}]
    assert aggregate(rows)["basic"]["accuracy"] is None
