"""Testy mieszczenia kontekstu w oknie modelu (raglab/pipeline/budget.py)."""
from raglab.pipeline.budget import PER_CHUNK_OVERHEAD, estimate_tokens, fit_to_budget


def chunk(item_id: str, length: int) -> dict:
    return {"id": item_id, "text": "x" * length, "start_index": 0,
            "similarity": 0.5, "score": 0.5, "found_by": ["q0#1"]}


def test_szacunek_tokenow_zaokragla_w_gore():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abc") == 1
    assert estimate_tokens("abcd") == 2


def test_wszystko_sie_miesci():
    chunks = [chunk("a", 30), chunk("b", 30)]
    kept, used = fit_to_budget(chunks, limit=1000)
    assert [c["id"] for c in kept] == ["a", "b"]
    assert used == 2 * (10 + PER_CHUNK_OVERHEAD)


def test_odrzuca_od_konca_rankingu():
    chunks = [chunk("a", 300), chunk("b", 300), chunk("c", 300)]   # po 100 + 4 tokeny
    kept, used = fit_to_budget(chunks, limit=220)
    assert [c["id"] for c in kept] == ["a", "b"]
    assert used == 208


def test_nie_przeskakuje_do_krotszych_dalej_w_rankingu():
    # "c" by się zmieścił, ale "b" przed nim nie – zatrzymujemy się na "b".
    chunks = [chunk("a", 300), chunk("b", 3000), chunk("c", 30)]
    kept, _ = fit_to_budget(chunks, limit=200)
    assert [c["id"] for c in kept] == ["a"]


def test_zerowy_limit():
    assert fit_to_budget([chunk("a", 30)], limit=0) == ([], 0)
