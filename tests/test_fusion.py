"""Testy łączenia rankingów (raglab/pipeline/fusion.py). Uruchom:  pytest -v"""
import pytest

from raglab.pipeline.config import PipelineConfig
from raglab.pipeline.fusion import max_similarity, merge, reciprocal_rank_fusion

CFG = PipelineConfig()


def ranking(query_no: int, *items) -> list[dict]:
    """Ranking z kolejnych id albo par (id, podobieństwo), od najlepszego."""
    chunks = []
    for position, item in enumerate(items, 1):
        item_id, similarity = item if isinstance(item, tuple) else (item, 0.5)
        chunks.append({
            "id": item_id, "text": item_id, "start_index": 0,
            "similarity": similarity, "score": similarity,
            "found_by": [f"q{query_no}#{position}"],
        })
    return chunks


def ids(chunks: list[dict]) -> list[str]:
    return [c["id"] for c in chunks]


@pytest.mark.parametrize("fusion", [max_similarity, reciprocal_rank_fusion])
def test_jeden_ranking_zachowuje_kolejnosc(fusion):
    single = ranking(0, ("a", 0.9), ("b", 0.8), ("c", 0.7))
    assert ids(fusion([single], CFG)) == ["a", "b", "c"]


def test_wzor_rrf():
    result = reciprocal_rank_fusion([ranking(0, "a", "b"), ranking(1, "b")], CFG)
    scores = {c["id"]: c["score"] for c in result}
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)


def test_zgodnosc_zapytan_wygrywa_z_jednym_pierwszym_miejscem():
    # "x" jest pierwszy tylko w jednym rankingu, "y" jest drugi we wszystkich trzech.
    rankings = [ranking(0, "x", "y"), ranking(1, "a", "y"), ranking(2, "b", "y")]
    assert ids(reciprocal_rank_fusion(rankings, CFG))[0] == "y"


def test_max_w_tej_samej_sytuacji_wybiera_pojedynczy_wysoki_wynik():
    rankings = [
        ranking(0, ("x", 0.72), ("y", 0.70)),
        ranking(1, ("a", 0.69), ("y", 0.70)),
        ranking(2, ("b", 0.68), ("y", 0.70)),
    ]
    assert ids(max_similarity(rankings, CFG))[0] == "x"


def test_rrf_nie_zalezy_od_skali_podobienstw():
    # Pytanie po polsku daje niższe podobieństwa niż wersje po angielsku.
    polish = ranking(0, ("p1", 0.45), ("p2", 0.44))
    english = ranking(1, ("e1", 0.80), ("e2", 0.79))
    assert ids(max_similarity([polish, english], CFG))[:2] == ["e1", "e2"]
    assert set(ids(reciprocal_rank_fusion([polish, english], CFG))[:2]) == {"p1", "e1"}


def test_male_rrf_k_premiuje_pierwsze_miejsca():
    # "A" jest pierwszy w jednym rankingu, "B" jest piąty w dwóch.
    rankings = [ranking(0, "A", "x1", "x2", "x3", "B"), ranking(1, "y1", "y2", "y3", "y4", "B")]
    assert ids(reciprocal_rank_fusion(rankings, PipelineConfig(rrf_k=1)))[0] == "A"   # 1/2 > 2/6
    assert ids(reciprocal_rank_fusion(rankings, PipelineConfig(rrf_k=60)))[0] == "B"  # 1/61 < 2/65


def test_duplikat_w_jednym_rankingu_liczy_sie_raz():
    result = reciprocal_rank_fusion([ranking(0, "a", "a", "b")], CFG)
    assert {c["id"]: c["score"] for c in result}["a"] == pytest.approx(1 / 61)


def test_remis_wygrywa_fragment_ktory_pojawil_sie_pierwszy():
    assert ids(reciprocal_rank_fusion([ranking(0, "a"), ranking(1, "b")], CFG)) == ["a", "b"]


@pytest.mark.parametrize("fusion", [max_similarity, reciprocal_rank_fusion])
def test_puste_wejscie(fusion):
    assert fusion([], CFG) == []
    assert fusion([[]], CFG) == []


def test_merge_laczy_miejsca_i_bierze_najlepsze_podobienstwo_bez_zmiany_wejscia():
    first = ranking(0, ("a", 0.6))
    second = ranking(1, ("b", 0.9), ("a", 0.8))
    merged = merge([first, second])
    assert merged["a"]["found_by"] == ["q0#1", "q1#2"]
    assert merged["a"]["similarity"] == 0.8
    assert first[0]["found_by"] == ["q0#1"]   # wejście nietknięte
