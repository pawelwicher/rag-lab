"""Testy łączenia rankingów (krok 6). Uruchom:  pytest -v"""
import pytest

from fusion import max_score_fusion, reciprocal_rank_fusion


def ids(result: list[tuple[str, float]]) -> list[str]:
    return [item for item, _ in result]


def test_jeden_ranking_zachowuje_kolejnosc():
    assert ids(reciprocal_rank_fusion([["a", "b", "c"]])) == ["a", "b", "c"]


def test_wzor_rrf():
    scores = dict(reciprocal_rank_fusion([["a", "b"], ["b"]], k=60))
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)


def test_zgodnosc_zapytan_wygrywa_z_jednym_pierwszym_miejscem():
    # "x" jest pierwszy tylko w jednym rankingu, "y" jest drugi we wszystkich trzech.
    rankings = [["x", "y"], ["a", "y"], ["b", "y"]]
    assert ids(reciprocal_rank_fusion(rankings))[0] == "y"


def test_max_score_w_tej_samej_sytuacji_wybiera_pojedynczy_wysoki_wynik():
    # Ta sama sytuacja co wyżej, ale w wersji z kroku 5 (najlepsze podobieństwo).
    scored = [
        [("x", 0.72), ("y", 0.70)],
        [("a", 0.69), ("y", 0.70)],
        [("b", 0.68), ("y", 0.70)],
    ]
    assert ids(max_score_fusion(scored))[0] == "x"


def test_rrf_nie_zalezy_od_skali_podobienstw():
    # Pytanie po polsku daje niższe podobieństwa niż wersje po angielsku.
    polish = [("p1", 0.45), ("p2", 0.44)]
    english = [("e1", 0.80), ("e2", 0.79)]

    # Najlepsze podobieństwo: angielskie wyniki wypychają polskie z góry rankingu.
    assert ids(max_score_fusion([polish, english]))[:2] == ["e1", "e2"]

    # RRF: pierwsze miejsca z obu list trafiają na górę razem.
    rankings = [[i for i, _ in polish], [i for i, _ in english]]
    assert set(ids(reciprocal_rank_fusion(rankings))[:2]) == {"p1", "e1"}


def test_male_k_premiuje_pierwsze_miejsca():
    # "A" jest pierwszy w jednym rankingu, "B" jest piąty w dwóch.
    rankings = [["A", "x1", "x2", "x3", "B"], ["y1", "y2", "y3", "y4", "B"]]
    assert ids(reciprocal_rank_fusion(rankings, k=1))[0] == "A"   # 1/2 > 2/6
    assert ids(reciprocal_rank_fusion(rankings, k=60))[0] == "B"  # 1/61 < 2/65


def test_duplikat_w_jednym_rankingu_liczy_sie_raz():
    scores = dict(reciprocal_rank_fusion([["a", "a", "b"]]))
    assert scores["a"] == pytest.approx(1 / 61)


def test_remis_wygrywa_fragment_ktory_pojawil_sie_pierwszy():
    assert ids(reciprocal_rank_fusion([["a"], ["b"]])) == ["a", "b"]


def test_puste_wejscie():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[]]) == []
    assert max_score_fusion([]) == []
