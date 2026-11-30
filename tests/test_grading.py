"""Testy gradera i trasy po ocenie (grading.py, nodes.route_after_grading)."""
from types import SimpleNamespace

from raglab.pipeline.config import PipelineConfig
from raglab.pipeline.grading import grade_chunks
from raglab.pipeline.nodes import MAX_RETRIES, route_after_grading


def chunk(item_id: str) -> dict:
    return {"id": item_id, "text": item_id, "start_index": 0,
            "similarity": 0.5, "score": 0.5, "found_by": ["q0#1"]}


CHUNKS = [chunk("a"), chunk("b"), chunk("c")]


def test_dzieli_na_przydatne_i_odrzucone(chat):
    chat.structured["_Grades"] = {"relevant": [True, False, True]}
    kept, rejected = grade_chunks("?", CHUNKS)
    assert [c["id"] for c in kept] == ["a", "c"]
    assert [c["id"] for c in rejected] == ["b"]
    assert all(c["relevant"] for c in kept) and not rejected[0]["relevant"]


def test_zla_dlugosc_listy_zostawia_wszystko(chat):
    chat.structured["_Grades"] = {"relevant": [True]}
    assert grade_chunks("?", CHUNKS) == (CHUNKS, [])


def test_blad_modelu_zostawia_wszystko(chat):
    chat.fail = True
    assert grade_chunks("?", CHUNKS) == (CHUNKS, [])


def test_bez_fragmentow_nie_wola_modelu(chat):
    assert grade_chunks("?", []) == ([], [])
    assert chat.calls == 0


def runtime(**settings) -> SimpleNamespace:
    return SimpleNamespace(context=PipelineConfig(**settings))


def test_trasa_bez_gradera_zawsze_do_fit_context():
    assert route_after_grading({"context": []}, runtime()) == "fit_context"


def test_trasa_gdy_grader_odrzucil_wszystko_ponawia_wyszukiwanie():
    assert route_after_grading({"context": []}, runtime(grade=True)) == "retry_search"


def test_trasa_ponawia_najwyzej_max_retries_razy():
    state = {"context": [], "attempts": MAX_RETRIES}
    assert route_after_grading(state, runtime(grade=True)) == "fit_context"


def test_trasa_gdy_cos_zostalo_idzie_dalej():
    assert route_after_grading({"context": CHUNKS}, runtime(grade=True)) == "fit_context"
