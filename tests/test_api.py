"""Testy REST API (raglab/api/app.py). Testy z bazą są pomijane, gdy Postgres nie działa."""
import uuid

import pytest
from fastapi.testclient import TestClient

from raglab.api.app import app
from raglab.pipeline.config import PRESETS

client = TestClient(app)


def test_opcje_zawieraja_presety_i_techniki():
    body = client.get("/lab/options").json()
    assert set(body["presets"]) == set(PRESETS)
    assert body["presets"]["rag_fusion"]["config"]["fusion"] == "rrf"
    assert "hyde" in body["query_transforms"]
    assert body["defaults"]["k"] == 4


def test_fragment_korpusu():
    body = client.get("/lab/corpus", params={"start": 0, "end": 9}).json()
    assert body == {"start": 0, "end": 9, "text": "Chapter 1"}


@pytest.mark.parametrize("params", [{"start": 10, "end": 5}, {"start": 0, "end": 10**6}])
def test_fragment_korpusu_zly_zakres(params):
    assert client.get("/lab/corpus", params=params).status_code == 400


def test_niepoprawne_id_to_422():
    assert client.get("/lab/runs/nie-uuid").status_code == 422


def test_usuwanie_indeksu_sprawdza_nazwe(database):
    assert client.delete("/lab/indexes/lab_runs").status_code == 400


def test_zbior_testowy_od_utworzenia_do_usuniecia(database):
    name = f"test-{uuid.uuid4().hex[:8]}"
    created = client.post("/lab/datasets", json={"name": name})
    assert created.status_code == 201
    dataset_id = created.json()["id"]
    try:
        assert client.post("/lab/datasets", json={"name": name}).status_code == 409

        item = client.post(f"/lab/datasets/{dataset_id}/items", json={
            "question": "Kim byli sofiści?", "reference_answer": "Nauczycielami retoryki.",
            "sources": [{"start": 100, "end": 900}],
        })
        assert item.status_code == 201
        assert item.json()["origin"] == "manual"

        bad = client.post(f"/lab/datasets/{dataset_id}/items",
                          json={"question": "?", "sources": [{"start": 5, "end": 5}]})
        assert bad.status_code == 422

        listed = {d["name"]: d for d in client.get("/lab/datasets").json()}
        assert listed[name]["item_count"] == 1

        details = client.get(f"/lab/datasets/{dataset_id}").json()
        assert details["items"][0]["sources"] == [{"start": 100, "end": 900}]

        item_id = item.json()["id"]
        assert client.delete(f"/lab/datasets/{dataset_id}/items/{item_id}").status_code == 204
        assert client.delete(f"/lab/datasets/{dataset_id}/items/{item_id}").status_code == 404
    finally:
        assert client.delete(f"/lab/datasets/{dataset_id}").status_code == 204
    assert client.get(f"/lab/datasets/{dataset_id}").status_code == 404


def test_brakujace_obiekty_to_404(database):
    missing = uuid.uuid4()
    for path in (f"/lab/runs/{missing}", f"/lab/datasets/{missing}",
                 f"/lab/evaluations/{missing}"):
        assert client.get(path).status_code == 404
