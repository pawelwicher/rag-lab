"""Testy ustawień potoku i presetów (raglab/pipeline/config.py)."""
import pytest

from raglab.pipeline.config import PRESET_DESCRIPTIONS, PRESETS, PipelineConfig, preset


def test_preset_z_nadpisaniem():
    cfg = preset("rag_fusion", top=4)
    assert (cfg.query_transform, cfg.fusion, cfg.top) == ("multi_query", "rrf", 4)


def test_nadpisanie_wygrywa_z_presetem():
    assert preset("multi_query", fusion="rrf").fusion == "rrf"


@pytest.mark.parametrize("name", PRESETS)
def test_kazdy_preset_jest_poprawny_i_opisany(name):
    assert isinstance(preset(name), PipelineConfig)
    assert PRESET_DESCRIPTIONS[name]


def test_nieznana_technika_podaje_dostepne():
    with pytest.raises(ValueError, match="dostępne: none, rewrite, hyde, multi_query"):
        PipelineConfig(query_transform="step_back")


def test_literowka_w_fuzji():
    with pytest.raises(ValueError, match="fusion"):
        PipelineConfig(fusion="rff")


def test_nieznany_preset():
    with pytest.raises(ValueError, match="preset"):
        preset("nie_ma_takiego")


@pytest.mark.parametrize("overlap", [-1, 1000, 1500])
def test_niepoprawna_zakladka(overlap):
    with pytest.raises(ValueError, match="overlap"):
        PipelineConfig(chunk_size=1000, overlap=overlap)


def test_ustawien_nie_da_sie_zmienic():
    cfg = PipelineConfig()
    with pytest.raises(Exception):
        cfg.k = 10
