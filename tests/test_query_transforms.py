"""Testy technik przekształcania pytania (raglab/pipeline/query_transforms.py)."""
from raglab.pipeline.config import PipelineConfig
from raglab.pipeline.query_transforms import (
    QUERY_TRANSFORMS,
    hyde,
    multi_query,
    no_transform,
    rewrite,
)

CFG = PipelineConfig(n_queries=2)
QUESTION = "Kim byli sofiści?"


def test_rejestr_zawiera_wszystkie_techniki():
    assert list(QUERY_TRANSFORMS) == ["none", "rewrite", "hyde", "multi_query"]


def test_basic_szuka_samym_pytaniem(chat):
    assert no_transform(QUESTION, CFG) == [QUESTION]
    assert chat.calls == 0


def test_rewrite_zwraca_jedno_przepisane_zapytanie_bez_cudzyslowow(chat):
    chat.text = '"Who were the Sophists in ancient Greece?"'
    assert rewrite(QUESTION, CFG) == ["Who were the Sophists in ancient Greece?"]


def test_hyde_szuka_hipotetycznym_fragmentem(chat):
    chat.text = "The Sophists were itinerant teachers of rhetoric."
    assert hyde(QUESTION, CFG) == ["The Sophists were itinerant teachers of rhetoric."]


def test_multi_query_oryginal_i_n_wersji(chat):
    chat.structured["_Queries"] = {"queries": ["Who were the Sophists?", " ", "Protagoras", "extra"]}
    assert multi_query(QUESTION, CFG) == [QUESTION, "Who were the Sophists?", "Protagoras"]


def test_przy_bledzie_modelu_kazda_technika_wraca_do_pytania(chat):
    chat.fail = True
    for transform in (rewrite, hyde, multi_query):
        assert transform(QUESTION, CFG) == [QUESTION]


def test_pusta_odpowiedz_modelu_to_tez_powrot_do_pytania(chat):
    chat.text = '  ""  '
    assert rewrite(QUESTION, CFG) == [QUESTION]
