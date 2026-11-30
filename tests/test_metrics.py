"""Testy pomiarów (raglab/pipeline/metrics.py) – bez Ollamy, na podstawionym modelu."""
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from raglab.pipeline.metrics import count_usage, measured, summarize

USAGE = {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}


class FakeChat(BaseChatModel):
    """Udaje model, który – jak Ollama – raportuje zużycie tokenów."""

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        message = AIMessage(content="ok", usage_metadata=USAGE)
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        # Jak Ollama: tekst w kawałkach, zużycie tokenów w ostatnim kawałku.
        yield ChatGenerationChunk(message=AIMessageChunk(content="o"))
        yield ChatGenerationChunk(message=AIMessageChunk(content="k", usage_metadata=USAGE))


def test_count_usage_liczy_wywolania_i_tokeny():
    with count_usage() as counter:
        FakeChat().invoke("pytanie")
        FakeChat().invoke("pytanie")
    assert counter.as_usage() == {"llm_calls": 2, "input_tokens": 20, "output_tokens": 4}


def test_count_usage_dziala_tez_przy_streamingu():
    with count_usage() as counter:
        list(FakeChat().stream("pytanie"))
    assert counter.as_usage() == {"llm_calls": 1, "input_tokens": 10, "output_tokens": 2}


def test_poza_blokiem_nic_nie_jest_liczone():
    with count_usage() as counter:
        pass
    FakeChat().invoke("pytanie")
    assert counter.llm_calls == 0


def test_measured_dopisuje_czas_i_uzycie_pod_nazwa_wezla():
    def my_node(state, runtime):
        FakeChat().invoke(state["question"])
        return {"answer": "ok"}

    update = measured(my_node)({"question": "?"}, runtime=None)
    assert update["answer"] == "ok"
    assert update["timings"]["my_node"] >= 0
    assert update["usage"]["my_node"] == {"llm_calls": 1, "input_tokens": 10, "output_tokens": 2}


def test_measured_zachowuje_nazwe_funkcji():
    def retrieve(state, runtime):
        return {}
    assert measured(retrieve).__name__ == "retrieve"


def test_summarize_sumuje_wezly():
    state = {
        "timings": {"a": 1.0, "b": 2.5},
        "usage": {
            "a": {"llm_calls": 1, "input_tokens": 100, "output_tokens": 10},
            "b": {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0},
        },
    }
    assert summarize(state) == {"seconds": 3.5, "llm_calls": 1,
                                "input_tokens": 100, "output_tokens": 10}
