"""Pomiary w węzłach: czas i użycie modelu (krok 8).

Węzły nic o pomiarach nie wiedzą. Opakowuje je dekorator measured() – w jednym
miejscu (graph.py) – i dopisuje do stanu czas oraz liczbę wywołań i tokenów modelu.
"""
import functools
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult
from langchain_core.tracers.context import register_configure_hook

from raglab.pipeline.state import LabState, Usage


class UsageCounter(BaseCallbackHandler):
    """Callback: LangChain wywołuje on_llm_end po każdej odpowiedzi modelu.

    Odczytujemy z niej usage_metadata (tokeny wejścia i wyjścia, które Ollama
    raportuje po każdym wywołaniu) i sumujemy. Zamek – na wypadek wywołań
    z kilku wątków naraz.
    """

    def __init__(self) -> None:
        self.llm_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self._lock = threading.Lock()

    def on_llm_end(self, response: LLMResult, **kwargs) -> None:
        usage = {}
        for generations in response.generations:
            for generation in generations:
                message = getattr(generation, "message", None)
                if message is not None and getattr(message, "usage_metadata", None):
                    usage = message.usage_metadata
        with self._lock:
            self.llm_calls += 1
            self.input_tokens += usage.get("input_tokens", 0)
            self.output_tokens += usage.get("output_tokens", 0)

    def as_usage(self) -> Usage:
        return Usage(llm_calls=self.llm_calls, input_tokens=self.input_tokens,
                     output_tokens=self.output_tokens)


# Każde wywołanie modelu LangChain zagląda do tej zmiennej kontekstu i jeśli jest
# w niej licznik, dołącza go do swoich callbacków. Dzięki temu nie trzeba przekazywać
# licznika do węzłów ani do funkcji, które wołają model.
_counter: ContextVar[UsageCounter | None] = ContextVar("raglab_usage_counter", default=None)
register_configure_hook(_counter, inheritable=True)


@contextmanager
def count_usage() -> Iterator[UsageCounter]:
    """Liczy wywołania modelu i tokeny wewnątrz bloku `with`."""
    counter = UsageCounter()
    token = _counter.set(counter)
    try:
        yield counter
    finally:
        _counter.reset(token)


def measured(node: Callable) -> Callable:
    """Opakowuje węzeł: mierzy czas i użycie modelu i dopisuje je do stanu.

    functools.wraps zachowuje nazwę i sygnaturę funkcji, więc dla LangGrapha
    opakowany węzeł wygląda tak samo jak oryginał (nazwa węzła, wstrzykiwany runtime).
    """
    @functools.wraps(node)
    def wrapper(state, runtime):
        start = time.perf_counter()
        with count_usage() as counter:
            update = node(state, runtime)
        name = node.__name__
        return {
            **update,
            "timings": {name: time.perf_counter() - start},
            "usage": {name: counter.as_usage()},
        }
    return wrapper


def summarize(state: LabState) -> dict:
    """Sumy z całego przebiegu: czas, wywołania modelu, tokeny."""
    usage = state.get("usage", {}).values()
    return {
        "seconds": sum(state.get("timings", {}).values()),
        "llm_calls": sum(u["llm_calls"] for u in usage),
        "input_tokens": sum(u["input_tokens"] for u in usage),
        "output_tokens": sum(u["output_tokens"] for u in usage),
    }
