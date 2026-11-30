"""Wspólne elementy testów: atrapa modelu czatu i dostęp do bazy."""
import pytest
from langchain_core.messages import AIMessage

from raglab import models
from raglab.db import DatabaseUnavailableError, ensure_schema


class ScriptedChat:
    """Atrapa modelu czatu: zwraca przygotowane odpowiedzi zamiast wołać Ollamę.

    text       – odpowiedź zwykłego invoke()
    structured – {nazwa klasy schematu: słownik pól} dla with_structured_output()
    fail       – każde wywołanie rzuca wyjątek (jak niedostępny albo zepsuty model)
    """

    def __init__(self) -> None:
        self.text = "ok"
        self.structured: dict[str, dict] = {}
        self.fail = False
        self.calls = 0

    def invoke(self, prompt):
        self.calls += 1
        if self.fail:
            raise RuntimeError("model niedostępny")
        return AIMessage(content=self.text)

    def with_structured_output(self, schema, **kwargs):
        chat = self

        class _Structured:
            def invoke(self, prompt):
                chat.calls += 1
                if chat.fail:
                    raise RuntimeError("model zwrócił niepoprawny JSON")
                return schema(**chat.structured[schema.__name__])

        return _Structured()


@pytest.fixture
def chat(monkeypatch) -> ScriptedChat:
    """Podstawia atrapę w miejsce models.chat_model()."""
    fake = ScriptedChat()
    monkeypatch.setattr(models, "chat_model", lambda: fake)
    return fake


@pytest.fixture(scope="session")
def database():
    """Testy z bazą pomijamy, gdy Postgres nie działa (docker compose up -d)."""
    try:
        return ensure_schema()
    except DatabaseUnavailableError:
        pytest.skip("Baza danych niedostępna")
