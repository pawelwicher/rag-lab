"""Model czatu i model embeddingów.

Obie funkcje mają @lru_cache: obiekt powstaje przy pierwszym wywołaniu,
a każde kolejne zwraca ten sam. Nic nie tworzy się przy samym imporcie modułu.
"""
from functools import lru_cache

from langchain_ollama import ChatOllama, OllamaEmbeddings

from raglab.settings import settings


@lru_cache
def chat_model() -> ChatOllama:
    """Model czatu z ustawieniami wspólnymi dla całego laboratorium.

    reasoning=False wyłącza tryb „myślenia” Qwen3 (szybciej, czystszy tekst),
    temperature=0 sprawia, że te same dane dają (prawie) tę samą odpowiedź –
    ważne, gdy porównujemy strategie. num_predict ogranicza długość odpowiedzi
    do rezerwy, którą zostawiamy jej w oknie kontekstu (krok 8).
    """
    return ChatOllama(
        model=settings.chat_model,
        base_url=settings.ollama_url,
        reasoning=False,
        temperature=0,
        num_ctx=settings.num_ctx,
        num_predict=settings.answer_reserve,
    )


@lru_cache
def embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(model=settings.embed_model, base_url=settings.ollama_url)
