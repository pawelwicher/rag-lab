"""Generowanie zbioru testowego z fragmentów korpusu.

Losujemy fragmenty z wariantu indeksu, a model pisze do każdego pytanie
i odpowiedź wzorcową. Źródłem odpowiedzi jest zakres znaków fragmentu w korpusie,
więc zbiór ocenia potem każdy wariant indeksu, nie tylko ten, z którego powstał.

    generate_dataset(...)  – zwykła funkcja (skrypt scripts/make_dataset.py)
    graph                  – graf make_dataset dla serwera (postęp przez stream "custom")
"""
import logging
import random
from collections.abc import Callable
from typing import TypedDict

from langchain_core.prompts import ChatPromptTemplate
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from raglab import models, repository
from raglab.store import all_chunks, table_name

log = logging.getLogger(__name__)

# Fragmenty, które nadają się na źródło pytania: dość długie, zwykła proza.
# Spis treści i przypisy mają dużo cyfr i mało liter.
MIN_CHARS = 400
MIN_LETTER_RATIO = 0.7
MAX_DIGIT_RATIO = 0.02


def is_informative(text: str) -> bool:
    if len(text) < MIN_CHARS:
        return False
    letters = sum(ch.isalpha() for ch in text) / len(text)
    digits = sum(ch.isdigit() for ch in text) / len(text)
    return letters >= MIN_LETTER_RATIO and digits <= MAX_DIGIT_RATIO


class _QuestionAnswer(BaseModel):
    question: str = Field(description="Pytanie po polsku, puste, gdy fragment się nie nadaje")
    answer: str = Field(description="Krótka odpowiedź wzorcowa po polsku")


QA_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Tworzysz pytania testowe do systemu wyszukiwania. Na podstawie fragmentu tekstu "
     "napisz jedno pytanie po polsku, na które ten fragment jednoznacznie odpowiada, "
     "oraz krótką odpowiedź wzorcową po polsku (1–2 zdania).\n"
     "Pytanie ma brzmieć naturalnie, jak zadane przez czytelnika, który nie widzi "
     "fragmentu: nie pisz „we fragmencie”, „według tekstu”, nie cytuj. "
     "Nazwij wprost osoby i pojęcia, o które pytasz.\n"
     "Jeśli fragment nie zawiera konkretnej informacji, zwróć puste pola."),
    ("human", "{text}"),
])


def question_for(text: str) -> tuple[str, str] | None:
    """(pytanie, odpowiedź wzorcowa) dla fragmentu albo None, gdy się nie udało."""
    try:
        qa = models.chat_model().with_structured_output(_QuestionAnswer).invoke(
            QA_PROMPT.invoke({"text": text})
        )
    except Exception as e:  # noqa: BLE001
        log.warning("Nie udało się wygenerować pytania (%s).", e)
        return None
    question, answer = qa.question.strip(), qa.answer.strip()
    return (question, answer) if question and answer else None


def generate_dataset(
    name: str,
    size: int,
    chunk_size: int = 1000,
    overlap: int = 200,
    seed: int = 42,
    description: str | None = None,
    on_progress: Callable[[dict], None] | None = None,
) -> dict:
    """Tworzy zbiór z `size` pytaniami. Zwraca {dataset_id, created, skipped}.

    seed – ziarno losowania fragmentów: ten sam seed daje te same fragmenty.
    """
    candidates = [c for c in all_chunks(chunk_size, overlap) if is_informative(c["text"])]
    random.Random(seed).shuffle(candidates)

    dataset = repository.create_dataset(
        name, description or f"Wygenerowany z {table_name(chunk_size, overlap)}, seed {seed}"
    )
    created = skipped = 0
    for chunk in candidates:
        if created >= size:
            break
        qa = question_for(chunk["text"])
        if qa is None:
            skipped += 1
            continue
        question, answer = qa
        repository.add_item(dataset["id"], question, answer,
                            [{"start": chunk["start"], "end": chunk["end"]}], origin="synthetic")
        created += 1
        if on_progress:
            on_progress({"done": created, "total": size, "question": question})
    return {"dataset_id": dataset["id"], "created": created, "skipped": skipped}


# ---------------------------------------------------------------------------
# Graf dla serwera
# ---------------------------------------------------------------------------

class DatasetJob(TypedDict, total=False):
    name: str               # wejście
    size: int               # wejście
    chunk_size: int         # wejście (opcjonalnie, domyślnie 1000)
    overlap: int            # wejście (opcjonalnie, domyślnie 200)
    seed: int               # wejście (opcjonalnie, domyślnie 42)
    description: str        # wejście (opcjonalnie)
    dataset_id: str         # wynik
    created: int            # wynik
    skipped: int            # wynik


def generate(job: DatasetJob) -> dict:
    return generate_dataset(
        job["name"], job["size"],
        chunk_size=job.get("chunk_size", 1000), overlap=job.get("overlap", 200),
        seed=job.get("seed", 42), description=job.get("description"),
        on_progress=get_stream_writer(),
    )


graph = (
    StateGraph(DatasetJob)
    .add_node(generate)
    .add_edge(START, "generate")
    .add_edge("generate", END)
    .compile()
)
