"""Grader: model ocenia, które fragmenty naprawdę pomagają odpowiedzieć.

Wyszukiwanie po wektorach trafia w temat, ale nie sprawdza, czy fragment
odpowiada na pytanie. Grader czyta pytanie i fragmenty, a odrzucone fragmenty
nie trafiają do promptu odpowiedzi.
"""
import logging

from pydantic import BaseModel, Field

from raglab import models
from raglab.pipeline.prompts import GRADE_PROMPT, format_context
from raglab.pipeline.state import Chunk

log = logging.getLogger(__name__)


class _Grades(BaseModel):
    relevant: list[bool] = Field(
        description="Dla każdego fragmentu po kolei: czy pomaga odpowiedzieć na pytanie"
    )


def grade_chunks(question: str, chunks: list[Chunk]) -> tuple[list[Chunk], list[Chunk]]:
    """Dzieli fragmenty na (przydatne, odrzucone) jednym wywołaniem modelu.

    Gdy model zawiedzie albo zwróci listę złej długości, zostawiamy wszystkie
    fragmenty bez oceny – lepiej dać modelowi za dużo niż nic.
    """
    if not chunks:
        return [], []
    prompt = GRADE_PROMPT.invoke(
        {"question": question, "context": format_context(chunks), "n": len(chunks)}
    )
    try:
        grades = models.chat_model().with_structured_output(_Grades).invoke(prompt).relevant
    except Exception as e:  # noqa: BLE001
        log.warning("Grader nie zadziałał (%s) – zostawiam wszystkie fragmenty.", e)
        return chunks, []
    if len(grades) != len(chunks):
        log.warning("Grader zwrócił %d ocen zamiast %d – zostawiam wszystkie fragmenty.",
                    len(grades), len(chunks))
        return chunks, []
    kept = [{**c, "relevant": True} for c, ok in zip(chunks, grades) if ok]
    rejected = [{**c, "relevant": False} for c, ok in zip(chunks, grades) if not ok]
    return kept, rejected
