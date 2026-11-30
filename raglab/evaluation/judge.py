"""LLM-sędzia: czy odpowiedź zgadza się z odpowiedzią wzorcową."""
import logging

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from raglab import models

log = logging.getLogger(__name__)


class Verdict(BaseModel):
    correct: bool = Field(description="Czy odpowiedź zgadza się z odpowiedzią wzorcową")
    reason: str = Field(description="Jedno zdanie uzasadnienia po polsku")


JUDGE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Jesteś surowym, ale sprawiedliwym egzaminatorem. Porównaj odpowiedź z odpowiedzią "
     "wzorcową.\n"
     "Odpowiedź jest poprawna, jeśli zawiera główną informację z odpowiedzi wzorcowej "
     "i jej nie przeczy. Dodatkowe szczegóły nie szkodzą, o ile nie są sprzeczne. "
     "Inne sformułowanie tej samej treści jest poprawne. Odpowiedź typu „nie znalazłem” "
     "jest niepoprawna, jeśli odpowiedź wzorcowa coś stwierdza.\n"
     "Uzasadnienie napisz jednym zdaniem po polsku."),
    ("human",
     "Pytanie: {question}\n\nOdpowiedź wzorcowa: {reference}\n\nOdpowiedź do oceny: {answer}"),
])


def judge_answer(question: str, reference: str, answer: str) -> Verdict | None:
    """Ocena odpowiedzi albo None, gdy model nie zwrócił poprawnej oceny."""
    prompt = JUDGE_PROMPT.invoke({"question": question, "reference": reference, "answer": answer})
    try:
        return models.chat_model().with_structured_output(Verdict).invoke(prompt)
    except Exception as e:  # noqa: BLE001
        log.warning("Sędzia nie zwrócił oceny (%s).", e)
        return None
