"""Węzły grafu. Każdy czyta stan i ustawienia, a zwraca tylko pola, które zmienia.

Węzły nie znają nazw strategii ani technik – wybierają funkcję z rejestru
według ustawienia. Cała logika technik jest w query_transforms.py, retrieval.py
i fusion.py.
"""
from langgraph.runtime import Runtime

from raglab.models import chat_model
from raglab.pipeline.budget import estimate_tokens, fit_to_budget
from raglab.pipeline.config import PipelineConfig
from raglab.pipeline.fusion import FUSIONS
from raglab.pipeline.prompts import RAG_PROMPT, format_context
from raglab.pipeline.query_transforms import QUERY_TRANSFORMS
from raglab.pipeline.retrieval import search
from raglab.pipeline.state import Budget, LabState
from raglab.settings import settings


def transform_query(state: LabState, runtime: Runtime[PipelineConfig]) -> dict:
    """question → queries (dla basic: samo pytanie)."""
    transform = QUERY_TRANSFORMS[runtime.context.query_transform]
    return {"queries": transform(state["question"], runtime.context)}


def retrieve(state: LabState, runtime: Runtime[PipelineConfig]) -> dict:
    """queries → rankings (osobny ranking dla każdego zapytania)."""
    return {"rankings": search(state["queries"], runtime.context)}


def fuse(state: LabState, runtime: Runtime[PipelineConfig]) -> dict:
    """rankings → context (jeden ranking bez duplikatów, przycięty do top)."""
    cfg = runtime.context
    return {"context": FUSIONS[cfg.fusion](state["rankings"], cfg)[: cfg.top]}


def fit_context(state: LabState, runtime: Runtime[PipelineConfig]) -> dict:
    """context → context, który mieści się w oknie modelu + budget (krok 8).

    Limit dla fragmentów = num_ctx − rezerwa na odpowiedź − reszta promptu.
    Fragmenty, które się nie mieszczą, odpadają od końca rankingu.
    """
    overhead = estimate_tokens(RAG_PROMPT.format(context="", question=state["question"]))
    limit = settings.num_ctx - settings.answer_reserve - overhead
    kept, used = fit_to_budget(state["context"], limit)
    budget = Budget(limit=limit, overhead=overhead, used=used,
                    dropped=len(state["context"]) - len(kept))
    return {"context": kept, "budget": budget}


def generate(state: LabState, runtime: Runtime[PipelineConfig]) -> dict:
    """question + context → answer.

    Zwykłe invoke(), a tokeny i tak da się odbierać na bieżąco:
    graph.stream(..., stream_mode="messages") podsłuchuje wywołania modelu w węzłach.
    """
    prompt = RAG_PROMPT.invoke(
        {"context": format_context(state["context"]), "question": state["question"]}
    )
    return {"answer": chat_model().invoke(prompt).content}
