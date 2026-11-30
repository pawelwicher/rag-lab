"""Węzły grafu lab. Każdy czyta stan i ustawienia, a zwraca tylko pola, które zmienia.

Węzły nie znają nazw strategii – wybierają funkcję z rejestru według ustawienia.
Logika technik jest w query_transforms.py, retrieval.py, fusion.py i grading.py.
"""
from langgraph.runtime import Runtime

from raglab import models, repository
from raglab.pipeline.budget import estimate_tokens, fit_to_budget
from raglab.pipeline.config import PipelineConfig
from raglab.pipeline.fusion import FUSIONS
from raglab.pipeline.grading import grade_chunks
from raglab.pipeline.prompts import NOT_FOUND, RAG_PROMPT, format_context
from raglab.pipeline.query_transforms import QUERY_TRANSFORMS, rewrite
from raglab.pipeline.retrieval import search
from raglab.pipeline.state import Budget, LabState
from raglab.settings import settings

# Ile razy wolno ponowić wyszukiwanie, gdy grader odrzuci wszystkie fragmenty.
MAX_RETRIES = 1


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


def grade_context(state: LabState, runtime: Runtime[PipelineConfig]) -> dict:
    """context → tylko fragmenty, które grader uznał za przydatne (gdy grade=True)."""
    if not runtime.context.grade:
        return {"rejected": []}
    kept, rejected = grade_chunks(state["question"], state["context"])
    return {"context": kept, "rejected": rejected}


def route_after_grading(state: LabState, runtime: Runtime[PipelineConfig]) -> str:
    """Krawędź warunkowa zależna od danych: jeśli grader odrzucił wszystko,
    szukamy jeszcze raz przepisanym pytaniem (najwyżej MAX_RETRIES razy)."""
    if (runtime.context.grade and not state["context"]
            and state.get("attempts", 0) < MAX_RETRIES):
        return "retry_search"
    return "fit_context"


def retry_search(state: LabState, runtime: Runtime[PipelineConfig]) -> dict:
    """Przepisuje pytanie (technika rewrite) – graf wraca do retrieve."""
    return {
        "queries": rewrite(state["question"], runtime.context),
        "attempts": state.get("attempts", 0) + 1,
    }


def fit_context(state: LabState, runtime: Runtime[PipelineConfig]) -> dict:
    """context → context, który mieści się w oknie modelu + budget.

    Limit dla fragmentów = num_ctx − rezerwa na odpowiedź − reszta promptu.
    Gdy prompt przekroczy num_ctx, Ollama przycina go po cichu – dlatego
    fragmenty, które się nie mieszczą, odrzucamy sami, od końca rankingu.
    """
    overhead = estimate_tokens(RAG_PROMPT.format(context="", question=state["question"]))
    limit = settings.num_ctx - settings.answer_reserve - overhead
    kept, used = fit_to_budget(state["context"], limit)
    budget = Budget(limit=limit, overhead=overhead, used=used,
                    dropped=len(state["context"]) - len(kept))
    return {"context": kept, "budget": budget}


def generate(state: LabState, runtime: Runtime[PipelineConfig]) -> dict:
    """question + context → answer. Bez fragmentów model nie jest wołany.

    Zwykłe invoke(), a tokeny i tak da się odbierać na bieżąco:
    graph.stream(..., stream_mode="messages") podsłuchuje wywołania modelu w węzłach.
    """
    if not state["context"]:
        return {"answer": NOT_FOUND}
    prompt = RAG_PROMPT.invoke(
        {"context": format_context(state["context"]), "question": state["question"]}
    )
    return {"answer": str(models.chat_model().invoke(prompt).content)}


def record_run(state: LabState, runtime: Runtime[PipelineConfig]) -> dict:
    """Zapisuje przebieg w historii (tabela lab_runs)."""
    return {"run_id": repository.save_run(state, runtime.context)}
