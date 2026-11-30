"""Ewaluacja: każde pytanie ze zbioru przez każdy preset, wyniki w bazie.

Presety uruchamiamy po kolei, nie równolegle – dzieliłyby GPU i czasy byłyby
przekłamane. Każdy przebieg trafia też do historii (lab_runs), więc z wyniku
ewaluacji można przejść do szczegółów konkretnej odpowiedzi.

    run_evaluation(...)  – zwykła funkcja (skrypt scripts/evaluate.py)
    graph                – graf evaluate dla serwera (postęp przez stream "custom")
"""
from collections.abc import Callable
from dataclasses import asdict
from typing import TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from raglab import models, repository
from raglab.evaluation.judge import judge_answer
from raglab.evaluation.scoring import aggregate, retrieval_metrics
from raglab.pipeline.config import PRESETS, preset
from raglab.pipeline.graph import graph as lab_graph
from raglab.pipeline.metrics import summarize


def run_evaluation(
    dataset_id: str,
    presets: list[str] | None = None,
    overrides: dict | None = None,
    judge: bool = True,
    on_progress: Callable[[dict], None] | None = None,
) -> dict:
    """Ocenia presety na zbiorze. Zwraca {evaluation_id, summary}.

    overrides – zmiany ustawień wspólne dla wszystkich presetów (np. {"k": 6}),
    judge     – czy oceniać odpowiedzi LLM-sędzią (wolniej, ale mierzy jakość odpowiedzi).
    """
    dataset = repository.get_dataset(dataset_id)
    if dataset is None:
        raise LookupError(f"Nie ma zbioru {dataset_id}.")
    if not dataset["items"]:
        raise ValueError(f"Zbiór {dataset['name']} jest pusty.")
    configs = {name: preset(name, **(overrides or {})) for name in (presets or list(PRESETS))}

    models.warm_up()
    evaluation_id = repository.create_evaluation(
        dataset_id, {name: asdict(cfg) for name, cfg in configs.items()}, judge
    )
    total = len(dataset["items"]) * len(configs)
    done = 0
    try:
        for item in dataset["items"]:
            for name, cfg in configs.items():
                state = lab_graph.invoke(
                    {"question": item["question"], "label": f"eval:{name}"}, context=cfg
                )
                metrics = retrieval_metrics(state["context"], item["sources"])
                verdict = (judge_answer(item["question"], item["reference_answer"], state["answer"])
                           if judge and item["reference_answer"] else None)
                totals = summarize(state)
                repository.add_result(
                    evaluation_id, item["id"], name, state.get("run_id"),
                    **metrics,
                    correct=verdict.correct if verdict else None,
                    judge_reason=verdict.reason if verdict else None,
                    **totals,
                )
                done += 1
                if on_progress:
                    on_progress({"done": done, "total": total, "preset": name,
                                 "question": item["question"], "hit": metrics["hit"],
                                 "correct": verdict.correct if verdict else None})
        aggregated = aggregate(repository.evaluation_results_for(evaluation_id))
        summary = {name: aggregated[name] for name in configs if name in aggregated}
        repository.finish_evaluation(evaluation_id, "done", summary)
    except BaseException:
        repository.finish_evaluation(evaluation_id, "failed", None)
        raise
    return {"evaluation_id": evaluation_id, "summary": summary}


# ---------------------------------------------------------------------------
# Graf dla serwera
# ---------------------------------------------------------------------------

class EvaluationJob(TypedDict, total=False):
    dataset_id: str         # wejście
    presets: list[str]      # wejście (opcjonalnie, domyślnie wszystkie)
    overrides: dict         # wejście (opcjonalnie)
    judge: bool             # wejście (opcjonalnie, domyślnie True)
    evaluation_id: str      # wynik
    summary: dict           # wynik


def evaluate(job: EvaluationJob) -> dict:
    return run_evaluation(
        job["dataset_id"], presets=job.get("presets"), overrides=job.get("overrides"),
        judge=job.get("judge", True), on_progress=get_stream_writer(),
    )


graph = (
    StateGraph(EvaluationJob)
    .add_node(evaluate)
    .add_edge(START, "evaluate")
    .add_edge("evaluate", END)
    .compile()
)
