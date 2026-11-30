"""Graf lab – potok RAG.

    START → transform_query → retrieve → fuse → grade_context ─┬→ fit_context → generate → record_run → END
                                 ↑                              │
                                 └──────── retry_search ←───────┘  (grader odrzucił wszystko)

Strategie (basic, rewrite, HyDE, multi-query, RAG-Fusion, CRAG) nie zmieniają
kształtu grafu – zmieniają ustawienia, według których węzły wybierają techniki
z rejestrów. Jedyna krawędź warunkowa zależy od danych (wyniku gradera),
a nie od ustawień. Każdy węzeł jest opakowany w measured(), który dopisuje
do stanu czas i użycie modelu.
"""
from langgraph.graph import END, START, StateGraph

from raglab.pipeline.config import PipelineConfig
from raglab.pipeline.metrics import measured
from raglab.pipeline.nodes import (
    fit_context,
    fuse,
    generate,
    grade_context,
    record_run,
    retrieve,
    retry_search,
    route_after_grading,
    transform_query,
)
from raglab.pipeline.state import LabState

NODES = [transform_query, retrieve, fuse, grade_context, retry_search,
         fit_context, generate, record_run]


def build_graph():
    builder = StateGraph(LabState, context_schema=PipelineConfig)
    for node in NODES:
        builder.add_node(measured(node))

    builder.add_edge(START, "transform_query")
    builder.add_edge("transform_query", "retrieve")
    builder.add_edge("retrieve", "fuse")
    builder.add_edge("fuse", "grade_context")
    builder.add_conditional_edges("grade_context", route_after_grading,
                                  ["retry_search", "fit_context"])
    builder.add_edge("retry_search", "retrieve")
    builder.add_edge("fit_context", "generate")
    builder.add_edge("generate", "record_run")
    builder.add_edge("record_run", END)
    return builder.compile()


graph = build_graph()
