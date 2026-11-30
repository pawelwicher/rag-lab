"""Graf RAG Lab: pięć węzłów w jednej linii.

    START → transform_query → retrieve → fuse → fit_context → generate → END

Strategie (basic, multi-query, RAG-Fusion, …) nie zmieniają kształtu grafu –
zmieniają ustawienia, według których węzły wybierają techniki z rejestrów.
Każdy węzeł jest opakowany w measured(), który dopisuje do stanu czas
i użycie modelu (krok 8).
"""
from langgraph.graph import END, START, StateGraph

from raglab.pipeline.config import PipelineConfig
from raglab.pipeline.metrics import measured
from raglab.pipeline.nodes import fit_context, fuse, generate, retrieve, transform_query
from raglab.pipeline.state import LabState

NODES = [transform_query, retrieve, fuse, fit_context, generate]


def build_graph():
    builder = StateGraph(LabState, context_schema=PipelineConfig)
    # add_sequence dodaje węzły (nazwy = nazwy funkcji) i krawędzie między nimi.
    builder.add_sequence([measured(node) for node in NODES])
    builder.add_edge(START, NODES[0].__name__)
    builder.add_edge(NODES[-1].__name__, END)
    return builder.compile()


graph = build_graph()
