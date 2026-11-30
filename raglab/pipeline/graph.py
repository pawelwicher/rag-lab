"""Graf RAG Lab: cztery węzły w jednej linii.

    START → transform_query → retrieve → fuse → generate → END

Strategie (basic, multi-query, RAG-Fusion, …) nie zmieniają kształtu grafu –
zmieniają ustawienia, według których węzły wybierają techniki z rejestrów.
"""
from langgraph.graph import END, START, StateGraph

from raglab.pipeline.config import PipelineConfig
from raglab.pipeline.nodes import fuse, generate, retrieve, transform_query
from raglab.pipeline.state import LabState


def build_graph():
    builder = StateGraph(LabState, context_schema=PipelineConfig)
    # add_sequence dodaje węzły (nazwy = nazwy funkcji) i krawędzie między nimi.
    builder.add_sequence([transform_query, retrieve, fuse, generate])
    builder.add_edge(START, "transform_query")
    builder.add_edge("generate", END)
    return builder.compile()


graph = build_graph()
