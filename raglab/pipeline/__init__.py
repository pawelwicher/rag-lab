"""Potok RAG jako graf LangGraph.

    config.py            PipelineConfig i presety – strategia to zestaw ustawień
    state.py             Chunk i LabState – dane krążące w grafie
    prompts.py           prompty i formatowanie kontekstu
    query_transforms.py  rejestr technik przekształcania pytania (none, multi_query, …)
    retrieval.py         wyszukiwanie fragmentów dla listy zapytań
    fusion.py            rejestr sposobów łączenia rankingów (max, rrf)
    budget.py            mieszczenie kontekstu w oknie modelu
    metrics.py           pomiary w węzłach: czas, wywołania modelu, tokeny
    nodes.py             węzły grafu – krótkie, wybierają technikę z rejestru
    graph.py             połączenia węzłów

Zasada: o wyborze techniki decyduje konfiguracja, więc wybór to wpis w rejestrze,
a nie if. Krawędzie warunkowe w grafie zostawiamy dla decyzji zależnych od danych.
"""
