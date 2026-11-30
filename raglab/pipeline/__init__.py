"""Potok RAG jako graf LangGraph (graf "lab").

    config.py            PipelineConfig i presety – strategia to zestaw ustawień
    state.py             Chunk, LabState i reducery pomiarów
    prompts.py           prompty i formatowanie kontekstu
    query_transforms.py  rejestr technik przekształcania pytania (none, rewrite, hyde, multi_query)
    retrieval.py         wyszukiwanie fragmentów dla listy zapytań
    fusion.py            rejestr sposobów łączenia rankingów (max, rrf)
    grading.py           grader: odrzucanie fragmentów nie na temat
    budget.py            mieszczenie kontekstu w oknie modelu
    metrics.py           pomiary w węzłach: czas, wywołania modelu, tokeny
    nodes.py             węzły grafu – krótkie, wybierają technikę z rejestru
    graph.py             połączenia węzłów

Zasada: o wyborze techniki decyduje konfiguracja, więc wybór to wpis w rejestrze,
a nie if. Krawędzie warunkowe w grafie zostawiamy dla decyzji zależnych od danych.
"""
