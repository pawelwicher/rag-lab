"""RAG Lab – porównywarka strategii wyszukiwania na lokalnej Ollamie.

    settings.py     ustawienia z .env
    models.py       model czatu i embeddingi
    db.py           połączenie z bazą i schemat tabel aplikacji
    store.py        indeksy w pgvector
    indexing.py     wczytanie korpusu, podział, budowa indeksu (+ graf build_index)
    repository.py   zapis i odczyt: przebiegi, zbiory testowe, ewaluacje
    pipeline/       graf lab – potok RAG
    evaluation/     zbiory testowe, metryki, sędzia, graf evaluate
    api/            REST API dla frontendu (montowane w serwerze LangGraph)
"""
