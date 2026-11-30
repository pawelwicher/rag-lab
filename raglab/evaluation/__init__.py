"""Ewaluacja strategii na zbiorach testowych.

    scoring.py   metryki wyszukiwania (hit, MRR, recall) i agregaty na preset
    judge.py     LLM-sędzia: czy odpowiedź zgadza się z odpowiedzią wzorcową
    dataset.py   generowanie pytań testowych z fragmentów korpusu (+ graf make_dataset)
    runner.py    zbiór × presety → wyniki w bazie (+ graf evaluate)

Odpowiedź wzorcowa w zbiorze to zakres znaków w korpusie, a nie id fragmentu.
Dzięki temu ten sam zbiór ocenia każdy wariant indeksu: fragment jest trafny,
jeśli pokrywa się z tym zakresem.
"""
