"""Łączenie wyników z kilku zapytań w jeden ranking (krok 6).

Czyste funkcje: bez modelu i bez bazy. Działają na identyfikatorach fragmentów,
więc da się je przetestować na zwykłych napisach (tests/test_fusion.py).
"""


def max_score_fusion(scored: list[list[tuple[str, float]]]) -> list[tuple[str, float]]:
    """Sposób z kroku 5: każdy fragment dostaje swoje najlepsze podobieństwo.

    scored – dla każdego zapytania lista (id, podobieństwo).
    Zwraca (id, najlepsze podobieństwo) od najlepszego.
    """
    best: dict[str, float] = {}
    for results in scored:
        for item, score in results:
            if item not in best or score > best[item]:
                best[item] = score
    return sorted(best.items(), key=lambda pair: pair[1], reverse=True)


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: wynik = suma 1 / (k + pozycja) ze wszystkich rankingów.

    rankings – dla każdego zapytania lista id od najlepszego (pozycja liczona od 1).
    k        – wygładzenie. Im większe, tym mniej znaczy samo pierwsze miejsce,
               a bardziej to, w ilu rankingach fragment się pojawił. 60 to wartość
               z oryginalnej publikacji i z przykładów w książce.

    Liczą się tylko pozycje, a nie wartości podobieństwa. Dzięki temu nie przeszkadza,
    że różne zapytania dają wyniki w różnej skali (np. pytanie po polsku do
    angielskiego tekstu ma niższe podobieństwa niż pytanie po angielsku).

    Zwraca (id, wynik RRF) od najlepszego. Przy remisie wygrywa fragment,
    który pojawił się wcześniej.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for position, item in enumerate(ranking, start=1):
            if item in seen:  # duplikat w tym samym rankingu liczymy raz (pierwsza pozycja)
                continue
            seen.add(item)
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + position)
    # sorted() jest stabilne, a słownik pamięta kolejność dodania – stąd zasada remisów.
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
