"""Krok 1: embeddingi z bliska.

Uruchom:  python kroki/k01_embeddingi.py

Embedding zamienia tekst na wektor liczb. Teksty o podobnym znaczeniu dostają
wektory skierowane w podobną stronę, a miarą tego jest podobieństwo kosinusowe.
Na tym jednym pomyśle opiera się całe wyszukiwanie w RAG.
"""
import math
import os

from dotenv import load_dotenv
from langchain_ollama import OllamaEmbeddings

load_dotenv()

embeddings = OllamaEmbeddings(
    model=os.getenv("EMBED_MODEL", "bge-m3"),
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
)

# Zmieniaj śmiało – to są dane do eksperymentów.
SENTENCES = [
    "Sokrates był filozofem.",                         # 0 punkt odniesienia
    "Sokrates zajmował się filozofią.",                # 1 parafraza
    "Sokrates nie był filozofem.",                     # 2 przeczenie
    "Socrates was a philosopher.",                     # 3 to samo po angielsku
    "Platon był uczniem Sokratesa.",                   # 4 ten sam temat, inna treść
    "Arystoteles założył Liceum w Atenach.",           # 5 filozofia, inna postać
    "Angular używa sygnałów do zarządzania stanem.",   # 6 programowanie
    "Do pierogów potrzebna jest mąka i ziemniaki.",    # 7 kuchnia
]

QUERY = "Kto był nauczycielem Platona?"


def cosine(a: list[float], b: list[float]) -> float:
    """Podobieństwo kosinusowe: iloczyn skalarny podzielony przez długości wektorów.

    1.0 – ten sam kierunek, 0.0 – wektory prostopadłe (brak związku).
    """
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    return dot / (norm_a * norm_b)


def bar(value: float, width: int = 30) -> str:
    return "█" * max(0, round(value * width))


def show_ranking(title: str, target: list[float], vectors: list[list[float]]) -> None:
    print(f"\n== {title} ==")
    scored = sorted(
        ((cosine(target, vector), i) for i, vector in enumerate(vectors)),
        reverse=True,
    )
    for score, i in scored:
        print(f"{score:.3f} {bar(score):<30} [{i}] {SENTENCES[i]}")


# Wszystkie zdania naraz – jedno wywołanie modelu zamiast ośmiu.
vectors = embeddings.embed_documents(SENTENCES)

# 1. Jak wygląda pojedynczy embedding
first = vectors[0]
norm = math.sqrt(sum(x * x for x in first))
print("== 1. Pojedynczy embedding ==")
print(f'Zdanie:   "{SENTENCES[0]}"')
print(f"Wymiar:   {len(first)}")
print(f"Norma:    {norm:.3f}")
print(f"Zakres:   od {min(first):.3f} do {max(first):.3f}")

# 2. Które zdania są najbliżej zdania 0
show_ranking("2. Podobieństwo do zdania [0]", first, vectors)

# 3. Każde z każdym
print("\n== 3. Macierz podobieństw ==")
n = len(vectors)
print("     " + "".join(f"{j:>6}" for j in range(n)))
for i in range(n):
    row = "".join(f"{cosine(vectors[i], vectors[j]):6.2f}" for j in range(n))
    print(f"[{i}]  {row}")

# 4. Wyszukiwanie: pytanie też zamieniamy na wektor i szukamy najbliższych zdań
query_vector = embeddings.embed_query(QUERY)
show_ranking(f'4. Wyszukiwanie: "{QUERY}"', query_vector, vectors)
