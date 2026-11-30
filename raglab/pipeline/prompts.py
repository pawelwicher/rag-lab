"""Prompty potoku i formatowanie kontekstu."""
from langchain_core.prompts import ChatPromptTemplate

from raglab.pipeline.state import Chunk

# Odpowiedź na podstawie fragmentów (krok 4). Numery [n] pozwalają modelowi
# wskazywać, skąd wziął informację.
RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Jesteś asystentem, który odpowiada na pytania wyłącznie na podstawie "
     "podanych fragmentów tekstu.\n"
     "Zasady:\n"
     "- Odpowiadaj po polsku, nawet jeśli fragmenty są po angielsku.\n"
     "- Korzystaj tylko z informacji zawartych we fragmentach, nie dodawaj własnej wiedzy.\n"
     "- Po każdym stwierdzeniu podaj w nawiasie kwadratowym numer fragmentu, "
     "z którego pochodzi, np. [2].\n"
     "- Jeśli fragmenty nie zawierają odpowiedzi, napisz: "
     "„Nie znalazłem tego w dostępnych fragmentach.”"),
    ("human", "Fragmenty:\n\n{context}\n\nPytanie: {question}"),
])

# Wersje pytania dla multi-query (krok 5).
MULTI_QUERY_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Pomagasz wyszukiwać fragmenty w bazie tekstów o starożytnej Grecji i filozofii "
     "greckiej. Teksty w bazie są po angielsku.\n"
     "Na podstawie pytania użytkownika napisz {n} różne wersje tego pytania, które "
     "pomogą znaleźć więcej pasujących fragmentów. Różnicuj je: użyj synonimów, ujmij "
     "temat ogólniej i bardziej szczegółowo, nazwij wprost osoby i pojęcia, o które chodzi.\n"
     "Pisz wersje po angielsku. Nie powtarzaj pytania oryginalnego."),
    ("human", "{question}"),
])


def format_context(chunks: list[Chunk]) -> str:
    """Fragmenty ponumerowane [1]…[n], jeden pod drugim."""
    return "\n\n".join(f"[{i}] {chunk['text']}" for i, chunk in enumerate(chunks, 1))
