"""Prompty potoku i formatowanie kontekstu."""
from langchain_core.prompts import ChatPromptTemplate

from raglab.pipeline.state import Chunk

_CORPUS = ("bazie tekstów o starożytnej Grecji i filozofii greckiej. "
           "Teksty w bazie są po angielsku.")

# Odpowiedź na podstawie fragmentów. Numery [n] pozwalają modelowi wskazywać,
# skąd wziął informację.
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

NOT_FOUND = "Nie znalazłem tego w dostępnych fragmentach."

# multi-query: kilka wersji pytania.
MULTI_QUERY_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     f"Pomagasz wyszukiwać fragmenty w {_CORPUS}\n"
     "Na podstawie pytania użytkownika napisz {n} różne wersje tego pytania, które "
     "pomogą znaleźć więcej pasujących fragmentów. Różnicuj je: użyj synonimów, ujmij "
     "temat ogólniej i bardziej szczegółowo, nazwij wprost osoby i pojęcia, o które chodzi.\n"
     "Pisz wersje po angielsku. Nie powtarzaj pytania oryginalnego."),
    ("human", "{question}"),
])

# rewrite: jedno zapytanie przepisane pod wyszukiwarkę.
REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     f"Przepisujesz pytania użytkownika na zapytania do wyszukiwarki semantycznej w {_CORPUS}\n"
     "Napisz zapytanie po angielsku. Nazwij wprost osoby, szkoły, pojęcia i okresy, "
     "o które chodzi. Pomiń zwroty grzecznościowe i słowa, które nic nie wnoszą.\n"
     "Zwróć tylko samo zapytanie, bez cudzysłowów i komentarza."),
    ("human", "{question}"),
])

# HyDE: hipotetyczny fragment z odpowiedzią – szukamy nim zamiast pytaniem.
HYDE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     f"Pomagasz wyszukiwać fragmenty w {_CORPUS}\n"
     "Napisz krótki fragment (3–5 zdań) po angielsku, w stylu podręcznika historii "
     "filozofii, który odpowiada na pytanie użytkownika. Nie musi być w pełni poprawny – "
     "posłuży tylko do znalezienia podobnych fragmentów.\n"
     "Zwróć sam tekst fragmentu, bez wstępu i komentarza."),
    ("human", "{question}"),
])

# Grader: które fragmenty pomagają odpowiedzieć na pytanie.
GRADE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Oceniasz, czy fragmenty tekstu pomagają odpowiedzieć na pytanie. Dla każdego "
     "fragmentu, w podanej kolejności, zwróć true, jeśli zawiera informacje przydatne "
     "do odpowiedzi, albo false, jeśli jest nie na temat.\n"
     "Fragmentów jest {n} – lista musi mieć dokładnie {n} wartości."),
    ("human", "Pytanie: {question}\n\nFragmenty:\n\n{context}"),
])


def format_context(chunks: list[Chunk]) -> str:
    """Fragmenty ponumerowane [1]…[n], jeden pod drugim."""
    return "\n\n".join(f"[{i}] {chunk['text']}" for i, chunk in enumerate(chunks, 1))
