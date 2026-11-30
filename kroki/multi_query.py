"""Multi-query: wersje pytania i wyszukiwanie dla każdej z nich (krok 5, wspólne od kroku 6)."""
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import VectorStore
from pydantic import BaseModel, Field


# Structured output: zamiast prosić o „pytania w osobnych liniach” i ciąć tekst
# po \n (jak w książce), opisujemy oczekiwany kształt odpowiedzi klasą Pydantic.
# Ollama dostaje z tego JSON Schema i zwraca dokładnie taki obiekt.
class Queries(BaseModel):
    queries: list[str] = Field(description="Alternatywne wersje pytania użytkownika")


QUERY_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Pomagasz wyszukiwać fragmenty w bazie tekstów o starożytnej Grecji i filozofii "
     "greckiej. Teksty w bazie są po angielsku.\n"
     "Na podstawie pytania użytkownika napisz {n} różne wersje tego pytania, które "
     "pomogą znaleźć więcej pasujących fragmentów. Różnicuj je: użyj synonimów, ujmij "
     "temat ogólniej i bardziej szczegółowo, nazwij wprost osoby i pojęcia, o które chodzi.\n"
     "Pisz wersje po angielsku. Nie powtarzaj pytania oryginalnego."),
    ("human", "{question}"),
])


def generate_queries(llm: BaseChatModel, question: str, n: int) -> list[str]:
    """Zwraca [oryginał, wersja 1, …, wersja n]. Przy błędzie modelu – sam oryginał."""
    try:
        result = llm.with_structured_output(Queries).invoke(
            QUERY_PROMPT.invoke({"question": question, "n": n})
        )
        alternatives = [q.strip() for q in result.queries if q.strip()]
    except Exception as e:  # noqa: BLE001 – mały model czasem zwróci coś niepoprawnego
        print(f"   ⚠ Nie udało się wygenerować wersji pytania ({e}), szukam tylko oryginałem.")
        alternatives = []
    return [question] + alternatives[:n]


def search_all(
    store: VectorStore, embeddings: Embeddings, queries: list[str], k: int
) -> list[list[tuple[Document, float]]]:
    """Dla każdego zapytania lista (fragment, odległość), od najbliższego."""
    # Wszystkie zapytania zamieniamy na wektory jednym wywołaniem modelu embeddingów.
    vectors = embeddings.embed_documents(queries)
    return [store.similarity_search_with_score_by_vector(v, k=k) for v in vectors]
