"""Graf "lab" – potok RAG, w którym strategia to tylko zestaw ustawień.

    START → transform_query → retrieve → fuse → grade ──→ generate → END
                                 ↑                  │
                                 └──── retry ←──────┘   (grader odrzucił wszystkie fragmenty)

Plik czytaj od góry: 1. ustawienia → 2. stan → 3. prompty → 4. techniki → 5. węzły → 6. graf.
Uruchamia go chat.py (konsola) albo serwer `langgraph dev` (frontend).
"""
from dataclasses import dataclass
from typing import TypedDict

from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from pydantic import BaseModel

from config import llm
from index import load_index


# ── 1. Ustawienia ──────────────────────────────────────────────────────────

@dataclass(frozen=True)  # frozen: ustawień nie da się zmienić w trakcie przebiegu
class Settings:
    """Ustawienia jednego przebiegu. Graf dostaje je z zewnątrz: stream(..., context=Settings())."""
    chunk_size: int = 1000          # który indeks (plik zbudowany przez index.py)
    overlap: int = 200
    query_transform: str = "none"   # none | rewrite | hyde | multi_query
    n_queries: int = 3              # ile wersji pytania tworzy multi_query
    k: int = 4                      # ile fragmentów szukamy dla jednego zapytania
    fusion: str = "max"             # max | rrf – jak łączyć wyniki kilku zapytań
    top: int = 6                    # ile fragmentów dostaje model
    grade: bool = False             # czy model ocenia fragmenty przed odpowiedzią

    def __post_init__(self):
        # Sprawdzamy od razu, żeby literówka nie przeszła po cichu.
        if self.query_transform not in QUERY_TRANSFORMS:
            raise ValueError(f"query_transform: jedno z {list(QUERY_TRANSFORMS)}")
        if self.fusion not in FUSIONS:
            raise ValueError(f"fusion: jedno z {list(FUSIONS)}")


# Strategia = zmiany względem ustawień domyślnych.
PRESETS = {
    "basic":       {},
    "rewrite":     {"query_transform": "rewrite"},
    "hyde":        {"query_transform": "hyde"},
    "multi_query": {"query_transform": "multi_query", "fusion": "max"},
    "rag_fusion":  {"query_transform": "multi_query", "fusion": "rrf"},
    "crag":        {"grade": True},
}


def preset(name: str, **changes) -> Settings:
    """Ustawienia presetu, np. preset("rag_fusion", top=4)."""
    return Settings(**(PRESETS[name] | changes))


# ── 2. Stan ────────────────────────────────────────────────────────────────

class Chunk(TypedDict):
    """Fragment tekstu znaleziony w indeksie."""
    id: str
    text: str
    start_index: int      # od którego znaku korpusu zaczyna się fragment
    similarity: float     # najlepsze podobieństwo do któregoś z zapytań (0–1)
    score: float          # wynik, według którego ustalono kolejność
    found_by: list[str]   # gdzie go znaleziono, np. "q2#3" = zapytanie q2, pozycja 3


class State(TypedDict, total=False):
    """Stan grafu. Na starcie jest tylko question, resztę dopisują węzły."""
    question: str
    queries: list[str]            # transform_query: zapytania, którymi szukamy
    rankings: list[list[Chunk]]   # retrieve: osobny ranking dla każdego zapytania
    context: list[Chunk]          # fuse, grade: fragmenty, które dostanie model
    rejected: list[Chunk]         # grade: fragmenty odrzucone przez model
    retried: bool                 # retry: czy już ponawialiśmy wyszukiwanie
    answer: str                   # generate
    tokens: dict                  # generate: ile tokenów zużył model


# ── 3. Prompty ─────────────────────────────────────────────────────────────

CORPUS = "Baza zawiera angielskie teksty o starożytnej Grecji i filozofii greckiej."

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Odpowiadaj po polsku wyłącznie na podstawie podanych fragmentów. "
     "Po każdym stwierdzeniu podaj numer fragmentu, np. [2]. Jeśli fragmenty "
     "nie zawierają odpowiedzi, napisz: „Nie znalazłem tego w dostępnych fragmentach.”"),
    ("human", "Fragmenty:\n\n{context}\n\nPytanie: {question}"),
])

REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", f"{CORPUS} Przepisz pytanie na krótkie zapytanie do wyszukiwarki, "
               "po angielsku, z nazwami osób i pojęć. Zwróć tylko zapytanie."),
    ("human", "{question}"),
])

HYDE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", f"{CORPUS} Napisz po angielsku krótki fragment (3–5 zdań) w stylu "
               "podręcznika, który odpowiada na pytanie. Zwróć tylko ten fragment."),
    ("human", "{question}"),
])

MULTI_QUERY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", f"{CORPUS} Napisz {{n}} różne wersje pytania po angielsku: "
               "z synonimami, ogólniej i bardziej szczegółowo."),
    ("human", "{question}"),
])

GRADE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Dla każdego fragmentu po kolei odpowiedz true, jeśli pomaga odpowiedzieć "
               "na pytanie, albo false. Fragmentów jest {n}."),
    ("human", "Pytanie: {question}\n\nFragmenty:\n\n{context}"),
])


def numbered(chunks: list[Chunk]) -> str:
    """Fragmenty ponumerowane [1]…[n] – tak trafiają do promptu."""
    return "\n\n".join(f"[{i}] {chunk['text']}" for i, chunk in enumerate(chunks, 1))


# ── 4. Techniki ────────────────────────────────────────────────────────────
# Każda technika to funkcja, a słownik (rejestr) mapuje nazwę z ustawień na funkcję.
# Nowa technika = nowa funkcja + wpis w słowniku. Węzły nie mają ifów na strategie.

# Przekształcenie pytania: (pytanie, ustawienia) → lista zapytań do wyszukania.

def no_transform(question: str, settings: Settings) -> list[str]:
    return [question]


def rewrite(question: str, settings: Settings) -> list[str]:
    """Model przepisuje pytanie na lepsze zapytanie do wyszukiwarki."""
    return [llm().invoke(REWRITE_PROMPT.invoke({"question": question})).content.strip()]


def hyde(question: str, settings: Settings) -> list[str]:
    """HyDE: model pisze hipotetyczną odpowiedź i szukamy fragmentów podobnych do niej."""
    return [llm().invoke(HYDE_PROMPT.invoke({"question": question})).content.strip()]


class Queries(BaseModel):   # kształt odpowiedzi modelu dla multi_query (structured output)
    queries: list[str]


def multi_query(question: str, settings: Settings) -> list[str]:
    """Pytanie + kilka jego wersji – każda szuka osobno."""
    prompt = MULTI_QUERY_PROMPT.invoke({"question": question, "n": settings.n_queries})
    result = llm().with_structured_output(Queries).invoke(prompt)
    return [question] + result.queries[: settings.n_queries]


QUERY_TRANSFORMS = {
    "none": no_transform,
    "rewrite": rewrite,
    "hyde": hyde,
    "multi_query": multi_query,
}

# Łączenie rankingów: lista rankingów → jeden ranking bez powtórzeń.


def merge(rankings: list[list[Chunk]]) -> dict[str, Chunk]:
    """Każdy fragment raz: z listą wszystkich miejsc, gdzie go znaleziono."""
    merged: dict[str, Chunk] = {}
    for ranking in rankings:
        for chunk in ranking:
            if chunk["id"] in merged:
                seen = merged[chunk["id"]]
                seen["found_by"] += chunk["found_by"]
                seen["similarity"] = max(seen["similarity"], chunk["similarity"])
            else:
                merged[chunk["id"]] = {**chunk, "found_by": list(chunk["found_by"])}
    return merged


def max_similarity(rankings: list[list[Chunk]]) -> list[Chunk]:
    """Kolejność według najlepszego podobieństwa."""
    chunks = [{**c, "score": c["similarity"]} for c in merge(rankings).values()]
    return sorted(chunks, key=lambda c: c["score"], reverse=True)


def rrf(rankings: list[list[Chunk]]) -> list[Chunk]:
    """Reciprocal Rank Fusion: wynik = suma 1 / (60 + pozycja) ze wszystkich rankingów.

    Liczą się tylko pozycje, więc fragment znaleziony przez kilka zapytań
    dostaje kilka składników sumy i awansuje.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for position, chunk in enumerate(ranking, 1):
            scores[chunk["id"]] = scores.get(chunk["id"], 0) + 1 / (60 + position)
    chunks = [{**c, "score": scores[c["id"]]} for c in merge(rankings).values()]
    return sorted(chunks, key=lambda c: c["score"], reverse=True)


FUSIONS = {
    "max": max_similarity,
    "rrf": rrf,
}


# ── 5. Węzły ───────────────────────────────────────────────────────────────
# Każdy węzeł dostaje stan i ustawienia (runtime.context), a zwraca tylko pola,
# które zmienia. LangGraph dopisuje je do stanu.

def transform_query(state: State, runtime: Runtime[Settings]) -> dict:
    """question → queries"""
    transform = QUERY_TRANSFORMS[runtime.context.query_transform]
    try:
        queries = transform(state["question"], runtime.context)
    except Exception:   # model zawiódł (np. niepoprawny JSON) – szukamy samym pytaniem
        queries = [state["question"]]
    return {"queries": queries}


def retrieve(state: State, runtime: Runtime[Settings]) -> dict:
    """queries → rankings: k najbliższych fragmentów dla każdego zapytania."""
    settings = runtime.context
    index = load_index(settings.chunk_size, settings.overlap)
    rankings = []
    for query_no, query in enumerate(state["queries"]):
        results = index.similarity_search_with_score(query, k=settings.k)
        rankings.append([
            Chunk(id=doc.id, text=doc.page_content, start_index=doc.metadata["start_index"],
                  similarity=score, score=score, found_by=[f"q{query_no}#{position}"])
            for position, (doc, score) in enumerate(results, 1)
        ])
    return {"rankings": rankings}


def fuse(state: State, runtime: Runtime[Settings]) -> dict:
    """rankings → context: jeden ranking bez powtórzeń, przycięty do top."""
    combine = FUSIONS[runtime.context.fusion]
    return {"context": combine(state["rankings"])[: runtime.context.top]}


class Grades(BaseModel):   # kształt odpowiedzi gradera: ocena dla każdego fragmentu
    relevant: list[bool]


def grade(state: State, runtime: Runtime[Settings]) -> dict:
    """context → tylko fragmenty, które model uznał za przydatne (gdy grade=True)."""
    chunks = state["context"]
    if not runtime.context.grade or not chunks:
        return {"rejected": []}
    prompt = GRADE_PROMPT.invoke(
        {"question": state["question"], "context": numbered(chunks), "n": len(chunks)}
    )
    try:
        verdicts = llm().with_structured_output(Grades).invoke(prompt).relevant
    except Exception:
        verdicts = []
    if len(verdicts) != len(chunks):   # ocena niepewna – zostawiamy wszystkie fragmenty
        return {"rejected": []}
    return {
        "context": [c for c, ok in zip(chunks, verdicts) if ok],
        "rejected": [c for c, ok in zip(chunks, verdicts) if not ok],
    }


def after_grade(state: State, runtime: Runtime[Settings]) -> str:
    """Krawędź warunkowa – zwraca nazwę następnego węzła.

    Jeśli grader odrzucił wszystko, szukamy jeszcze raz przepisanym pytaniem (tylko raz).
    """
    if runtime.context.grade and not state["context"] and not state.get("retried"):
        return "retry"
    return "generate"


def retry(state: State, runtime: Runtime[Settings]) -> dict:
    """Przepisuje pytanie (technika rewrite) – graf wraca do retrieve."""
    return {"queries": rewrite(state["question"], runtime.context), "retried": True}


def generate(state: State, runtime: Runtime[Settings]) -> dict:
    """question + context → answer"""
    if not state["context"]:
        return {"answer": "Nie znalazłem tego w dostępnych fragmentach.", "tokens": {}}
    prompt = RAG_PROMPT.invoke({"context": numbered(state["context"]), "question": state["question"]})
    message = llm().invoke(prompt)
    usage = message.usage_metadata or {}
    return {
        "answer": message.content,
        "tokens": {"input": usage.get("input_tokens", 0), "output": usage.get("output_tokens", 0)},
    }


# ── 6. Graf ────────────────────────────────────────────────────────────────

builder = StateGraph(State, context_schema=Settings)
for node in (transform_query, retrieve, fuse, grade, retry, generate):
    builder.add_node(node)   # nazwa węzła = nazwa funkcji

builder.add_edge(START, "transform_query")
builder.add_edge("transform_query", "retrieve")
builder.add_edge("retrieve", "fuse")
builder.add_edge("fuse", "grade")
builder.add_conditional_edges("grade", after_grade, ["retry", "generate"])
builder.add_edge("retry", "retrieve")
builder.add_edge("generate", END)

graph = builder.compile()
