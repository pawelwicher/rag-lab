# RAG Lab

Laboratorium strategii RAG na lokalnej Ollamie: to samo pytanie można przepuścić
przez różne strategie wyszukiwania i porównać fragmenty, odpowiedzi oraz czasy.

## Pliki

| Plik | Co robi |
|---|---|
| `config.py` | ustawienia z `.env` i modele (czat, embeddingi) |
| `index.py` | buduje indeks: korpus → fragmenty → embeddingi → plik w `data/` |
| `graph.py` | **cały potok RAG jako graf LangGraph** – najważniejszy plik |
| `chat.py` | uruchamia graf w konsoli |
| `langgraph.json` | konfiguracja serwera `langgraph dev` (dla frontendu) |
| `data/test.txt` | korpus – teksty, w których szukamy |

## Uruchomienie

```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
ollama pull qwen3:8b
ollama pull bge-m3

python index.py                          # raz: buduje indeks (data/index_…json)
python chat.py                           # pytania w konsoli, preset basic
python chat.py --preset rag_fusion
python chat.py --compare "Kim byli sofiści?"
```

## Strategie

Strategia to zestaw ustawień (`Settings` w `graph.py`):

| Preset | Co robi |
|---|---|
| `basic` | szuka samym pytaniem |
| `rewrite` | model przepisuje pytanie na zapytanie do wyszukiwarki |
| `hyde` | model pisze hipotetyczną odpowiedź i szukamy fragmentów podobnych do niej |
| `multi_query` | kilka wersji pytania, wyniki według najlepszego podobieństwa |
| `rag_fusion` | kilka wersji pytania, wyniki łączone przez RRF |
| `crag` | model odrzuca fragmenty nie na temat; gdy odrzuci wszystkie – szuka jeszcze raz |

## Jak czytać graph.py

Od góry do dołu: **ustawienia → stan → prompty → techniki → węzły → graf**.

```
START → transform_query → retrieve → fuse → grade ──→ generate → END
                             ↑                  │
                             └──── retry ←──────┘
```

Techniki (przekształcanie pytania, łączenie wyników) są w słownikach
`QUERY_TRANSFORMS` i `FUSIONS`. Nowa technika = nowa funkcja + wpis w słowniku.

## Serwer dla frontendu

```powershell
langgraph dev        # http://localhost:2024
```

Frontend uruchamia graf `lab` przez `@langchain/langgraph-sdk`:
- `input`: `{ question }`
- `context`: ustawienia, np. `{ query_transform: "multi_query", fusion: "rrf" }`
- `streamMode: ["updates", "messages-tuple"]` – stan po każdym węźle i tokeny odpowiedzi

Ustawienia domyślne serwer zwraca przez `client.assistants.getSchemas(...)` (`context_schema`).
