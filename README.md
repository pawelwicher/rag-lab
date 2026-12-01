# RAG Lab

Laboratorium strategii RAG na lokalnej Ollamie: to samo pytanie można przepuścić
przez różne strategie wyszukiwania i porównać fragmenty, odpowiedzi oraz czasy.

| Katalog | Co to jest |
|---|---|
| `rag-lab-be/` | backend w Pythonie: indeks, graf LangGraph, czat w konsoli, serwer `langgraph dev` |
| `rag-lab-fe/` | frontend w Angularze: to samo pytanie w kilku kolumnach, każda z innym presetem |

## Backend – `rag-lab-be`

| Plik | Co robi |
|---|---|
| `config.py` | ustawienia z `.env` i modele (czat, embeddingi) |
| `index.py` | buduje indeks: korpus → fragmenty → embeddingi → plik w `data/` |
| `graph.py` | **cały potok RAG jako graf LangGraph** – najważniejszy plik |
| `chat.py` | uruchamia graf w konsoli |
| `langgraph.json` | konfiguracja serwera `langgraph dev` (dla frontendu) |
| `data/test.txt` | korpus – teksty, w których szukamy |

```powershell
cd rag-lab-be
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
ollama pull qwen3:8b
ollama pull bge-m3

python index.py                          # raz: buduje indeks (data/index_…json)
python chat.py                           # pytania w konsoli, preset basic
python chat.py --preset rag_fusion
python chat.py --compare "Kim byli sofiści?"
langgraph dev                            # serwer dla frontendu: http://127.0.0.1:2024
```

### Strategie

Strategia to zestaw ustawień (`Settings` w `graph.py`):

| Preset | Co robi |
|---|---|
| `basic` | szuka samym pytaniem |
| `rewrite` | model przepisuje pytanie na zapytanie do wyszukiwarki |
| `hyde` | model pisze hipotetyczną odpowiedź i szukamy fragmentów podobnych do niej |
| `multi_query` | kilka wersji pytania, wyniki według najlepszego podobieństwa |
| `rag_fusion` | kilka wersji pytania, wyniki łączone przez RRF |
| `crag` | model odrzuca fragmenty nie na temat; gdy odrzuci wszystkie – szuka jeszcze raz |

### Jak czytać graph.py

Od góry do dołu: **ustawienia → stan → prompty → techniki → węzły → graf**.

```
START → transform_query → retrieve → fuse → grade ──→ generate → END
                             ↑                  │
                             └──── retry ←──────┘
```

Techniki (przekształcanie pytania, łączenie wyników) są w słownikach
`QUERY_TRANSFORMS` i `FUSIONS`. Nowa technika = nowa funkcja + wpis w słowniku.

## Frontend – `rag-lab-fe`

Dwa terminale:

```powershell
# 1. backend
cd rag-lab-be
.venv\Scripts\activate
langgraph dev                 # graf "lab" z graph.py na http://127.0.0.1:2024

# 2. frontend
cd rag-lab-fe
npm install                   # raz
npm start                     # http://localhost:4200
```

| Plik | Co robi |
|---|---|
| `src/app/lab.ts` | jedyne miejsce, które rozmawia z backendem: presety, typy, `runLab()` |
| `src/app/lab-column.ts` | kolumna: wybór presetu + `resource()` ze streamem |
| `src/app/app.ts` | pole pytania, lista kolumn, podświetlanie wspólnych fragmentów |

Jak to działa:
- `runLab()` wywołuje `client.runs.stream(null, "lab", { input: { question }, context: ustawienia, streamMode: ["updates", "messages-tuple"] })`.
  `updates` = stan po każdym węźle grafu, `messages` = tokeny odpowiedzi na żywo.
- `context` to pola `Settings` z `graph.py` – wysyłamy tylko te, które preset zmienia.
- Kolumny liczą się po kolei (kolejka w `lab.ts`), bo Ollama i tak liczy jedno zapytanie naraz – dzięki temu czasy są porównywalne.
- Nowe pytanie albo zmiana presetu przerywa bieżący przebieg (`abortSignal`) i zaczyna nowy.
- Żółte tło = fragment, który znalazła więcej niż jedna kolumna.

Ustawienia domyślne serwer zwraca przez `client.assistants.getSchemas(id)` (pole `context_schema`);
`id` asystenta daje `client.assistants.search({ graphId: "lab" })`.
