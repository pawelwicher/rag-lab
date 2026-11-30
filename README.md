# RAG Lab

Laboratorium strategii wyszukiwania (RAG) na lokalnej Ollamie. To samo pytanie
można przepuścić przez różne strategie – basic, rewrite, HyDE, multi-query,
RAG-Fusion, CRAG – porównać fragmenty, odpowiedzi, czasy i tokeny, a potem
ocenić strategie na zbiorze testowym.

Backend: pakiet Pythona `raglab` + serwer LangGraph (`langgraph dev`) z czterema
grafami i REST API dla frontendu.

## Wymagania

- Python 3.11+
- [Ollama](https://ollama.com) z modelami `qwen3:8b` i `bge-m3`
- Docker (Postgres z pgvector)

## Uruchomienie

```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt        # pakiet raglab + langgraph dev, pytest
ollama pull qwen3:8b
ollama pull bge-m3
docker compose up -d                   # Postgres + pgvector na porcie 6025

python scripts/check_env.py            # sprawdza Ollamę, modele, bazę, korpus
python scripts/build_index.py          # indeks domyślny (fragmenty 1000/200)

langgraph dev                          # serwer na http://localhost:2024
```

Ustawienia (modele, okno kontekstu, adres bazy) można zmienić w pliku `.env` –
wzór w `.env.example`.

## Serwer

`langgraph dev` wystawia grafy (uruchamianie, streaming) i REST API z `raglab/api`.
Frontend uruchamia grafy przez SDK LangGraph (`@langchain/langgraph-sdk`), a dane
czyta z REST API.

### Grafy

| Graf | Wejście | Kontekst | Streaming |
|---|---|---|---|
| `lab` | `{question, label?}` | `PipelineConfig` (ustawienia strategii) | `updates` – stan po każdym węźle, `messages-tuple` – tokeny odpowiedzi (węzeł `generate`) |
| `build_index` | `{chunk_size, overlap, reset?}` | – | `custom` – `{done, total}` |
| `make_dataset` | `{name, size, chunk_size?, overlap?, seed?}` | – | `custom` – `{done, total, question}` |
| `evaluate` | `{dataset_id, presets?, overrides?, judge?}` | – | `custom` – `{done, total, preset, question, hit, correct}` |

Przykład (TypeScript):

```ts
const client = new Client({ apiUrl: "http://localhost:2024" });
const stream = client.runs.stream(null, "lab", {
  input: { question: "Kim byli sofiści?", label: "rag_fusion" },
  context: { query_transform: "multi_query", fusion: "rrf" },
  streamMode: ["updates", "messages-tuple"],
});
for await (const part of stream) { /* … */ }
```

Graf `lab`:

```
START → transform_query → retrieve → fuse → grade_context ─┬→ fit_context → generate → record_run → END
                             ↑                              │
                             └──────── retry_search ←───────┘  (grader odrzucił wszystko)
```

### REST API

| Metoda | Ścieżka | Opis |
|---|---|---|
| GET | `/lab/options` | ustawienia domyślne, presety z opisami, dostępne techniki, modele |
| GET | `/lab/indexes` | warianty indeksu z liczbą fragmentów |
| DELETE | `/lab/indexes/{table}` | usunięcie wariantu |
| GET | `/lab/corpus?start=&end=` | fragment korpusu (np. źródło pytania testowego) |
| GET | `/lab/runs?limit=&offset=` | historia przebiegów (skrót) |
| GET | `/lab/runs/{id}` | przebieg ze szczegółami |
| GET / POST | `/lab/datasets` | zbiory testowe: lista / nowy pusty zbiór |
| GET / DELETE | `/lab/datasets/{id}` | zbiór z pytaniami / usunięcie |
| POST | `/lab/datasets/{id}/items` | ręcznie dodane pytanie: `{question, reference_answer?, sources: [{start, end}]}` |
| DELETE | `/lab/datasets/{id}/items/{item_id}` | usunięcie pytania |
| GET | `/lab/evaluations` | lista ewaluacji |
| GET | `/lab/evaluations/{id}` | ewaluacja z podsumowaniem i wynikami pytań |

Dokumentacja wszystkich tras (razem z trasami serwera LangGraph): http://localhost:2024/docs

## Strategie

Strategia to zestaw ustawień `PipelineConfig`. Presety:

| Preset | Ustawienia | Opis |
|---|---|---|
| `basic` | – | szukanie samym pytaniem |
| `rewrite` | `query_transform=rewrite` | model przepisuje pytanie na zapytanie dla wyszukiwarki |
| `hyde` | `query_transform=hyde` | model pisze hipotetyczny fragment z odpowiedzią i to nim szukamy |
| `multi_query` | `query_transform=multi_query, fusion=max` | kilka wersji pytania, sortowanie po podobieństwie |
| `rag_fusion` | `query_transform=multi_query, fusion=rrf` | kilka wersji pytania, łączenie przez RRF |
| `crag` | `grade=true` | grader odrzuca fragmenty nie na temat; gdy nic nie zostanie – ponowne szukanie |

Ustawienia:

| Pole | Domyślnie | Znaczenie |
|---|---|---|
| `chunk_size`, `overlap` | 1000, 200 | wariant indeksu |
| `query_transform` | `none` | `none`, `rewrite`, `hyde`, `multi_query` |
| `n_queries` | 3 | wersji pytania w multi-query |
| `k` | 4 | fragmentów na jedno zapytanie |
| `fusion` | `max` | łączenie rankingów: `max`, `rrf` |
| `rrf_k` | 60 | wygładzenie RRF |
| `top` | 6 | ile fragmentów dostaje model |
| `grade` | `false` | grader fragmentów |

Nowa technika = funkcja w `raglab/pipeline/query_transforms.py` (albo `fusion.py`)
i wpis w rejestrze. Walidacja ustawień, API i grafy zobaczą ją same.

## Ewaluacja

Pytanie testowe ma odpowiedź wzorcową i źródło – zakres znaków w korpusie.
Fragment jest trafny, jeśli pokrywa się ze źródłem na co najmniej 100 znakach.
Dzięki temu jeden zbiór ocenia każdy wariant indeksu.

- **hit** – czy w kontekście jest trafny fragment,
- **MRR** – 1 / pozycja pierwszego trafnego fragmentu,
- **recall** – jaka część źródeł została trafiona,
- **poprawność** – LLM-sędzia porównuje odpowiedź z odpowiedzią wzorcową.

## Skrypty konsolowe

```powershell
python scripts/check_env.py
python scripts/build_index.py --list | --chunk-size 300 --overlap 50 | --reset | --drop TABELA
python scripts/run_graph.py --preset rag_fusion            # odpowiedź na żywo + raport
python scripts/run_graph.py --draw                         # schemat grafu (Mermaid)
python scripts/compare.py "Kim byli sofiści?"              # wszystkie presety obok siebie
python scripts/make_dataset.py grecja-20 --size 20         # zbiór testowy z korpusu
python scripts/evaluate.py grecja-20                       # ewaluacja presetów
```

## Struktura

```
raglab/
  settings.py           ustawienia z .env
  models.py             model czatu i embeddingi
  db.py                 połączenie z bazą, schemat tabel aplikacji
  store.py              indeksy w pgvector
  indexing.py           wczytanie korpusu, podział, budowa indeksu (+ graf build_index)
  repository.py         przebiegi, zbiory testowe, ewaluacje
  pipeline/             graf lab
    config.py           PipelineConfig + presety
    state.py            Chunk, LabState, reducery pomiarów
    prompts.py          prompty
    query_transforms.py rejestr technik przekształcania pytania
    retrieval.py        wyszukiwanie
    fusion.py           rejestr sposobów łączenia rankingów
    grading.py          grader fragmentów
    budget.py           mieszczenie kontekstu w oknie modelu
    metrics.py          pomiary: czas, wywołania modelu, tokeny
    nodes.py            węzły
    graph.py            połączenia węzłów
  evaluation/
    scoring.py          hit, MRR, recall, agregaty
    judge.py            LLM-sędzia
    dataset.py          generowanie zbioru testowego (+ graf make_dataset)
    runner.py           ewaluacja (+ graf evaluate)
  api/app.py            REST API
scripts/                skrypty konsolowe
tests/                  testy (pytest)
data/test.txt           korpus
langgraph.json          konfiguracja serwera LangGraph
docker-compose.yml      Postgres + pgvector
```

## Testy

```powershell
pytest -v
```

Testy nie wołają Ollamy (model jest podstawiony). Testy API z bazą są pomijane,
gdy Postgres nie działa.
