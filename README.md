# RAG Lab

Porównywarka strategii wyszukiwania (RAG) na lokalnej Ollamie, budowana krok po kroku.
Każdy ukończony krok ma tag w gicie (`krok-00`, `krok-01`, …).

## Uruchomienie

```powershell
py -m venv .venv               # Python 3.11+
.venv\Scripts\activate
pip install -r requirements.txt  # instaluje pakiet raglab (pip install -e .[dev])
ollama pull qwen3:8b
ollama pull bge-m3
docker compose up -d            # Postgres + pgvector
python check.py

python scripts/build_index.py --list         # jakie indeksy są w bazie
python scripts/build_index.py                # zbuduj indeks domyślny (1000/200)
python scripts/run_graph.py --preset rag_fusion   # jeden przebieg z raportem
python scripts/compare.py "Kim byli sofiści?"     # wszystkie presety obok siebie
pytest -v
```

## Struktura

```
raglab/                 aplikacja (pakiet Pythona)
  settings.py           ustawienia z .env
  models.py             model czatu i embeddingi
  store.py              indeksy w pgvector
  indexing.py           wczytanie korpusu, podział, budowa indeksu
  pipeline/             graf RAG
    config.py           PipelineConfig + presety (strategia = zestaw ustawień)
    state.py            Chunk, LabState
    prompts.py          prompty
    query_transforms.py rejestr technik przekształcania pytania
    retrieval.py        wyszukiwanie dla listy zapytań
    fusion.py           rejestr sposobów łączenia rankingów
    budget.py           mieszczenie kontekstu w oknie modelu
    metrics.py          pomiary: czas, wywołania modelu, tokeny
    nodes.py            węzły grafu
    graph.py            połączenia węzłów
scripts/                skrypty konsolowe (indeks, uruchomienie grafu, porównanie)
tests/                  testy (pytest)
kroki/                  lekcje k01–k06 – zapis nauki, nie są rozwijane dalej
```

## Postęp

**A. Mechanika RAG (skrypty)**
- [x] 0. Środowisko
- [x] 1. Embeddingi z bliska
- [x] 2. Chunking i wyszukiwanie w pamięci
- [x] 3. pgvector
- [x] 4. Basic RAG ze streamingiem
- [x] 5. Multi-query
- [x] 6. RRF

**B. LangGraph**
- [x] 7. Potok jako graf
- [x] 7b. Porządki: pakiet raglab
- [ ] 8. Metryki (+ ćwiczenie: rewrite, HyDE)
- [ ] 9. `langgraph dev`

**C. Angular**
- [ ] 10. Szkielet i jedna kolumna
- [ ] 11. Pełna kolumna
- [ ] 12. Wiele kolumn

**D. Ewaluacja**
- [ ] 13. Warianty indeksu
- [ ] 14. Zbiór testowy
- [ ] 15. Ewaluacja i dashboard (+ ćwiczenie: grader)
