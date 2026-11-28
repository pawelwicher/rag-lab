# RAG Lab

Porównywarka strategii wyszukiwania (RAG) na lokalnej Ollamie, budowana krok po kroku.
Każdy ukończony krok ma tag w gicie (`krok-00`, `krok-01`, …).

## Uruchomienie

```powershell
py -m venv .venv               # Python 3.11+ (u Ciebie 3.14)
.venv\Scripts\activate
pip install -r requirements.txt
ollama pull qwen3:8b
ollama pull bge-m3
docker compose up -d            # Postgres + pgvector (od kroku 3)
python check.py
```

## Postęp

**A. Mechanika RAG (skrypty)**
- [x] 0. Środowisko
- [x] 1. Embeddingi z bliska
- [x] 2. Chunking i wyszukiwanie w pamięci
- [ ] 3. pgvector
- [ ] 4. Basic RAG ze streamingiem
- [ ] 5. Multi-query
- [ ] 6. RRF

**B. LangGraph**
- [ ] 7. Potok jako graf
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
