-- Krok 3: co właściwie jest w bazie? Zapytania do uruchomienia w psql:
--   docker exec -it rag-lab-db psql -U raglab
-- i wklejaj po jednym. Albo całość naraz (PowerShell):
--   Get-Content kroki\k03_zapytania.sql | docker exec -i rag-lab-db psql -U raglab
-- Nazwa tabeli dotyczy domyślnego wariantu (bge-m3, 1000/200).

-- 1. Jakie tabele są w bazie
\dt

-- 2. Struktura tabeli: id, treść, wektor i metadane w JSON
\d chunks_bge_m3_c1000_o200

-- 3. Ile fragmentów i jaki wymiar wektora
SELECT count(*) AS fragmentow,
       vector_dims((SELECT embedding FROM chunks_bge_m3_c1000_o200 LIMIT 1)) AS wymiar
FROM chunks_bge_m3_c1000_o200;

-- 4. Kilka fragmentów z metadanymi
SELECT langchain_id,
       left(replace(content, E'\n', ' '), 60) AS poczatek,
       langchain_metadata->>'start_index' AS start_index
FROM chunks_bge_m3_c1000_o200
ORDER BY (langchain_metadata->>'start_index')::int
LIMIT 5;

-- 5. Jak wygląda wektor "od środka": pierwsze liczby
SELECT left(embedding::text, 80) || '…' AS wektor
FROM chunks_bge_m3_c1000_o200
LIMIT 1;

-- 6. Wyszukiwanie w czystym SQL: fragmenty najbliższe fragmentowi o agoge
--    (wychowaniu w Sparcie). Operator <=> to odległość kosinusowa z pgvector –
--    dokładnie tego używa PGVectorStore pod spodem.
SELECT left(replace(b.content, E'\n', ' '), 70) AS fragment,
       round((a.embedding <=> b.embedding)::numeric, 3) AS odleglosc
FROM chunks_bge_m3_c1000_o200 a
JOIN chunks_bge_m3_c1000_o200 b ON true
WHERE a.langchain_id = (
    SELECT langchain_id FROM chunks_bge_m3_c1000_o200
    WHERE content LIKE '%agoge%'
    ORDER BY (langchain_metadata->>'start_index')::int
    LIMIT 1
)
ORDER BY a.embedding <=> b.embedding
LIMIT 5;
