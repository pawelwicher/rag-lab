"""Krok 2: chunking i wyszukiwanie w pamięci.

Uruchom:  python kroki/k02_chunking.py
          python kroki/k02_chunking.py --chunk-size 300 --overlap 50 --k 3

Cały dokument to za dużo na jeden wektor – jego sens by się rozmył (pamiętasz
długi akapit z kroku 1?). Dlatego dzielimy go na fragmenty (chunki), każdy
zamieniamy na wektor i szukamy fragmentów najbliższych pytaniu.
"""
import argparse
import os
import statistics
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

CORPUS = Path(__file__).parent.parent / "data" / "test.txt"
BATCH = 64  # ile fragmentów wysyłamy do modelu embeddingów naraz

parser = argparse.ArgumentParser(description="Chunking i wyszukiwanie w pamięci")
parser.add_argument("--chunk-size", type=int, default=300, help="maks. długość fragmentu (znaki)")
parser.add_argument("--overlap", type=int, default=200, help="zakładka między fragmentami (znaki)")
parser.add_argument("--k", type=int, default=4, help="ile fragmentów zwracać")
args = parser.parse_args()


def one_line(text: str, limit: int) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


# 1. Wczytanie. Loader (np. TextLoader z książki) robi w gruncie rzeczy tylko to:
#    czyta plik i opakowuje treść w Document z metadanymi.
text = CORPUS.read_text(encoding="utf-8")
docs = [Document(page_content=text, metadata={"source": CORPUS.name})]
print("== 1. Dokument ==")
print(f"Dokumentów: {len(docs)}, znaków: {len(text):,}")
print(f"Metadane:   {docs[0].metadata}")

# 2. Podział. Splitter tnie najpierw po pustych liniach, potem po końcach wierszy,
#    spacjach, a w ostateczności w środku słowa – tak, żeby zmieścić się w chunk_size.
splitter = RecursiveCharacterTextSplitter(
    chunk_size=args.chunk_size,
    chunk_overlap=args.overlap,
    add_start_index=True,  # zapisuje w metadanych, od którego znaku zaczyna się fragment
)
chunks = splitter.split_documents(docs)
lengths = [len(c.page_content) for c in chunks]

print(f"\n== 2. Podział (chunk_size={args.chunk_size}, overlap={args.overlap}) ==")
print(f"Fragmentów: {len(chunks)}")
print(f"Długość:    min {min(lengths)}, średnio {statistics.mean(lengths):.0f}, max {max(lengths)}")
print(f"Metadane:   {chunks[1].metadata}")

# Ile znaków faktycznie wspólnych mają dwa sąsiednie fragmenty?
a, b = chunks[1], chunks[2]
a_end = a.metadata["start_index"] + len(a.page_content)
shared = a_end - b.metadata["start_index"]
print(f"\nZakładka fragmentów 1 i 2: {max(shared, 0)} znaków (ustawione: {args.overlap})")
if shared > 0:
    print(f'   Wspólny tekst: "{one_line(text[b.metadata["start_index"]:a_end], 150)}"')

# 3. Embeddingi wszystkich fragmentów, partiami, z postępem
embeddings = OllamaEmbeddings(
    model=os.getenv("EMBED_MODEL", "bge-m3"),
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
)
store = InMemoryVectorStore(embeddings)

print("\n== 3. Embeddingi ==")
start = time.perf_counter()
for i in range(0, len(chunks), BATCH):
    store.add_documents(chunks[i : i + BATCH])
    print(f"\r   Osadzono {min(i + BATCH, len(chunks))}/{len(chunks)}", end="", flush=True)
elapsed = time.perf_counter() - start
print(f"\n   Czas: {elapsed:.1f} s ({len(chunks) / elapsed:.0f} fragmentów/s)")

# 4. Wyszukiwanie – pytanie zamieniane na wektor, porównywane ze wszystkimi fragmentami
print("\n== 4. Wyszukiwanie ==")
print("Korpus jest po angielsku – pytaj po polsku albo po angielsku. Pusta linia kończy.")
while True:
    try:
        query = input("\nPytanie> ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if not query:
        break

    start = time.perf_counter()
    results = store.similarity_search_with_score(query, k=args.k)
    elapsed_ms = (time.perf_counter() - start) * 1000

    for rank, (chunk, score) in enumerate(results, 1):
        position = chunk.metadata["start_index"] / len(text) * 100
        print(f"{rank}. {score:.3f}  [{position:4.1f}% tekstu]  {one_line(chunk.page_content, 110)}")
    print(f"   ({elapsed_ms:.0f} ms)")

    best = results[0][0].page_content
    print("\n   Najlepszy fragment w całości:")
    print("   " + best.replace("\n", "\n   "))
