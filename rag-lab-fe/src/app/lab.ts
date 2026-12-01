// Wszystko, co frontend wie o backendzie: graf "lab" z graph.py, uruchomiony przez `langgraph dev`.
import { Client } from '@langchain/langgraph-sdk';

const client = new Client({ apiUrl: 'http://127.0.0.1:2024' });

/** Pola klasy Settings z graph.py. Podajemy tylko zmienione – resztę serwer weźmie z domyślnych. */
export interface Settings {
  chunk_size?: number;
  overlap?: number;
  query_transform?: 'none' | 'rewrite' | 'hyde' | 'multi_query';
  n_queries?: number;
  k?: number;
  fusion?: 'max' | 'rrf';
  top?: number;
  grade?: boolean;
}

/** To samo co PRESETS w graph.py, plus opis z README. */
export const PRESETS: Record<string, { about: string; settings: Settings }> = {
  basic:       { about: 'szuka samym pytaniem', settings: {} },
  rewrite:     { about: 'model przepisuje pytanie na zapytanie do wyszukiwarki', settings: { query_transform: 'rewrite' } },
  hyde:        { about: 'model pisze hipotetyczną odpowiedź i szukamy fragmentów podobnych do niej', settings: { query_transform: 'hyde' } },
  multi_query: { about: 'kilka wersji pytania, wyniki według najlepszego podobieństwa', settings: { query_transform: 'multi_query', fusion: 'max' } },
  rag_fusion:  { about: 'kilka wersji pytania, wyniki łączone przez RRF', settings: { query_transform: 'multi_query', fusion: 'rrf' } },
  crag:        { about: 'model odrzuca fragmenty nie na temat; gdy odrzuci wszystkie – szuka jeszcze raz', settings: { grade: true } },
};

/** Fragment tekstu – jak Chunk w graph.py. */
export interface Chunk {
  id: string;
  text: string;
  similarity: number;   // najlepsze podobieństwo do któregoś z zapytań (0–1)
  score: number;        // wynik, według którego ustalono kolejność
  found_by: string[];   // np. "q2#3" = zapytanie q2, pozycja 3
}

/** Jeden przebieg grafu: pola stanu z graph.py + to, co mierzymy w przeglądarce. */
export interface Run {
  status: 'queued' | 'running' | 'done';
  steps: { node: string; seconds: number }[];
  queries: string[];
  context: Chunk[];
  rejected: Chunk[];
  answer: string;
  tokens?: { input: number; output: number };
  seconds: number;
}

export const QUEUED: Run = { status: 'queued', steps: [], queries: [], context: [], rejected: [], answer: '', seconds: 0 };

// Lokalna Ollama i tak liczy jedno zapytanie naraz. Kolejka puszcza przebiegi po jednym,
// więc czasy w kolumnach da się porównać.
let queue = Promise.resolve();

/**
 * Uruchamia graf i po każdym evencie oddaje (yield) aktualny stan przebiegu.
 * streamMode:
 *   "updates"        → { nazwa_węzła: to, co węzeł zwrócił }   – po każdym kroku grafu
 *   "messages-tuple" → [kawałek wiadomości, metadane]          – tokeny z modelu na żywo
 */
export async function* runLab(question: string, settings: Settings, signal: AbortSignal): AsyncGenerator<Run> {
  // Stajemy w kolejce: czekamy na poprzedni przebieg, a następny będzie czekał na nas.
  const previous = queue;
  let release!: () => void;
  queue = new Promise((resolve) => (release = resolve));
  try {
    await previous;
    signal.throwIfAborted();

    const started = performance.now();
    let stepStarted = started;
    const since = (time: number) => (performance.now() - time) / 1000;
    let run: Run = { ...QUEUED, status: 'running' };
    yield run;

    const events = client.runs.stream(null, 'lab', {
      input: { question },
      context: settings,
      streamMode: ['updates', 'messages-tuple'],
      signal,                  // abort w przeglądarce…
      onDisconnect: 'cancel',  // …przerywa też bieg na serwerze
    });

    for await (const { event, data } of events) {
      if (event === 'updates') {
        for (const [node, update] of Object.entries(data)) {
          run = { ...run, ...(update as Partial<Run>), steps: [...run.steps, { node, seconds: since(stepStarted) }] };
          stepStarted = performance.now();
        }
      } else if (event === 'messages') {
        const [chunk, metadata] = data;
        // Tokeny lecą z każdego wywołania modelu (np. multi_query, grade) – pokazujemy tylko odpowiedź.
        if (metadata['langgraph_node'] === 'generate') run = { ...run, answer: run.answer + chunk.content };
      } else if (event === 'error') {
        throw new Error(data.message);
      }
      run = { ...run, seconds: since(started) };
      yield run;
    }
    yield { ...run, status: 'done', seconds: since(started) };
  } finally {
    release(); // wpuszczamy następny przebieg – także po błędzie i po przerwaniu
  }
}
