import { useCallback, useEffect, useRef, useState } from "react";
import {
  apply,
  ask,
  fetchFilings,
  historyOf,
  newTurn,
  NO_FILTER,
  type Filing,
  type FilterChoice,
  type Turn,
} from "./api";
import { FilterPanel } from "./components/FilterPanel";
import { SampleQuestions } from "./components/SampleQuestions";
import { TurnView } from "./components/TurnView";
import { Composer } from "./components/Composer";

type FilingsState = { status: "loading" } | { status: "ready"; filings: Filing[] } | { status: "failed"; message: string };

export default function App() {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [filters, setFilters] = useState<FilterChoice>(NO_FILTER);
  const [filings, setFilings] = useState<FilingsState>({ status: "loading" });
  const [draft, setDraft] = useState("");
  const abort = useRef<AbortController | null>(null);
  const nextId = useRef(1);
  const bottom = useRef<HTMLDivElement>(null);

  const loadFilings = useCallback(() => {
    const controller = new AbortController();
    setFilings({ status: "loading" });
    fetchFilings(controller.signal)
      .then((list) => setFilings({ status: "ready", filings: list }))
      .catch((error: Error) => {
        if (!controller.signal.aborted) setFilings({ status: "failed", message: error.message });
      });
    return () => controller.abort();
  }, []);

  useEffect(loadFilings, [loadFilings]);

  const working = turns.some((t) => t.status === "working");

  const submit = useCallback(
    (question: string) => {
      const text = question.trim();
      if (!text || working) return;
      const id = nextId.current++;
      const history = historyOf(turns);
      setTurns((all) => [...all, newTurn(id, text)]);
      setDraft("");
      const controller = new AbortController();
      abort.current = controller;
      const update = (fn: (t: Turn) => Turn) => setTurns((all) => all.map((t) => (t.id === id ? fn(t) : t)));
      ask(text, history, filters, (event) => update((t) => apply(t, event)), controller.signal).finally(() => {
        // A stream that ended without done or error (or was stopped) still finishes the turn.
        update((t) =>
          t.status === "working"
            ? controller.signal.aborted
              ? { ...t, status: "error", error: { message: "Stopped." } }
              : { ...t, status: "error", error: { message: "The answer stream ended early." } }
            : t,
        );
        if (abort.current === controller) abort.current = null;
      });
    },
    [turns, filters, working],
  );

  const stop = () => abort.current?.abort();

  const newConversation = () => {
    stop();
    setTurns([]);
  };

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [turns.length]);

  return (
    <div className="app">
      <aside className="sidebar">
        <header className="brand">
          <div className="brand-mark" aria-hidden="true" />
          <div>
            <h1>Azriel</h1>
            <p>SEC 10-K and 10-Q filings</p>
          </div>
        </header>
        <FilterPanel filings={filings} filters={filters} onChange={setFilters} onRetry={loadFilings} />
        <SampleQuestions disabled={working} hasHistory={turns.some((t) => t.status === "done")} onPick={submit} />
      </aside>

      <main className="main">
        <div className="conversation" aria-live="polite">
          {turns.length === 0 ? (
            <section className="welcome">
              <h2>Ask about a company's filings</h2>
              <p>
                Every answer cites the passages or tables it came from. When the filings don't hold the
                answer, it says <q>The filing does not say</q> rather than guessing.
              </p>
              <p className="muted">Pick a sample on the left, or type a question below.</p>
            </section>
          ) : (
            turns.map((turn) => <TurnView key={turn.id} turn={turn} />)
          )}
          <div ref={bottom} />
        </div>
        <Composer
          value={draft}
          onChange={setDraft}
          onSubmit={() => submit(draft)}
          onStop={stop}
          onNewConversation={newConversation}
          working={working}
          hasTurns={turns.length > 0}
          filters={filters}
        />
      </main>
    </div>
  );
}
