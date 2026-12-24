import type { Period, Source, Turn } from "../api";
import { looksLikeTable } from "../citations";
import { routeLabel } from "./SourceLine";

// The stages that run after the reader has the answer, so they are not part of the total
// (AFTER_ANSWER in server/backend/query_processor.py).
const AFTER_ANSWER = ["verdict"];

export function periodLabel(p: Period): string {
  // "FY2026" already says the whole year; "FY" is only needed when no year was named.
  const period = p.fiscal_year && p.fiscal_period === "FY" ? null : p.fiscal_period;
  return [p.ticker ?? "any company", p.fiscal_year ? `FY${p.fiscal_year}` : null, period].filter(Boolean).join(" ");
}

/** The passages' search scores. An XBRL fact is scored by the words it shares with the question, which is
 *  another scale, so facts are left out. */
export function searchScores(sources: Source[]): number[] {
  return sources.filter((s) => s.kind !== "fact").map((s) => s.score);
}

/** What the pipeline did for one question (9.3): intent, route, rewrites, chunks, tokens, $, timings. */
export function TracePanel({ turn }: { turn: Turn }) {
  const { route, done } = turn;
  const scores = searchScores(turn.sources);
  const facts = turn.sources.length - scores.length;
  const summary = [
    done && `${done.total_seconds.toFixed(1)} s`,
    done?.cost != null && money(done.cost),
    done && `${done.api_calls} model call${done.api_calls === 1 ? "" : "s"}`,
  ].filter(Boolean);

  return (
    <details className="trace">
      <summary>
        Trace{summary.length > 0 && <span className="muted"> · {summary.join(" · ")}</span>}
      </summary>
      <dl className="trace-grid">
        {route && (
          <>
            <dt>Intent</dt>
            <dd>{route.intent ?? "—"}</dd>
            <dt>Route</dt>
            <dd>
              {route.route ?? "—"}
              {route.route && <span className="muted"> · {routeLabel(route.route)}</span>}
            </dd>
            <dt>Searched for</dt>
            <dd>
              <q>{route.searched_for}</q>
              {route.rewritten && <span className="tag">rewritten from the conversation</span>}
            </dd>
            {route.facets && (
              <>
                <dt>Asks about</dt>
                <dd>
                  {route.facets.periods.length === 0 && !route.facets.metric && <span className="muted">nothing specific</span>}
                  {route.facets.periods.map((p, i) => (
                    <span key={i} className="tag">
                      {periodLabel(p)}
                    </span>
                  ))}
                  {route.facets.metric && <span className="tag metric">{route.facets.metric}</span>}
                </dd>
              </>
            )}
            {route.split && (
              <>
                <dt>Sub-questions</dt>
                <dd>
                  <ol className="plain-list">
                    {route.split.steps.map((s, i) => (
                      <li key={i}>{s}</li>
                    ))}
                  </ol>
                </dd>
                {route.split.worked.length > 0 && (
                  <>
                    <dt>Worked out</dt>
                    <dd>
                      <ul className="plain-list mono">
                        {route.split.worked.map((w, i) => (
                          <li key={i}>{w}</li>
                        ))}
                      </ul>
                    </dd>
                  </>
                )}
              </>
            )}
          </>
        )}

        {turn.sources.length > 0 && (
          <>
            <dt>Chunks</dt>
            <dd>
              {turn.sources.length} given ({turn.sources.filter((s) => s.kind === "table" || looksLikeTable(s.text)).length} tables
              {facts > 0 && `, ${facts} XBRL facts`})
              {scores.length > 0 && (
                <>
                  {" · "}search scores {Math.min(...scores).toFixed(3)} to {Math.max(...scores).toFixed(3)}
                  <ScoreBars scores={scores} />
                </>
              )}
            </dd>
          </>
        )}

        {done && (
          <>
            <dt>Tokens</dt>
            <dd>
              {num(done.tokens.prompt_tokens)} in
              {done.tokens.cached_tokens ? <span className="muted"> ({num(done.tokens.cached_tokens)} cached)</span> : null}
              {" · "}
              {num(done.tokens.completion_tokens)} out
              {done.tokens.reasoning_tokens ? <span className="muted"> ({num(done.tokens.reasoning_tokens)} reasoning)</span> : null}
            </dd>
            <dt>Cost</dt>
            <dd>
              {done.cost != null ? money(done.cost) : "—"} · {done.api_calls} model calls
              {done.invalid_replies > 0 && <span className="muted"> · {done.invalid_replies} replies retried</span>}
            </dd>
            <dt>Timings</dt>
            <dd>
              <Timings seconds={done.seconds} total={done.total_seconds} />
            </dd>
            {done.notes.length > 0 && (
              <>
                <dt>Notes</dt>
                <dd>
                  <ul className="plain-list">
                    {done.notes.map((n, i) => (
                      <li key={i}>{n}</li>
                    ))}
                  </ul>
                </dd>
              </>
            )}
          </>
        )}
      </dl>
    </details>
  );
}

function Timings({ seconds, total }: { seconds: Record<string, number>; total: number }) {
  const entries = Object.entries(seconds);
  if (!entries.length) return <span className="muted">—</span>;
  const max = Math.max(...entries.map(([, s]) => s), 0.001);
  const row = ([stage, s]: [string, number], label = stage) => (
    <tr key={stage}>
      <th scope="row">{label}</th>
      <td className="bar-cell">
        <span className="bar" style={{ width: `${Math.max(2, (s / max) * 100)}%` }} />
      </td>
      <td className="num">{s.toFixed(2)} s</td>
    </tr>
  );
  return (
    <table className="timings">
      <tbody>
        {entries.filter(([stage]) => !AFTER_ANSWER.includes(stage)).map((e) => row(e))}
        <tr className="total">
          <th scope="row">total</th>
          <td />
          <td className="num">{total.toFixed(2)} s</td>
        </tr>
        {entries.filter(([stage]) => AFTER_ANSWER.includes(stage)).map((e) => row(e, `${e[0]} (after the answer)`))}
      </tbody>
    </table>
  );
}

function ScoreBars({ scores }: { scores: number[] }) {
  const max = Math.max(...scores, 1e-6);
  const min = Math.min(...scores, 0);
  const span = max - min || 1;
  return (
    <span className="score-bars" aria-hidden="true">
      {scores.map((s, i) => (
        <span key={i} style={{ height: `${10 + ((s - min) / span) * 90}%` }} />
      ))}
    </span>
  );
}

function num(n: number | undefined): string {
  return (n ?? 0).toLocaleString();
}

function money(dollars: number): string {
  return dollars < 0.01 ? `$${dollars.toFixed(4)}` : `$${dollars.toFixed(3)}`;
}
