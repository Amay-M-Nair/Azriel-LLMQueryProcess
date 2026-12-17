import type { Turn } from "../api";
import { looksLikeTable } from "../citations";
import { routeLabel } from "./SourceLine";

/** What the pipeline did for one question (9.3): intent, route, rewrites, chunks, tokens, $, timings. */
export function TracePanel({ turn }: { turn: Turn }) {
  const { route, done } = turn;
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
                      {[p.ticker ?? "any company", p.fiscal_year ? `FY${p.fiscal_year}` : null, p.fiscal_period].filter(Boolean).join(" ")}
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
              {turn.sources.length} given ({turn.sources.filter((s) => s.kind === "table" || looksLikeTable(s.text)).length} tables) ·
              reranker scores {turn.sources[turn.sources.length - 1].score.toFixed(3)}–{turn.sources[0].score.toFixed(3)}
              <ScoreBars scores={turn.sources.map((s) => s.score)} />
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
  return (
    <table className="timings">
      <tbody>
        {entries.map(([stage, s]) => (
          <tr key={stage}>
            <th scope="row">{stage}</th>
            <td className="bar-cell">
              <span className="bar" style={{ width: `${Math.max(2, (s / max) * 100)}%` }} />
            </td>
            <td className="num">{s.toFixed(2)} s</td>
          </tr>
        ))}
        <tr className="total">
          <th scope="row">total</th>
          <td />
          <td className="num">{total.toFixed(2)} s</td>
        </tr>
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
