import { useMemo, useState, type ReactNode } from "react";
import type { ClaimMark, Source, Turn } from "../api";
import { splitCitations } from "../citations";
import { Badge } from "./Badge";
import { SourceCard } from "./SourceCard";
import { TracePanel } from "./TracePanel";
import { SourceLine, routeLabel } from "./SourceLine";

export function TurnView({ turn }: { turn: Turn }) {
  const [open, setOpen] = useState<number[]>([]);
  const byN = useMemo(() => new Map(turn.sources.map((s) => [s.n, s])), [turn.sources]);
  const cited = useMemo(() => citedNumbers(turn), [turn]);
  const toggle = (n: number) => setOpen((list) => (list.includes(n) ? list.filter((x) => x !== n) : [...list, n]));
  const working = turn.status === "working";
  const hasBody = Boolean(turn.answer || turn.text || turn.message);

  return (
    <article className="turn">
      <div className="question">
        <p>{turn.question}</p>
      </div>

      <div className={`answer-card ${turn.status}`}>
        <header className="answer-head">
          <Badge turn={turn} />
          {turn.route?.route && <span className="route-tag">{routeLabel(turn.route.route)}</span>}
        </header>

        {working && !hasBody && <Stages stages={turn.stages} />}

        {hasBody && <AnswerBody turn={turn} byN={byN} open={open} onCite={toggle} />}

        {turn.error && (
          <div className="error" role="alert">
            {turn.error.message}
            {turn.error.retry_after ? ` Try again in ${turn.error.retry_after} s.` : ""}
          </div>
        )}

        {open.length > 0 && (
          <div className="opened">
            {open.map((n) => {
              const source = byN.get(n);
              return source ? <SourceCard key={n} source={source} cited onClose={() => toggle(n)} /> : null;
            })}
          </div>
        )}

        {turn.sources.length > 0 && (
          <details className="sources">
            <summary>
              {turn.sources.length} passages given to the answer
              {cited.size > 0 && <span className="muted"> · {cited.size} cited</span>}
            </summary>
            <ol className="source-list">
              {turn.sources.map((s) => (
                <li key={s.n}>
                  <details className="source-row">
                    <summary>
                      <SourceLine source={s} cited={cited.has(s.n)} />
                    </summary>
                    <SourceCard source={s} cited={cited.has(s.n)} bare />
                  </details>
                </li>
              ))}
            </ol>
          </details>
        )}

        {(turn.route || turn.done) && <TracePanel turn={turn} />}
      </div>
    </article>
  );
}

function AnswerBody({
  turn,
  byN,
  open,
  onCite,
}: {
  turn: Turn;
  byN: Map<number, Source>;
  open: number[];
  onCite: (n: number) => void;
}) {
  const cite = (n: number, key: string) => <Cite key={key} n={n} source={byN.get(n)} on={open.includes(n)} onClick={onCite} />;
  const marks = new Map((turn.verdictInfo?.claims ?? []).map((m) => [m.n, m]));

  // The structured answer (3.3): one claim at a time, each with its citations.
  if (turn.answer && !turn.answer.declined && turn.answer.claims.length) {
    return (
      <div className="answer-text">
        {turn.answer.claims.map((claim, i) => (
          <span key={i} className={claimClass(marks.get(i + 1)?.status)} title={claimTitle(marks.get(i + 1))}>
            {/[.!?:;)"”]$/.test(claim.text.trim()) ? claim.text.trim() : claim.text.trim() + "."}
            <CiteGroup numbers={claim.citations} cite={(n, j) => cite(n, `${i}-${j}`)} />{" "}
          </span>
        ))}
      </div>
    );
  }
  // A decline, the streamed text, or a message ("ask a question").
  const text = turn.text || (turn.answer?.declined ? turn.answer.decline_reason ?? "" : "") || turn.message || "";
  return (
    <div className={turn.answer?.declined ? "answer-text declined" : "answer-text"}>
      {text.split(/\n{2,}/).map((para, p) => (
        <p key={p}>
          {splitCitations(para).map((part, i) => (part.kind === "text" ? part.text : cite(part.n, `${p}-${i}`)))}
        </p>
      ))}
    </div>
  );
}

/** A claim's look by its verdict mark (7.4): only an unsupported or "check" claim stands out. */
function claimClass(status?: string): string {
  return status === "unsupported" || status === "check" ? `claim ${status}` : "claim";
}

function claimTitle(mark?: ClaimMark): string | undefined {
  if (!mark || (mark.status !== "unsupported" && mark.status !== "check")) return undefined;
  const lead = mark.status === "unsupported" ? "Not found in the passages it cites." : "Check this against its passage.";
  return [lead, ...mark.reasons].join(" ");
}

const SHOWN_CITES = 3;

/** A claim's citations: the first few, and the rest behind "+n". */
function CiteGroup({ numbers, cite }: { numbers: number[]; cite: (n: number, j: number) => ReactNode }) {
  const [all, setAll] = useState(false);
  if (!numbers.length) return null;
  const shown = all || numbers.length <= SHOWN_CITES + 1 ? numbers : numbers.slice(0, SHOWN_CITES);
  return (
    <span className="cites">
      {shown.map((n, j) => cite(n, j))}
      {shown.length < numbers.length && (
        <button type="button" className="cite more" title="Show every citation" onClick={() => setAll(true)}>
          +{numbers.length - shown.length}
        </button>
      )}
    </span>
  );
}

function Cite({ n, source, on, onClick }: { n: number; source?: Source; on: boolean; onClick: (n: number) => void }) {
  if (!source) return <sup className="cite missing" title="Not among the passages given">[{n}]</sup>;
  return (
    <button
      type="button"
      className={on ? "cite on" : "cite"}
      aria-expanded={on}
      title={`${source.filing}${source.section ? ` · ${source.section}` : ""}`}
      onClick={() => onClick(n)}
    >
      {n}
    </button>
  );
}

function Stages({ stages }: { stages: string[] }) {
  if (!stages.length) return <p className="stage current">Sending your question…</p>;
  return (
    <ol className="stages">
      {stages.map((s, i) => (
        <li key={i} className={i === stages.length - 1 ? "stage current" : "stage"}>
          {s}
        </li>
      ))}
    </ol>
  );
}

function citedNumbers(turn: Turn): Set<number> {
  const out = new Set<number>();
  if (turn.answer && !turn.answer.declined) for (const c of turn.answer.claims) c.citations.forEach((n) => out.add(n));
  else for (const part of splitCitations(turn.text)) if (part.kind === "cite") out.add(part.n);
  return out;
}
