import type { Source } from "../api";
import { looksLikeTable } from "../citations";

export function SourceLine({ source, cited }: { source: Source; cited: boolean }) {
  return (
    <span className="source-line">
      <span className={cited ? "n cited" : "n"}>{source.n}</span>
      <span className="filing">{source.filing}</span>
      {source.section && <span className="section">{source.section}</span>}
      {(() => {
        const table = source.kind === "table" || looksLikeTable(source.text);
        return <span className={table ? "kind table" : "kind"}>{table ? "Table" : "Passage"}</span>;
      })()}
      <span className="score" title="Reranker score">
        {source.score.toFixed(3)}
      </span>
    </span>
  );
}

export function routeLabel(route: string): string {
  return (
    {
      retrieval: "Searched the filings",
      decompose: "Split into sub-questions",
      direct: "Answered without the filings",
      calculate: "Worked out locally",
      clarify: "Needs a clearer question",
    }[route] ?? route
  );
}
