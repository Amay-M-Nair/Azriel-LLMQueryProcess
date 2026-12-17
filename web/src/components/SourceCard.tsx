import { useState } from "react";
import type { Source } from "../api";
import { isNumeric, looksLikeTable, tableRows } from "../citations";
import { SourceLine } from "./SourceLine";

const CLAMP = 900; // characters shown before "Show all"

type Props = { source: Source; cited: boolean; onClose?: () => void; bare?: boolean };

/** One passage or table given to the answer (9.2). */
export function SourceCard({ source, cited, onClose, bare }: Props) {
  const isTable = source.kind === "table" || looksLikeTable(source.text);
  return (
    <div className={bare ? "source-card bare" : "source-card"}>
      {!bare && (
        <div className="source-card-head">
          <SourceLine source={source} cited={cited} />
          {onClose && (
            <button type="button" className="close" aria-label={`Close source ${source.n}`} onClick={onClose}>
              ×
            </button>
          )}
        </div>
      )}
      {isTable ? <TableView text={source.text} /> : <Passage text={source.text} />}
      <p className="source-foot muted small">
        Accession {source.accession} · characters {source.start_char.toLocaleString()}–{source.end_char.toLocaleString()}
      </p>
    </div>
  );
}

function Passage({ text }: { text: string }) {
  const [all, setAll] = useState(false);
  const long = text.length > CLAMP;
  return (
    <div className="passage">
      <p>{all || !long ? text : text.slice(0, CLAMP).trimEnd() + "…"}</p>
      {long && (
        <button type="button" className="link" onClick={() => setAll(!all)}>
          {all ? "Show less" : "Show all"}
        </button>
      )}
    </div>
  );
}

function TableView({ text }: { text: string }) {
  const { caption, rows } = tableRows(text);
  const width = Math.max(1, ...rows.map((r) => r.length));
  return (
    <div className="table-wrap">
      {caption.length > 0 && <p className="table-caption">{caption.join(" ")}</p>}
      <table>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i}>
              {row.map((cell, j) => (
                <td key={j} colSpan={j === row.length - 1 ? width - row.length + 1 : 1} className={isNumeric(cell) ? "num" : undefined}>
                  {cell}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
