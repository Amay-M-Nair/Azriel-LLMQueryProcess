import type { Source } from "./api";

// Citation markers in answer text. gpt-oss writes [2] or 【2】 (NEO 2.5), and
// sometimes several together ([1][3] or [1, 3]); all of them become numbers.

type Part = { kind: "text"; text: string } | { kind: "cite"; n: number };

const MARKER = /\[(\d+(?:\s*,\s*\d+)*)\]|【(\d+(?:\s*,\s*\d+)*)】/g;

export function splitCitations(text: string): Part[] {
  const parts: Part[] = [];
  let last = 0;
  for (const match of text.matchAll(MARKER)) {
    const at = match.index ?? 0;
    if (at > last) parts.push({ kind: "text", text: text.slice(last, at) });
    for (const n of (match[1] ?? match[2]).split(",")) parts.push({ kind: "cite", n: Number(n.trim()) });
    last = at + match[0].length;
  }
  if (last < text.length) parts.push({ kind: "text", text: text.slice(last) });
  return parts;
}

/** Whether a passage is a table, or laid out as one (cells joined by " | "). */
export function isTable({ kind, text }: Source): boolean {
  return kind === "table" || text.split("\n").filter((line) => line.includes(" | ")).length >= 3;
}

const NUMERIC = /^[($\-–—]*[\d,.]+%?\)?$/;

export function isNumeric(cell: string): boolean {
  return NUMERIC.test(cell.replace(/\s/g, ""));
}

/** Filings print "$" and ")" or "%" in cells of their own; each joins the figure beside it. */
function joinSymbols(cells: string[]): string[] {
  const out: string[] = [];
  let carry = "";
  for (const cell of cells) {
    if (/^[$€£(]+$/.test(cell)) {
      carry += cell;
    } else if (/^[)%]+$/.test(cell) && out.length) {
      out[out.length - 1] += cell;
    } else {
      out.push(carry + cell);
      carry = "";
    }
  }
  if (carry) out.push(carry);
  return out;
}

/** A table chunk's text as rows of cells. Lines without " | " before the first row are captions. */
export function tableRows(text: string): { caption: string[]; rows: string[][] } {
  const caption: string[] = [];
  const rows: string[][] = [];
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    if (!line) continue;
    // Split before trimming: a header row with an empty first cell starts with " | ".
    if (raw.includes(" | ")) rows.push(joinSymbols(raw.trimEnd().split(" | ").map((cell) => cell.trim())));
    else if (rows.length === 0) caption.push(line);
    else rows.push([line]);
  }
  // A row of figures only (a header of years) lines up with the figures, not the labels.
  const width = Math.max(0, ...rows.map((r) => r.length));
  const aligned = rows.map((r) =>
    r.length > 1 && r.length < width && isNumeric(r[0]) && r.every(isNumeric) ? [...Array(width - r.length).fill(""), ...r] : r,
  );
  return { caption, rows: aligned };
}
