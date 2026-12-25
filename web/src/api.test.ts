import { describe, expect, it, vi } from "vitest";
import {
  apply, answerText, ask, endTurn, historyOf, newTurn, NO_FILTER, readNdjson,
  type AskEvent, type ClaimMark, type RouteEvent, type Source, type Turn,
} from "./api";
import { splitCitations, tableRows } from "./citations";
import { verdictOf } from "./components/Badge";
import { periodLabel, searchScores } from "./components/TracePanel";

function streamOf(pieces: string[]): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder();
  return new ReadableStream({
    start(controller) {
      for (const p of pieces) controller.enqueue(encoder.encode(p));
      controller.close();
    },
  });
}

async function collect(stream: ReadableStream<Uint8Array>): Promise<unknown[]> {
  const out: unknown[] = [];
  for await (const item of readNdjson(stream)) out.push(item);
  return out;
}

describe("readNdjson", () => {
  it("reads objects split across chunks, blank lines and a last line without a newline", async () => {
    const items = await collect(streamOf(['{"type":"st', 'age","text":"a"}\n\n{"type":"tok', 'en","text":"é"}\n{"type":"done"}']));
    expect(items).toEqual([{ type: "stage", text: "a" }, { type: "token", text: "é" }, { type: "done" }]);
  });

  it("keeps a multi-byte character split between chunks whole", async () => {
    const bytes = new TextEncoder().encode('{"text":"【2】"}\n');
    const stream = new ReadableStream<Uint8Array>({
      start(c) {
        c.enqueue(bytes.slice(0, 11));
        c.enqueue(bytes.slice(11));
        c.close();
      },
    });
    expect(await collect(stream)).toEqual([{ text: "【2】" }]);
  });
});

/** The verdict event for an answer whose claims got these marks. */
function verdict(said: string, marks: ClaimMark["status"][], reason = ""): AskEvent {
  const counts = { supported: 0, check: 0, unsupported: 0, unchecked: 0 };
  for (const mark of marks) counts[mark]++;
  return { type: "verdict", verdict: said, counts, reason, claims: marks.map((status, i) => ({ n: i + 1, status, reasons: [], by: "both" })) };
}

const EVENTS: AskEvent[] = [
  { type: "stage", text: "Working out what you are asking" },
  { type: "route", intent: "document_query", route: "retrieval", searched_for: "Apple net sales", rewritten: false, facets: null, split: null },
  {
    type: "sources",
    items: [{ n: 1, filing: "AAPL 10-K FY2026", ticker: "AAPL", form: "10-K", fiscal_year: 2026, fiscal_period: "FY",
      accession: "x", chunk_id: "c", start_char: 0, end_char: 10, section: "MD&A", kind: "table", score: 0.9, text: "t" }],
  },
  { type: "token", text: "Net sales were $416 billion [1]." },
  { type: "answer", answer: { claims: [{ text: "Net sales were $416 billion.", citations: [1] }], declined: false, decline_reason: null } },
  verdict("supported", ["supported"]),
  { type: "done", seconds: { intent: 0.4 }, total_seconds: 0.4, after_seconds: 0,
    tokens: { prompt_tokens: 9, cached_tokens: 0, completion_tokens: 1, reasoning_tokens: 0 }, cost: 0.001, api_calls: 2, invalid_replies: 0, notes: [] },
];

describe("apply", () => {
  it("builds a finished turn from the stream's events", () => {
    const turn = EVENTS.reduce(apply, newTurn(1, "q"));
    expect(turn.status).toBe("done");
    expect(turn.stages).toHaveLength(1);
    expect(turn.sources[0].kind).toBe("table");
    expect(answerText(turn)).toBe("Net sales were $416 billion. [1]");
    expect(verdictOf(turn).label).toBe("Supported");
  });

  it("marks an error, and ignores event types it does not know", () => {
    let turn = apply(newTurn(1, "q"), { type: "future" } as unknown as AskEvent);
    expect(turn.status).toBe("working");
    turn = apply(turn, { type: "error", message: "rate limited" });
    expect(turn).toMatchObject({ status: "error", error: "rate limited" });
  });

  it("says a refusal in the service's own words", async () => {
    for (const status of [429, 503]) {
      vi.stubGlobal("fetch", async () => new Response('{"detail": "It opens again at midnight UTC."}', { status }));
      const heard: AskEvent[] = [];
      await ask("q", [], NO_FILTER, (e) => heard.push(e));
      expect(heard).toEqual([{ type: "error", message: "It opens again at midnight UTC." }]);
    }
    vi.unstubAllGlobals();
  });

  it("says when an answer was declined, and when it is not from the filings", () => {
    const answered = (declined: boolean): AskEvent => ({
      type: "answer",
      answer: { declined, claims: declined ? [] : [{ text: "EBITDA is a measure of profit.", citations: [] }], decline_reason: null },
    });
    const done = { ...newTurn(1, "q"), status: "done" as const };
    expect(verdictOf(apply(done, answered(true))).label).toBe("Declined");
    const direct = { ...done, route: { ...(EVENTS[1] as RouteEvent), route: "direct" } };
    expect(verdictOf(apply(direct, answered(false)))).toMatchObject({ label: "Not from the filings", tone: "neutral" });
  });

  it("reads the verdict: supported (with a note on weak marks), partly unsupported, or not checked", () => {
    const of = (event: AskEvent) => verdictOf(apply({ ...newTurn(1, "q"), status: "done" }, event));
    const partly = of(verdict("partly unsupported", ["supported", "unsupported", "check"]));
    expect(partly).toMatchObject({ label: "Partly unsupported", tone: "warn" });
    expect(partly.title).toContain("1 of 3");
    const weak = of(verdict("supported", ["check"]));
    expect(weak).toMatchObject({ label: "Supported", tone: "good" });
    expect(weak.title).toContain("marked \"check\"");
    expect(of(verdict("unchecked", ["unchecked"], "neither check could run"))).toMatchObject({ label: "Not checked", title: "neither check could run" });
  });
});

describe("endTurn", () => {
  it("shows a stopped question as stopped, not failed, and leaves a finished one alone", () => {
    const stopped = endTurn(newTurn(1, "q"), true);
    expect(stopped.error).toBeUndefined();
    expect(verdictOf(stopped)).toMatchObject({ label: "Stopped", tone: "neutral" });
    expect(verdictOf(endTurn(newTurn(1, "q"), false))).toMatchObject({ label: "Failed", tone: "bad" });
    const done = { ...newTurn(1, "q"), status: "done" as const };
    expect(endTurn(done, true)).toBe(done);
  });
});

describe("trace labels", () => {
  it("leaves XBRL facts out of the search scores: they are scored another way", () => {
    const source = (kind: string, score: number) => ({ kind, score }) as Source;
    expect(searchScores([source("text", 0.832), source("table", 0.739), source("fact", 1.575)])).toEqual([0.832, 0.739]);
  });

  it("says the fiscal year once", () => {
    expect(periodLabel({ ticker: "AAPL", fiscal_year: 2026, fiscal_period: "FY" })).toBe("AAPL FY2026");
    expect(periodLabel({ ticker: "AAPL", fiscal_year: 2026, fiscal_period: "Q3" })).toBe("AAPL FY2026 Q3");
    expect(periodLabel({ ticker: null, fiscal_year: null, fiscal_period: "FY" })).toBe("any company FY");
  });
});

describe("historyOf", () => {
  it("sends the last four finished turns, never one still working or failed", () => {
    const turns: Turn[] = Array.from({ length: 6 }, (_, i) => ({ ...newTurn(i, `q${i}`), status: "done", text: `a${i}` }));
    turns.push(newTurn(9, "working"));
    turns.push({ ...newTurn(10, "failed"), status: "error" });
    expect(historyOf(turns).map((h) => h.question)).toEqual(["q2", "q3", "q4", "q5"]);
  });
});

describe("splitCitations", () => {
  it("reads [n], 【n】 and [n, m]", () => {
    expect(splitCitations("A [1]. B 【2】 C [3, 4]")).toEqual([
      { kind: "text", text: "A " }, { kind: "cite", n: 1 }, { kind: "text", text: ". B " }, { kind: "cite", n: 2 },
      { kind: "text", text: " C " }, { kind: "cite", n: 3 }, { kind: "cite", n: 4 },
    ]);
  });

  it("leaves text without markers alone", () => {
    expect(splitCitations("The filing does not say.")).toEqual([{ kind: "text", text: "The filing does not say." }]);
  });
});

describe("tableRows", () => {
  it("splits a table chunk into a caption and rows", () => {
    expect(tableRows("Net sales by category\n | 2026 | 2025\niPhone | 209,586 | 201,183\n")).toEqual({
      caption: ["Net sales by category"],
      rows: [["", "2026", "2025"], ["iPhone", "209,586", "201,183"]],
    });
  });

  it("joins $ and ) cells to their figures, and lines a header of years up with the figures", () => {
    const text = "2026 | 2025\niPhone | $ | 254,098 | $ | 209,586\nOther | ( | 1,234 | ) | 5";
    expect(tableRows(text).rows).toEqual([["", "2026", "2025"], ["iPhone", "$254,098", "$209,586"], ["Other", "(1,234)", "5"]]);
  });
});
