// The FastAPI service (server/api): its events, the NDJSON reader, and the requests.
// The event shapes follow server/api/events.py; keep the two in step.

export const API_URL: string = (import.meta.env.VITE_API_URL as string | undefined) ?? "/api";

export type Period = { ticker: string | null; fiscal_year: number | null; fiscal_period: string | null };
export type Facets = { periods: Period[]; metric: string | null };

export type Source = {
  n: number;
  filing: string;
  ticker: string;
  form: string;
  fiscal_year: number;
  fiscal_period: string;
  accession: string;
  chunk_id: string;
  start_char: number;
  end_char: number;
  section?: string | null;
  kind?: string;
  score: number;
  text: string;
};

export type Claim = { text: string; citations: number[] };
export type Answer = { claims: Claim[]; declined: boolean; decline_reason: string | null };

export type Tokens = {
  prompt_tokens?: number;
  cached_tokens?: number;
  completion_tokens?: number;
  reasoning_tokens?: number;
};

export type RouteEvent = {
  type: "route";
  intent: string | null;
  route: string | null;
  searched_for: string;
  rewritten: boolean;
  facets: Facets | null;
  split?: { steps: string[]; worked: string[] } | null;
};

export type DoneEvent = {
  type: "done";
  seconds: Record<string, number>;
  total_seconds: number;                                  // up to the answer: what the reader waited for
  after_seconds?: number;                                 // the verdict, after the answer (7.4)
  tokens: Tokens;
  cost: number | null;
  api_calls: number;
  invalid_replies: number;
  notes: string[];
};

/** How one claim fared against the passages it cites (7.4): its mark, and why. */
export type ClaimMark = {
  n: number;                                              // the claim's number, from 1
  status: "supported" | "check" | "unsupported" | "unchecked";
  reasons: string[];
  by: string;                                             // verifier, checker, both or none
};

export type VerdictEvent = {
  type: "verdict";
  verdict: string;                                        // supported, partly unsupported, declined or unchecked
  counts?: Record<string, number>;
  reason?: string;
  claims?: ClaimMark[];
};

export type AskEvent =
  | { type: "stage"; text: string }
  | RouteEvent
  | { type: "sources"; items: Source[] }
  | { type: "token"; text: string }
  | { type: "answer"; answer: Answer }
  | { type: "message"; text: string }
  | VerdictEvent
  | DoneEvent
  | { type: "error"; message: string; retry_after?: number };

/** One question and everything the stream said about it. */
export type Turn = {
  id: number;
  question: string;
  status: "working" | "done" | "error" | "stopped";
  stages: string[];
  route?: RouteEvent;
  sources: Source[];
  text: string;
  answer?: Answer;
  message?: string;
  verdict?: string;
  verdictInfo?: VerdictEvent;
  done?: DoneEvent;
  error?: { message: string; retry_after?: number };
};

export function newTurn(id: number, question: string): Turn {
  return { id, question, status: "working", stages: [], sources: [], text: "" };
}

/** The turn after one event. Pure, so the stream's handling can be tested without a server. */
export function apply(turn: Turn, event: AskEvent): Turn {
  switch (event.type) {
    case "stage":
      return { ...turn, stages: [...turn.stages, event.text] };
    case "route":
      return { ...turn, route: event };
    case "sources":
      return { ...turn, sources: event.items };
    case "token":
      return { ...turn, text: turn.text + event.text };
    case "answer":
      return { ...turn, answer: event.answer };
    case "message":
      return { ...turn, message: event.text };
    case "verdict":
      return { ...turn, verdict: event.verdict, verdictInfo: event };
    case "done":
      return { ...turn, done: event, status: "done" };
    case "error":
      return { ...turn, error: { message: event.message, retry_after: event.retry_after }, status: "error" };
    default:
      return turn; // an event type this page does not know yet is ignored
  }
}

/** A turn whose stream is over but never said done or error: the reader stopped it, or it broke off. */
export function endTurn(turn: Turn, stopped: boolean): Turn {
  if (turn.status !== "working") return turn;
  if (stopped) return { ...turn, status: "stopped" };
  return { ...turn, status: "error", error: { message: "The answer stream ended early." } };
}

/** Each JSON object of a newline-delimited stream, as it arrives. */
export async function* readNdjson(body: ReadableStream<Uint8Array>): AsyncGenerator<unknown> {
  const reader = body.getReader();
  const decoder = new TextDecoder(); // stream: true keeps a character split between chunks whole
  let buffer = "";
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) {
        buffer += decoder.decode();
        break;
      }
      buffer += decoder.decode(value, { stream: true });
      let end: number;
      while ((end = buffer.indexOf("\n")) >= 0) {
        const line = buffer.slice(0, end).trim();
        buffer = buffer.slice(end + 1);
        if (line) yield JSON.parse(line);
      }
    }
    if (buffer.trim()) yield JSON.parse(buffer);
  } finally {
    reader.releaseLock();
  }
}

export type FilterChoice = {
  tickers: string[];
  forms: string[];
  fiscal_years: number[];
  fiscal_periods: string[];
};

export const NO_FILTER: FilterChoice = { tickers: [], forms: [], fiscal_years: [], fiscal_periods: [] };

export type HistoryTurn = { question: string; answer: string };

// The API's caps (server/utils/config.py): 4 turns of history, 4,000 characters an answer.
const MAX_HISTORY_TURNS = 4;
const MAX_HISTORY_CHARS = 4000;

/** What earlier, finished turns tell the API, for follow-up questions. */
export function historyOf(turns: Turn[]): HistoryTurn[] {
  return turns
    .filter((t) => t.status === "done")
    .slice(-MAX_HISTORY_TURNS)
    .map((t) => ({ question: t.question, answer: answerText(t).slice(0, MAX_HISTORY_CHARS) }));
}

/** The answer as plain text, citations kept as [n]. */
export function answerText(turn: Turn): string {
  if (turn.answer && !turn.answer.declined && turn.answer.claims.length) {
    return turn.answer.claims
      .map((c) => c.text + (c.citations.length ? " " + c.citations.map((n) => `[${n}]`).join("") : ""))
      .join(" ");
  }
  return turn.text || turn.message || "";
}

function emptyToNull(filters: FilterChoice): FilterChoice | null {
  const any = filters.tickers.length || filters.forms.length || filters.fiscal_years.length || filters.fiscal_periods.length;
  return any ? filters : null;
}

/** Ask a question; `onEvent` gets each event in order. Problems arrive as an error event. */
export async function ask(
  question: string,
  history: HistoryTurn[],
  filters: FilterChoice,
  onEvent: (event: AskEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, history, filters: emptyToNull(filters) }),
      signal,
    });
  } catch (error) {
    if (signal?.aborted) return;
    onEvent({ type: "error", message: "The service could not be reached. Is the API running?" });
    return;
  }
  if (!response.ok || !response.body) {
    onEvent(await errorFrom(response));
    return;
  }
  try {
    for await (const event of readNdjson(response.body)) onEvent(event as AskEvent);
  } catch (error) {
    if (signal?.aborted) return;
    onEvent({ type: "error", message: "The answer stream broke off. Please try again." });
  }
}

async function errorFrom(response: Response): Promise<AskEvent> {
  let detail: unknown = null;
  let retryAfter: number | undefined;
  try {
    const body = await response.json();
    detail = body.detail;
    retryAfter = body.retry_after;
  } catch {
    /* not JSON */
  }
  if (response.status === 429) {
    // A short wait comes in seconds; for the day's limits the service says in words when to come back.
    const words = retryAfter === undefined && typeof detail === "string" ? detail : "Too many questions for now.";
    return { type: "error", message: words, retry_after: retryAfter };
  }
  if (response.status === 503 && typeof detail === "string") return { type: "error", message: detail };
  if (response.status === 413) return { type: "error", message: "That question is too long." };
  if (response.status === 422 && Array.isArray(detail)) {
    const first = detail[0] as { msg?: string; loc?: unknown[] } | undefined;
    const where = first?.loc?.slice(1).join(".") || "request";
    return { type: "error", message: `The ${where} was not accepted: ${first?.msg ?? "invalid"}.` };
  }
  return { type: "error", message: `The service answered ${response.status}${typeof detail === "string" ? `: ${detail}` : ""}.` };
}

export type Filing = {
  ticker: string;
  company: string;
  form: string;
  fiscal_year: number;
  fiscal_period: string;
  filed: string;
  period_end: string | null;
  accession: string;
};

export async function fetchFilings(signal?: AbortSignal): Promise<Filing[]> {
  const response = await fetch(`${API_URL}/filings`, { signal });
  if (!response.ok) throw new Error(`GET /filings answered ${response.status}`);
  const body = (await response.json()) as { filings: Filing[] };
  return body.filings;
}
