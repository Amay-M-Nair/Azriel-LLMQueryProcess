import type { Turn } from "../api";

type Tone = "good" | "warn" | "neutral" | "bad" | "busy";

/** The verdict badge (9.2). Phase 7.4's verdict event wins when it arrives; until
 *  then the badge says only what is known: whether each claim cites a passage. */
export function verdictOf(turn: Turn): { label: string; tone: Tone; title: string } | null {
  if (turn.status === "working") return { label: "Working", tone: "busy", title: "The answer is on its way." };
  if (turn.status === "error") return { label: "Failed", tone: "bad", title: turn.error?.message ?? "" };

  if (turn.verdict) {
    const v = turn.verdict.toLowerCase();
    if (v.startsWith("supported")) return { label: "Supported", tone: "good", title: "Every claim was checked against its passage." };
    if (v.includes("unsupported")) return { label: "Partly unsupported", tone: "warn", title: "Some claims were not found in their passages." };
    if (v.startsWith("declined")) return { label: "Declined", tone: "neutral", title: "The filings do not answer this." };
    return { label: turn.verdict, tone: "neutral", title: "" };
  }

  if (turn.answer?.declined) {
    return { label: "Declined", tone: "neutral", title: "The filings searched do not answer this." };
  }
  if (turn.answer && turn.answer.claims.length) {
    const uncited = turn.answer.claims.filter((c) => c.citations.length === 0).length;
    if (uncited === 0) {
      return {
        label: "Cited",
        tone: "good",
        title: "Every claim cites a passage. Checking each claim against its passage comes in Phase 7.",
      };
    }
    return { label: `${uncited} uncited`, tone: "warn", title: "Some claims cite no passage." };
  }
  const route = turn.route?.route;
  if (route === "direct") return { label: "Not from the filings", tone: "neutral", title: "Answered from general knowledge." };
  if (route === "calculate") return { label: "Calculated", tone: "neutral", title: "Worked out locally, no model." };
  if (route === "clarify") return { label: "Needs detail", tone: "neutral", title: "The question was not clear enough to search." };
  if (route === "retrieval" || route === "decompose") {
    return { label: "Declined", tone: "neutral", title: "Nothing in the filings matched." };
  }
  return null;
}

export function Badge({ turn }: { turn: Turn }) {
  const v = verdictOf(turn);
  if (!v) return null;
  return (
    <span className={`badge ${v.tone}`} title={v.title}>
      {v.label}
    </span>
  );
}
