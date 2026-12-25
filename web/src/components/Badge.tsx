import type { Turn } from "../api";

type Tone = "good" | "warn" | "neutral" | "bad" | "busy";

/** How an answer stands: what became of the question, then its verdict (9.2, 7.4). */
export function verdictOf(turn: Turn): { label: string; tone: Tone; title: string } {
  if (turn.status === "working") return { label: "Working", tone: "busy", title: "The answer is on its way." };
  if (turn.status === "stopped") return { label: "Stopped", tone: "neutral", title: "You stopped this question." };
  if (turn.status === "error") return { label: "Failed", tone: "bad", title: turn.error ?? "" };

  if (turn.answer?.declined) return { label: "Declined", tone: "neutral", title: "The filings do not answer this." };
  const route = turn.route?.route;
  if (route === "direct") return { label: "Not from the filings", tone: "neutral", title: "Answered from general knowledge." };
  if (route === "calculate") return { label: "Calculated", tone: "neutral", title: "Worked out locally, no model." };
  if (route === "clarify") return { label: "Needs detail", tone: "neutral", title: "The question was not clear enough to search." };

  const { verdict, counts, claims, reason } = turn.verdict ?? {};
  if (verdict === "supported") {
    return {
      label: "Supported",
      tone: "good",
      title: counts?.check
        ? `No claim was found missing from its passage. ${counts.check} of ${claims?.length} are marked "check": a second reading was not satisfied.`
        : "Every claim was checked against the passages it cites.",
    };
  }
  if (verdict === "partly unsupported") {
    return {
      label: "Partly unsupported",
      tone: "warn",
      title: `${counts?.unsupported} of ${claims?.length} claims are marked unsupported: the passages they cite do not hold what they say.`,
    };
  }
  return { label: "Not checked", tone: "neutral", title: reason || "The claims could not be checked against their passages." };
}

export function Badge({ turn }: { turn: Turn }) {
  const { label, tone, title } = verdictOf(turn);
  return (
    <span className={`badge ${tone}`} title={title}>
      {label}
    </span>
  );
}
