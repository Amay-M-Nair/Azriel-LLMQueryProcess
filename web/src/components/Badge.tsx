import type { Turn } from "../api";

type Tone = "good" | "warn" | "neutral" | "bad" | "busy";

/** The verdict badge (9.2, 7.4). The `verdict` event wins when it arrives. A turn that
 *  never gets one (the verdict is off, or could not run) says only what is known: whether
 *  each claim cites a passage. */
export function verdictOf(turn: Turn): { label: string; tone: Tone; title: string } | null {
  if (turn.status === "working") return { label: "Working", tone: "busy", title: "The answer is on its way." };
  if (turn.status === "stopped") return { label: "Stopped", tone: "neutral", title: "You stopped this question." };
  if (turn.status === "error") return { label: "Failed", tone: "bad", title: turn.error?.message ?? "" };

  if (turn.verdict) {
    const v = turn.verdict.toLowerCase();
    const counts = turn.verdictInfo?.counts ?? {};
    const claims = turn.verdictInfo?.claims?.length ?? 0;
    if (v.startsWith("supported")) {
      const check = counts.check ?? 0;
      return {
        label: "Supported",
        tone: "good",
        title: check
          ? `No claim was found missing from its passage. ${check} of ${claims} are marked "check": a second reading was not satisfied.`
          : "Every claim was checked against the passages it cites.",
      };
    }
    if (v.includes("unsupported")) {
      const n = counts.unsupported ?? 0;
      return {
        label: "Partly unsupported",
        tone: "warn",
        title: n ? `${n} of ${claims} claims are marked unsupported: the passages they cite do not hold what they say.`
                 : "Some claims were not found in their passages.",
      };
    }
    if (v.startsWith("declined")) return { label: "Declined", tone: "neutral", title: "The filings do not answer this." };
    if (v.startsWith("unchecked")) {
      return { label: "Not checked", tone: "neutral", title: turn.verdictInfo?.reason || "The claims could not be checked against their passages." };
    }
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
        title: "Every claim cites a passage. They were not checked against the passages.",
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
