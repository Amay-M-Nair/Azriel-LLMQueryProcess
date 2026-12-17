// One sample question per question type (ROADMAP 9.3), taken from the golden set
// (server/evaluation/golden.jsonl), so each is one the evaluation measures.

export type Sample = { type: string; label: string; question: string; needsHistory?: boolean };

export const SAMPLES: Sample[] = [
  { type: "table_lookup", label: "Table lookup", question: "What were Apple's total net sales in fiscal 2026?" },
  {
    type: "text_lookup",
    label: "Text lookup",
    question: "About how many full-time equivalent employees did Apple have at the end of fiscal 2026?",
  },
  {
    type: "cross_period",
    label: "Across periods",
    question: "How much did Apple's Services net sales grow from fiscal 2025 to fiscal 2026?",
  },
  {
    type: "follow_up",
    label: "Follow-up",
    question: "And how did that compare with the year before?",
    needsHistory: true,
  },
  { type: "definition", label: "Definition", question: "What does Apple include in its Wearables category?" },
  {
    type: "summary",
    label: "Summary",
    question: "Summarize how Microsoft's Intelligent Cloud segment performed in fiscal 2026.",
  },
  {
    type: "unanswerable",
    label: "Not in the filing",
    question: "How many Apple Vision Pro units did Apple sell in fiscal 2026?",
  },
];
