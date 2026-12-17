import type { FilterChoice } from "../api";

const MAX_CHARS = 1000; // API_MAX_QUESTION_CHARS in server/utils/config.py

type Props = {
  value: string;
  onChange: (value: string) => void;
  onSubmit: () => void;
  onStop: () => void;
  onNewConversation: () => void;
  working: boolean;
  hasTurns: boolean;
  filters: FilterChoice;
};

function filterSummary(f: FilterChoice): string | null {
  const parts = [
    f.tickers.join(", "),
    f.forms.join(", "),
    f.fiscal_years.map((y) => `FY${y}`).join(", "),
    f.fiscal_periods.join(", "),
  ].filter(Boolean);
  return parts.length ? parts.join(" · ") : null;
}

export function Composer({ value, onChange, onSubmit, onStop, onNewConversation, working, hasTurns, filters }: Props) {
  const tooLong = value.length > MAX_CHARS;
  const summary = filterSummary(filters);
  return (
    <form
      className="composer"
      onSubmit={(e) => {
        e.preventDefault();
        if (!tooLong) onSubmit();
      }}
    >
      <div className="composer-meta">
        <span className="muted">{summary ? <>Searching only: {summary}</> : "Searching every filing"}</span>
        {hasTurns && (
          <button type="button" className="link" onClick={onNewConversation}>
            New conversation
          </button>
        )}
      </div>
      <div className="composer-box">
        <textarea
          value={value}
          rows={2}
          placeholder="Ask about revenue, segments, risks, buybacks…"
          aria-label="Your question"
          onChange={(e) => onChange(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              if (!working && !tooLong) onSubmit();
            }
          }}
        />
        {working ? (
          <button type="button" className="button secondary" onClick={onStop}>
            Stop
          </button>
        ) : (
          <button type="submit" className="button" disabled={!value.trim() || tooLong}>
            Ask
          </button>
        )}
      </div>
      {value.length > MAX_CHARS * 0.8 && (
        <div className={tooLong ? "count over" : "count"}>
          {value.length} / {MAX_CHARS}
        </div>
      )}
    </form>
  );
}
