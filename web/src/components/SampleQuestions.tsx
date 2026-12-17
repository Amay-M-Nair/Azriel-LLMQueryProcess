import { SAMPLES } from "../samples";

type Props = { disabled: boolean; hasHistory: boolean; onPick: (question: string) => void };

export function SampleQuestions({ disabled, hasHistory, onPick }: Props) {
  return (
    <section className="panel">
      <h3>Sample questions</h3>
      <ul className="samples">
        {SAMPLES.map((s) => {
          const off = disabled || (s.needsHistory && !hasHistory);
          return (
            <li key={s.type}>
              <button
                type="button"
                className="sample"
                disabled={off}
                title={s.needsHistory && !hasHistory ? "Ask another question first: this one follows it up." : s.question}
                onClick={() => onPick(s.question)}
              >
                <span className="sample-type">{s.label}</span>
                <span className="sample-q">{s.question}</span>
              </button>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
