import { useMemo } from "react";
import { NO_FILTER, type Filing, type FilterChoice } from "../api";

export type FilingsState = Filing[] | "loading" | "failed";

type Props = {
  filings: FilingsState;
  filters: FilterChoice;
  onChange: (filters: FilterChoice) => void;
  onRetry: () => void;
};

function matches(f: Filing, c: FilterChoice): boolean {
  return (
    (!c.tickers.length || c.tickers.includes(f.ticker)) &&
    (!c.forms.length || c.forms.includes(f.form)) &&
    (!c.fiscal_years.length || c.fiscal_years.includes(f.fiscal_year)) &&
    (!c.fiscal_periods.length || c.fiscal_periods.includes(f.fiscal_period))
  );
}

export function FilterPanel({ filings, filters, onChange, onRetry }: Props) {
  const all = useMemo(() => (Array.isArray(filings) ? filings : []), [filings]);
  const companies = useMemo(() => new Map(all.map((f) => [f.ticker, f.company])), [all]);
  const years = useMemo(() => [...new Set(all.map((f) => f.fiscal_year))].sort((a, b) => b - a), [all]);

  if (filings === "loading") {
    return (
      <section className="panel">
        <h3>Filings</h3>
        <p className="muted">Loading the filings…</p>
      </section>
    );
  }
  if (filings === "failed") {
    return (
      <section className="panel">
        <h3>Filings</h3>
        <p className="notice">The list of filings could not be loaded, so the filter is unavailable.</p>
        <button type="button" className="link" onClick={onRetry}>
          Try again
        </button>
      </section>
    );
  }

  const count = all.filter((f) => matches(f, filters)).length;
  const any = Object.values(filters).some((chosen) => chosen.length > 0);
  return (
    <section className="panel">
      <div className="panel-head">
        <h3>Filings</h3>
        {any && (
          <button type="button" className="link" onClick={() => onChange(NO_FILTER)}>
            Clear
          </button>
        )}
      </div>
      <p className="muted small">
        {any ? `${count} of ${all.length} filings match` : `${all.length} filings, all searched`}
        {any && count === 0 && " — nothing to search"}
      </p>
      <Chips label="Company" options={[...companies.keys()].sort()} title={(t) => companies.get(t)}
        chosen={filters.tickers} onChange={(tickers) => onChange({ ...filters, tickers })} />
      <Chips label="Form" options={["10-K", "10-Q"]} title={(f) => (f === "10-K" ? "Annual report" : "Quarterly report")}
        chosen={filters.forms} onChange={(forms) => onChange({ ...filters, forms })} />
      <Chips label="Fiscal year" options={years}
        chosen={filters.fiscal_years} onChange={(fiscal_years) => onChange({ ...filters, fiscal_years })} />
      <Chips label="Quarter" options={["FY", "Q1", "Q2", "Q3"]} title={(p) => (p === "FY" ? "The whole year (10-K)" : undefined)}
        chosen={filters.fiscal_periods} onChange={(fiscal_periods) => onChange({ ...filters, fiscal_periods })} />
    </section>
  );
}

type ChipsProps<T> = {
  label: string;
  options: T[];
  chosen: T[];
  onChange: (chosen: T[]) => void;
  title?: (option: T) => string | undefined;
};

function Chips<T extends string | number>({ label, options, chosen, onChange, title }: ChipsProps<T>) {
  return (
    <fieldset className="chip-group">
      <legend>{label}</legend>
      <div className="chips">
        {options.map((option) => {
          const on = chosen.includes(option);
          return (
            <button key={option} type="button" className={on ? "chip on" : "chip"} aria-pressed={on} title={title?.(option)}
              onClick={() => onChange(on ? chosen.filter((v) => v !== option) : [...chosen, option])}>
              {option}
            </button>
          );
        })}
      </div>
    </fieldset>
  );
}
