import { useMemo, type ReactNode } from "react";
import type { Filing, FilterChoice } from "../api";

type FilingsState = { status: "loading" } | { status: "ready"; filings: Filing[] } | { status: "failed"; message: string };

type Props = {
  filings: FilingsState;
  filters: FilterChoice;
  onChange: (filters: FilterChoice) => void;
  onRetry: () => void;
};

const PERIOD_ORDER = ["FY", "Q1", "Q2", "Q3", "Q4"];

function toggle<T>(list: T[], value: T): T[] {
  return list.includes(value) ? list.filter((v) => v !== value) : [...list, value];
}

export function matches(f: Filing, c: FilterChoice): boolean {
  return (
    (!c.tickers.length || c.tickers.includes(f.ticker)) &&
    (!c.forms.length || c.forms.includes(f.form)) &&
    (!c.fiscal_years.length || c.fiscal_years.includes(f.fiscal_year)) &&
    (!c.fiscal_periods.length || c.fiscal_periods.includes(f.fiscal_period))
  );
}

export function FilterPanel({ filings, filters, onChange, onRetry }: Props) {
  const options = useMemo(() => {
    if (filings.status !== "ready") return null;
    const companies = new Map<string, string>();
    const forms = new Set<string>();
    const years = new Set<number>();
    const periods = new Set<string>();
    for (const f of filings.filings) {
      companies.set(f.ticker, f.company);
      forms.add(f.form);
      years.add(f.fiscal_year);
      periods.add(f.fiscal_period);
    }
    return {
      companies: [...companies].sort(([a], [b]) => a.localeCompare(b)),
      forms: [...forms].sort(),
      years: [...years].sort((a, b) => b - a),
      periods: [...periods].sort((a, b) => PERIOD_ORDER.indexOf(a) - PERIOD_ORDER.indexOf(b)),
    };
  }, [filings]);

  if (filings.status === "loading") {
    return (
      <section className="panel">
        <h3>Filings</h3>
        <p className="muted">Loading the filings…</p>
      </section>
    );
  }
  if (filings.status === "failed" || !options) {
    return (
      <section className="panel">
        <h3>Filings</h3>
        <p className="notice">
          The API isn't answering, so the filter is unavailable. Start it from <code>server/</code> with{" "}
          <code>uvicorn api.app:app --port 8000</code>.
        </p>
        <button type="button" className="link" onClick={onRetry}>
          Try again
        </button>
      </section>
    );
  }

  const all = filings.status === "ready" ? filings.filings : [];
  const count = all.filter((f) => matches(f, filters)).length;
  const any = filters.tickers.length + filters.forms.length + filters.fiscal_years.length + filters.fiscal_periods.length > 0;

  return (
    <section className="panel">
      <div className="panel-head">
        <h3>Filings</h3>
        {any && (
          <button type="button" className="link" onClick={() => onChange({ tickers: [], forms: [], fiscal_years: [], fiscal_periods: [] })}>
            Clear
          </button>
        )}
      </div>
      <p className="muted small">
        {any ? `${count} of ${all.length} filings match` : `${all.length} filings, all searched`}
        {any && count === 0 && " — nothing to search"}
      </p>

      <ChipGroup label="Company">
        {options.companies.map(([ticker, company]) => (
          <Chip key={ticker} on={filters.tickers.includes(ticker)} title={company}
            onClick={() => onChange({ ...filters, tickers: toggle(filters.tickers, ticker) })}>
            {ticker}
          </Chip>
        ))}
      </ChipGroup>
      <ChipGroup label="Form">
        {options.forms.map((form) => (
          <Chip key={form} on={filters.forms.includes(form)} title={form === "10-K" ? "Annual report" : "Quarterly report"}
            onClick={() => onChange({ ...filters, forms: toggle(filters.forms, form) })}>
            {form}
          </Chip>
        ))}
      </ChipGroup>
      <ChipGroup label="Fiscal year">
        {options.years.map((year) => (
          <Chip key={year} on={filters.fiscal_years.includes(year)}
            onClick={() => onChange({ ...filters, fiscal_years: toggle(filters.fiscal_years, year) })}>
            {year}
          </Chip>
        ))}
      </ChipGroup>
      <ChipGroup label="Quarter">
        {options.periods.map((period) => (
          <Chip key={period} on={filters.fiscal_periods.includes(period)} title={period === "FY" ? "The whole year (10-K)" : undefined}
            onClick={() => onChange({ ...filters, fiscal_periods: toggle(filters.fiscal_periods, period) })}>
            {period}
          </Chip>
        ))}
      </ChipGroup>
    </section>
  );
}

function ChipGroup({ label, children }: { label: string; children: ReactNode }) {
  return (
    <fieldset className="chip-group">
      <legend>{label}</legend>
      <div className="chips">{children}</div>
    </fieldset>
  );
}

function Chip({ on, title, onClick, children }: { on: boolean; title?: string; onClick: () => void; children: ReactNode }) {
  return (
    <button type="button" className={on ? "chip on" : "chip"} aria-pressed={on} title={title} onClick={onClick}>
      {children}
    </button>
  );
}
