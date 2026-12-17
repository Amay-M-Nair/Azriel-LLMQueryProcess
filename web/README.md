# web/

The React + TypeScript (Vite) frontend, Phase 9 of [ROADMAP.md](../ROADMAP.md) (9.1–9.3; see NEO.md, D14).
It reads the newline-delimited event stream served by the FastAPI app in `server/`.

## Run it locally

Needs Node.js 26 LTS.

1. Start the API from `server/`:

   ```powershell
   uvicorn api.app:app --port 8000
   ```

2. Start the page from `web/`:

   ```powershell
   npm install
   ```

   ```powershell
   npm run dev
   ```

3. Open http://localhost:5173. The dev server passes `/api/...` to the API on port 8000.
   To use another address, set `API_PROXY_TARGET`.

## Build

```powershell
npm run build
```

This type-checks the code, then writes static files to `dist/`. A deployed build is pointed
at the API with `VITE_API_URL` (for example `https://api.example.com`), and that page's
origin must be in the API's `ALLOWED_ORIGINS`.

## Test

```powershell
npm test
```

## Layout

| File | What it does |
|---|---|
| `src/api.ts` | Event types (kept in step with `server/api/events.py`), the NDJSON reader, `apply` (events → turn), requests |
| `src/citations.ts` | `[n]` / `【n】` markers, table chunks as rows |
| `src/samples.ts` | One sample question per golden-set type |
| `src/components/TurnView.tsx` | A question and its answer, citations, passages |
| `src/components/Badge.tsx` | The verdict badge (Cited / Declined now; Phase 7's verdict when it exists) |
| `src/components/SourceCard.tsx` | A passage or table |
| `src/components/TracePanel.tsx` | Intent, route, rewrites, chunks, tokens, $, timings |
| `src/components/FilterPanel.tsx` | Company / form / year / quarter filter from `GET /filings` |
