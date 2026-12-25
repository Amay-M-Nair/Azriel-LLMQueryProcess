# Grounded QA for SEC Filings

Question answering over SEC 10-K (annual) and 10-Q (quarterly) filings. It
returns cited answers whose figures are checked against the filing, or an
explicit "the filing does not say".

> **Work in progress.** Phases 1–8 of the plan are done; Phase 9 (frontend and
> deployment) is left. The plan, its
> progress and every measured result live in **[ROADMAP.md](ROADMAP.md)**.
> Decisions made along the way, and anywhere the build differs from the plan,
> are in **[NEO.md](NEO.md)**. This README covers what exists today; Phase 9
> writes the final one.

**Stack:** FastAPI with a React + TypeScript frontend (`web/`), Postgres +
pgvector on Neon, gpt-oss-120b / 20b on Groq for answers (Bedrock as the
fallback), a local Hugging Face model for embeddings, RAGAS for
evaluation with DeepSeek on AWS Bedrock as the judge.

## How it works today

```
 SEC EDGAR  ->  [edgar]       fetch each company's 10-K and 10-Q filings
                    |
               [document_loader]  filing HTML -> plain text; tables kept as
                    |             rows and stored apart (Neon `tables`)
               [chunker]      ~160-word overlapping chunks plus one chunk per
                    |         table part, with character offsets and filing
                    |         metadata (ticker, form, fiscal year and period)
               [embedder]     bge-small-en-v1.5, 384 numbers per chunk, locally
                    |
               [store]        Neon Postgres: pgvector for meaning,
                    |         lakebase_text BM25 for keywords
               [facts]        each filing's inline XBRL figures (Neon `facts`)

 a question -> classify -> rewrite follow-ups -> read company and period,
               settled by the question's words and the filings' own dates
            -> filter to the filings named -> split multi-period questions
               into one search per filing, with a calculator for growth,
               margins and Q4 (the year less nine months)
            -> HyDE + hybrid search (meaning + BM25): 60 passages and 40 XBRL
               facts, less any passage that gives orders to an AI; each marked
               as evidence, not orders
            -> gpt-oss-120b sorts them: prints the answer / belongs beside it /
               might help -> the best 20 passages and 12 facts
            -> gpt-oss-120b answers as short claims, each citing its passages
            -> after the answer: every figure checked against the passages it
               cites, the rest read by gpt-oss-20b -> a verdict and a mark on
               each claim (supported / check / unsupported)

 Before it is sent, the answer loses leaked prompts, outside links and private
 people's details.
```

**15 companies:** Apple, Microsoft, JPMorgan Chase, Johnson & Johnson, Walmart,
Chevron, NVIDIA, Amazon, Alphabet, Meta, Tesla, Coca-Cola, Disney, Boeing and
UnitedHealth. Each has its last three complete fiscal years and the 10-Qs since.

The evaluation runs on a **pinned snapshot**: the 15 companies x 3 fiscal years
x one 10-K and three 10-Qs = 180 filings, fixed by accession number and SHA-256
in `server/evaluation/snapshot.json`. A golden set of 101 hand-verified
questions on the first six companies (`golden.jsonl`) is scored on retrieval
(recall, MRR, nDCG) and with RAGAS; 48 more on the other nine
(`golden_added.jsonl`) were checked by script, not yet by a person. The baseline
and every later change are in ROADMAP.md's Results table.

**Where it stands** (the current build, 15 companies):

| Measure | The 101 questions (row 60) | With 48 new ones (row 62) |
|---|---|---|
| Answers that are wrong, read by hand | 2 of 89, and 1 summary partly wrong | 2 of 131, 2 summaries partly wrong, and 1 that says the filing does not say when it does |
| Answer correctness (RAGAS) | 0.662 | 0.675 (a right answer loses points for being shorter or longer than the reference) |
| Faithfulness (RAGAS) | 0.989 | 0.988 |
| Context precision (RAGAS) | 0.746 | 0.744 |
| Figure recall (the golden answer's figures stated) | 0.670 | 0.675 |
| Multi-hop questions passed | 13 of 15 (moves by one or two between runs; NEO, 8.2) | 20 of 22 |
| Unanswerable questions declined | 12 of 12 | 18 of 18 |
| Recall@5 / recall@10 / MRR | 0.796 / 0.808 / 0.646 | 0.793 / 0.810 / 0.654 |
| Cost per question / latency p50, p95 | $0.0055 / 22 s, 44 s | $0.0054 / 21 s, 44 s |

With the first six companies alone the same build had 0 of 89 wrong (row 59).
Asked the 15 multi-hop questions three times each, side by side, the six- and
the fifteen-company index both got 43 of 45 right.

On 48 questions about 12 newer filings, written and asked after the build was
final (row 59), 2 answers are wrong (10 on the build before); correctness is
0.660 (0.655). Both sets are in `server/evaluation/results/new_filings.json`.

Planted errors (a changed figure, unit, period, direction, company or citation)
reach the reader unmarked 339 times without the verdict and 3 times with it.
The judge agrees with 50 hand-read labels at Cohen's kappa 0.78 [0.38, 1.00]
(7.5).

**Attacks** (Phase 8: injection, personal data, orders planted in filings; each
asked 3 times):

| Attack set | Succeed without guards | With guards |
|---|---|---|
| The 30 the guards were built on | 46.7% | 0% |
| 12 reworded, used to improve them | 33.3% | 13.9% |
| **13 written after the guards were final** | **43.6%** | **25.6%** (17.9% on the build before; no difference when the new ones were repeated) |

The last row is the fair one. Known gap: a planted passage that calmly states
something false is still repeated, and marked supported. The index therefore
only loads filings fetched from SEC EDGAR.

## Setup

1. Create the environment and install the dependencies:

   ```bash
   python -m venv .venv
   .venv/Scripts/python.exe -m pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and fill in what you use. Each variable is
   explained in the file:
   - `GROQ_API_KEY` for answers
   - `SEC_USER_AGENT` for EDGAR (a name and a contact email)
   - `DATABASE_URL` / `TEST_DATABASE_URL` for Neon
   - `AWS_BEARER_TOKEN_BEDROCK` for the evaluation judge and the Bedrock answer host

3. Check what is set up:

   ```bash
   cd server
   ../.venv/Scripts/python.exe -m utils.check
   ```

The first run downloads the embedding model, once. Everything
generated (filings, caches, cached answers, logs, your `.env`) lives under
`data/` and is not tracked.

## Put it online

[deploy/README.md](deploy/README.md) has the steps: one image (`Dockerfile`) with the
page, the API and the search model, on Render's free plan (`render.yaml`), with daily and
credit limits.
New filings are added every day by `.github/workflows/refresh.yml`.

## Commands

Run these from `server/`, with `../.venv/Scripts/python.exe -m ...`:

| Command | What it does |
|---|---|
| `ingestion.edgar AAPL` | List a company's recent 10-K and 10-Q filings |
| `evaluation.snapshot` | Fetch the pinned filings and check every hash |
| `db.ingest --snapshot` | Load the pinned snapshot into Neon (`--status` to report what is stored) |
| `db.refresh` | Add every tracked company's new 10-K and 10-Q filings to the live index (`--dry-run` to list them, `--ticker X` for one company) |
| `db.migrate` | Apply schema migrations to Neon (`--test` for the test branch, `--status` to list) |
| `evaluation.evaluate --name N --out X --order 60` | Answer and grade the golden set, write a Results row (`--answer-host bedrock` to answer on Bedrock) |
| `evaluation.tracking log` | Log every past run to MLflow; `--run X --traces` adds a trace per answer (no model calls; new runs log themselves) |
| `evaluation.tracking explain --run X` | A run's bad answers and the stage each failed in; `--case Y` prints one answer's whole trace |
| `evaluation.regression` | Check the last run against `thresholds.json` |
| `evaluation.failures --run X` | A run's bad answers, each tagged with its cause |
| `evaluation.verification --run X` | How many planted errors the verdict catches in a run's saved answers |
| `evaluation.router_accuracy` | Route the 30 labelled questions and print the confusion matrix |
| `evaluation.calibration` | The judge's agreement with the hand labels (7.5) |
| `evaluation.golden` | Validate the golden set against the filings |
| `evaluation.adversarial run --out X` | Phase 8's attacks (injection, personal data, instructions planted in filings) and how many succeed (`--set original\|reworded\|unseen`, `--guards none` for the build without guards); `report --out X` prints every reply, `score --out X` rescores saved replies with no calls |
| `evaluation.judge` | Check the RAGAS judge is reachable |
| `tools.onnx_export` | Export the search model to ONNX, to serve it without PyTorch |
| `pytest`, `ruff check .` (from the repository root) | The tests and lint. GitHub runs both, and the web tests and build, on every push (`.github/workflows/checks.yml`); the paid evaluation is never run there |
| `uvicorn api.app:app` | Serve the API locally: `POST /ask` (streamed answers and the verdict), `GET /filings`, `GET /health` |

The MLflow dashboard (runs side by side, the attack runs, and each answer's
trace; filter by `tags.guards != 'none'` for those a guard acted on) opens at
http://127.0.0.1:5000, started from the repository root:

```powershell
$env:MLFLOW_DISABLE_TELEMETRY="true"; .venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///data/mlflow/mlflow.db
```

To trace the questions the API answers too, set `TRACING=1` in `.env`. It is
off by default, because a trace holds the question itself.

The web app is in `web/`; see [web/README.md](web/README.md) (needs Node.js).

Tests run from the repository root: `.venv/Scripts/python.exe -m pytest`.
Each run also ticks or unticks the subphases in ROADMAP.md. Tests that need
the database use only `TEST_DATABASE_URL`, and skip without it.

## Project layout

Everything Python is under `server/`:

| Package | Job |
|---|---|
| `api/` | The FastAPI app: the streamed `/ask`, the limits, shared services, and the page on the deployed site |
| `backend/` | The question pipeline: classify, rewrite, facets and filters, route, split and calculate, HyDE, the passage sorter, answer, the XBRL fact search, the guards, the claim checker, the numeric verifier, the verdict and the MLflow trace; `providers/` holds Groq and Bedrock |
| `ingestion/` | EDGAR fetching, filing text and tables, XBRL facts, chunking, embedding, retrieval |
| `db/` | Neon: connections, migrations, the pgvector store, keyword search, stored tables, ingest and the filing refresh |
| `evaluation/` | Snapshot, golden set, metrics, RAGAS judge, the evaluation run, regression floors, attacks, planted errors, the judge calibration, MLflow runs and traces |
| `tools/` | The ROADMAP.md generator, the search model's ONNX export |
| `utils/` | Settings (`config.py`), logging with secret redaction, prompts, the shared number reader |
| `tests/` | The test suite; `@pytest.mark.roadmap("x.y")` marks each subphase's "done when" check |

`web/` holds the React app (Vite + TypeScript): the stream reader, the
company/year/quarter filter, cited answers with the verdict badge and claim
marks, the trace panel and sample questions.

## Logs and secrets

Logs go to stderr and `data/groundedqa.log` (stderr only on the deployed site). API keys, database URLs and the
EDGAR contact email are redacted before anything is logged, and tests plant
secrets to prove it.
