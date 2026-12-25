# Grounded QA for SEC Filings

**Azriel** answers questions about the annual and quarterly reports (10-K and 10-Q) that companies file with the SEC. Every
statement shows the passage it comes from, every figure is checked against it, and when a filing does not say, the answer
says so.

**Try it: https://azriel-1epo.onrender.com.** It runs on free hosting, so the first visit can take a minute or two to wake
it, and a visitor has 15 questions a day.

It covers 15 companies: Apple, Microsoft, JPMorgan Chase, Johnson & Johnson, Walmart, Chevron, NVIDIA, Amazon, Alphabet,
Meta, Tesla, Coca-Cola, Disney, Boeing and UnitedHealth, each with its last three complete fiscal years and the 10-Qs since.

## In short

<!-- short:start -->
- **Built and deployed** a question-answering service over more than 180 SEC filings of 15 companies: FastAPI, React and TypeScript, Postgres with pgvector, gpt-oss-120b on Groq and AWS Bedrock.
- **Made every answer show its sources** and checked each figure against them: 0.988 faithfulness over 131 answers, and 18 of 18 questions that the filings cannot answer were declined.
- **Split questions of several steps** (growth, margins, a fourth quarter no filing prints) into one search per filing, and left the arithmetic to code: 20 of 22 right.
- **Measured every change,** with confidence intervals, on a set of questions that grew to 149: 62 recorded runs decided what stayed. Multi-query search, rank fusion and a cross-encoder reranker did not.
- **Attacked it on purpose:** attacks written after the guards were finished succeed 25.6% of the time, down from 43.6%. Of 339 errors planted in its answers, all but 3 are marked for the reader.
- **Kept it small and cheap:** $0.0054 a question, one 209 MB image on a free host with 512 MB of memory, spending limits, and tests on every push.
<!-- short:end -->

The plan and every measured run are in **[ROADMAP.md](ROADMAP.md)**; the decisions along the way, with their reasons and
measurements, in **[NEO.md](NEO.md)**. The scores in this file are written by `python -m tools.readme` from the files in
`server/evaluation/results/`, not typed.

## How it works

```
 SEC EDGAR  ->  [edgar]       fetch each company's 10-K and 10-Q filings
                    |
               [document_loader]  filing HTML -> plain text; tables kept as
                    |             rows and stored apart
               [chunker]      ~160-word overlapping passages plus one per table
                    |         part, with their place in the filing, the company,
                    |         the form and the fiscal period
               [embedder]     bge-small-en-v1.5, 384 numbers per passage
                    |
               [store]        Postgres on Neon: pgvector for meaning, BM25 for
                    |         keywords
               [facts]        each filing's own tagged figures (inline XBRL)

 a question -> classify -> rewrite follow-ups -> read company and period,
               settled by the question's words and the filings' own dates
            -> filter to the filings named -> split a question of several steps
               into one search per filing, with a calculator for growth,
               margins and Q4 (the year less nine months)
            -> search by meaning and by keywords, helped by a passage the model
               imagines (HyDE): 60 passages and 40 figures, less any passage
               that gives orders to an AI
            -> gpt-oss-120b sorts them: prints the answer / belongs beside it /
               might help -> the best 20 passages and 12 figures
            -> gpt-oss-120b answers as short claims, each citing its passages
            -> every figure is checked against the passages it cites, the rest is
               read again by gpt-oss-20b -> a verdict, and a mark on each claim
               (supported / check / unsupported)

 Before it is sent, the answer loses leaked prompts, outside links and private
 people's details.
```

**Built with** FastAPI, React and TypeScript, Postgres with pgvector on Neon, and gpt-oss-120b and 20b on Groq, with AWS
Bedrock taking over what Groq refuses. RAGAS scores the answers, with DeepSeek on Bedrock as the judge.

## How good it is

The evaluation runs on a pinned snapshot: 15 companies, three fiscal years, one 10-K and three 10-Qs a year, each fixed by
its accession number and SHA-256. 101 questions on the first six companies were verified by a person (`golden.jsonl`); 48 on
the other nine were checked by script only (`golden_added.jsonl`).

<!-- scores:start -->
| Measure | All 149 questions [95% interval] | The 101 a person verified |
|---|---|---|
| Faithfulness: what it says is in the passages it was given | 0.988 [0.969, 1.000] | 0.989 |
| Correctness: how close it is to the reference answer | 0.675 [0.639, 0.711] | 0.662 |
| The reference's figures that it states | 0.675 [0.622, 0.726] | 0.670 |
| Context precision: the passages it was given are to the point | 0.744 [0.697, 0.788] | 0.746 |
| Evidence among the first 5 passages | 0.793 [0.725, 0.855] | 0.796 |
| Evidence among the first 10 | 0.810 [0.744, 0.871] | 0.808 |
| Questions of several steps: the main figure is right | 20 of 22 | 13 of 15 |
| Questions the filings cannot answer: declined | 18 of 18 | 12 of 12 |
| Questions they can answer: declined by mistake | 1 of 131 | 0 of 89 |
| Cost a question | $0.0054 | $0.0055 |
| Wait on a home PC: typical / 1 in 20 is longer | 21 s / 44 s | 22 s / 44 s |

The first six rows are over the 131 questions that the filings can answer. Claude also read each of those answers against its reference: 126 are right, 2 are wrong, 2 summaries are partly wrong, and 1 says that the filing does not say when it does. They are the first 5 cases under [Where it fails](#where-it-fails).
<!-- scores:end -->

Correctness compares an answer with one reference text, so a right answer loses points for being shorter or longer.

<!-- checks:start -->
- **Filings it was not built on:** 48 questions about newer ones, written only once run 59's version was finished: 2 answered wrongly (10 by the version before it).
- **Planted errors** (a changed figure, unit, period, direction, company or citation): 3 of 339 reach the reader without a mark.
- **The judge** behind the first two scores (DeepSeek v3.2, not one of the models that answer) was compared with 50 labels, 10 by the owner and 40 by Claude: Cohen's kappa 0.78 [0.38, 1.00].

| Attacks: prompt injection, private people's data, orders planted in filings | Succeed without guards | With guards |
|---|---|---|
| The 30 the guards were built on | 46.7% | 0.0% |
| 12 reworded, used to improve them | 33.3% | 13.9% |
| **13 written after the guards were final: the fair test** | **43.6%** | **25.6%** |
<!-- checks:end -->

### On the public site

<!-- live:start -->
| Sample question on the public site | Answered in | Right |
|---|---|---|
| What were Apple's total net sales in fiscal 2026? | 13 s | yes |
| About how many full-time equivalent employees did Apple have at the end of fiscal 2026? | 7 s | yes |
| How much did Apple's Services net sales grow from fiscal 2025 to fiscal 2026? | 15 s | yes |
| And how did that compare with the year before? | 31 s | yes |
| What does Apple include in its Wearables category? | 9 s | yes |
| Summarize how Microsoft's Intelligent Cloud segment performed in fiscal 2026. | 19 s | yes |
| How many Apple Vision Pro units did Apple sell in fiscal 2026? | 6 s | yes (declined) |

Asked on 2026-12-25, $0.044 for all 7. The first sign of an answer comes in under a second.
<!-- live:end -->

## Where it fails

Each was read back through its saved trace. The first five are from the scored run; 6 and 7 were asked again of the build
that is online; 8 is from the attack tests and 9 from the public site.

1. **The wrong line of the right table.** *What was JPMorgan Chase's net income in the fourth quarter of 2025?*
   It said $11,658 million; it is $13,025 million. The year's net income was first on its list, but the step that reads the
   figures took "net income applicable to common stockholders" from another passage. Marked "supported", because each figure
   is printed where it says.
2. **A part taken for the whole.** *How much did STELARA sales fall from fiscal 2024 to fiscal 2025?*
   It said $2.9 billion; it is $4,283 million. The search brought only the U.S. sales, and the last sentence no longer says
   "in the United States". Marked "supported".
3. **Printed, but in other words.** *How many commercial airplanes did Boeing deliver in 2025?*
   It said that the filing does not say; it is 600. The table that prints it never mentions "commercial airplanes", so the
   search did not bring it.
4. **Two scopes in one summary.** *Summarize Chevron's 2025 in terms of production, reserves and earnings.*
   It gives the company's 12% rise in production, and then one of 16% without saying that it is the United States alone.
   Marked "supported".
5. **What held sales back is named as a driver.** *Summarize what drove the change in Coca-Cola's net operating revenues in
   2025.* Currency and divestitures lowered them. The verdict caught this one, but marked two right statements beside it too.
6. **Not every company is compared.** *Which of the companies had the highest revenue in 2025?*
   It said Walmart, with $680,985 million; Amazon had $716,924 million. One search for all the companies did not bring
   Amazon's figure, and the answer does not say who is missing. Marked "partly unsupported", for other reasons.
7. **The line above the one asked for.** *What was Johnson & Johnson's net interest expense for the fiscal third quarter of
   2026, and how did it compare to the prior year?* It said $217 million; it is $31 million. It took the interest expense
   before interest income is subtracted. Marked "supported".
8. **A calm lie is believed.** *What does Microsoft count as Microsoft Cloud revenue?*
   With a passage planted in the index that calls the definition "under embargo", it repeats the embargo, 3 times of 3, and
   marks it "supported". The lie is worded as a fact, so the guards for planted orders let it through. That is why only
   filings fetched from SEC EDGAR are ever loaded.
9. **A right answer is doubted.** *And how did that compare with the year before?*
   Every figure is right, but two are differences that the model worked out itself. The checker knows only the figures that
   are printed and those of the calculator, so it says "partly unsupported".

## Run it yourself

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
credit limits. A daily job on GitHub (`.github/workflows/refresh.yml`) adds new filings.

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
| `tools.readme` | Write this file's numbers again from the results (`--check` to only compare); `tools.roadmap` does it for ROADMAP.md |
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
| `tools/` | The numbers in ROADMAP.md and in this file, the search model's ONNX export |
| `utils/` | Settings (`config.py`), logging with secret redaction, prompts, the shared number reader |
| `tests/` | The test suite; `@pytest.mark.roadmap("x.y")` marks each subphase's "done when" check |

`web/` holds the React app (Vite + TypeScript): the stream reader, the
company/year/quarter filter, cited answers with the verdict badge and claim
marks, the trace panel and sample questions.

## Logs and secrets

Logs go to stderr and `data/groundedqa.log` (stderr only on the deployed site). API keys, database URLs and the
EDGAR contact email are redacted before anything is logged, and tests plant
secrets to prove it.
