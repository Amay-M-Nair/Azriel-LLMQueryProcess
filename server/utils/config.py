"""Every tunable number in the project, in one place."""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent   # server/
REPO_ROOT = PROJECT_ROOT.parent                          # holds .env and data/

load_dotenv(REPO_ROOT / ".env")  # API keys land in the environment

DATA_DIR = REPO_ROOT / "data"

# --- Retrieval (runs locally, costs nothing) -------------------------------
MINILM = "sentence-transformers/all-MiniLM-L6-v2"   # the model until 4.6, 256 tokens
BGE_SMALL = "BAAI/bge-small-en-v1.5"                 # 512 tokens, CLS-pooled
# The search model. Changing it means re-embedding Neon's vectors (python -m db.ingest --reembed).
EMBED_MODEL = BGE_SMALL
EMBED_DIM = 384  # output size of both models above

# Must stay under what the embedding model reads in one go (MiniLM 256 tokens, bge-small 512):
# words past that are never seen by the search.
CHUNK_WORDS = 160
CHUNK_OVERLAP_WORDS = 40   # overlap so a sentence split across chunks isn't lost
TOP_K = 20                 # how many chunks to hand the model

# A wide pool and a sorter (NEO; backend/sorter.py): search returns SORT_POOL passages, the "sort" stage sorts them by
# what they give the answer, and the best TOP_K go to the answer model in that order. 0 turns it off.
# It is shown a wide choice of XBRL facts too: FACT_POOL for a question, FACT_STEP_POOL for each step of a split one,
# of which FACT_K and FACT_STEP_K (below) are kept.
SORT_POOL = 60
FACT_POOL = 40
FACT_STEP_POOL = 20

# Cross-encoder reranker (5.1), when the sorter is off: search returns RERANK_CANDIDATES chunks, the reranker keeps
# the best TOP_K. The name is the ONNX export under data/models/; None searches without it.
RERANKER: str | None = "reranker-mxbai"
RERANK_CANDIDATES = 20
RERANK_HEADER = True       # each passage is read with its filing's header line
RERANKER_THREADS = 2       # as on a 2-vCPU instance (D12)

# Multi-query (5.2): the cheap model writes more search queries, fused with RRF. Off until measured.
MULTI_QUERY = False
MULTI_QUERY_COUNT = 3

# XBRL facts (NEO P6, built with 7.3): the exact figures of the filings a question names, given to the answer as
# excerpts beside the passages. FACT_K for a question, FACT_STEP_K for each step of a split question (6.1);
# FACT_CANDIDATES is how many the database's text search returns for scoring.
FACTS = True
FACT_K = 12
FACT_STEP_K = 6
FACT_CANDIDATES = 400

# The verdict (7.4): once the answer is sent, the numeric verifier (7.3) and the claim checker (7.2) read it,
# and a `verdict` event says supported, partly unsupported, declined or unchecked, with a mark on each claim.
VERDICT = True

# HyDE (5.3): the cheap model writes the passage a filing would answer with; searched beside the question.
HYDE = True

# What the reranker reads when the search runs more than once: "rrf" the fused top
# RERANK_CANDIDATES, or "union" every chunk in any list.
EXPANSION_POOL = "union"

# The split route (6.1, backend/decompose.py): quarter, comparison and summary questions are
# split into at most DECOMPOSE_MAX_STEPS sub-questions, each searched in its own filing.
DECOMPOSE = True
DECOMPOSE_MAX_STEPS = 4
DECOMPOSE_SUMMARIES = True     # summaries split too, one sub-question per part

# Cosine similarity below this counts as "not related", so the model is not handed noise.
# On the search model's scale: 0.12 for MiniLM, 0.46 for bge-small (NEO, 4.6).
MIN_SIMILARITY = 0.46
MINILM_MIN_SIMILARITY = 0.12   # MiniLM's floor, for the rows measured with it

# A chunk whose keyword score reaches this fraction of the best one survives MIN_SIMILARITY
# on that evidence alone. Lower it to rescue more, raise it towards 1.0 for exact hits only.
KEYWORD_RESCUE = 0.6

# How the meaning and keyword halves of hybrid search combine (4.5):
#   "rrf"    reciprocal rank fusion, 1/(RRF_K + rank) per list: only order counts.
#   "blend"  weighted blend of 0-1 scaled scores, KEYWORD_WEIGHT keyword to the rest meaning.
HYBRID_FUSION = "blend"
RRF_K = 60                 # the usual default (Cormack et al., 2009)
KEYWORD_WEIGHT = 0.35      # the blend's weight on BM25: 0.0 pure meaning, 1.0 pure keyword

# Which engine scores the keyword half (NEO D4):
#   "lakebase"  Neon's lakebase_text BM25 inside Postgres: no server memory, no startup build.
#   "bm25"      our CompactBM25 in memory (~23 MB), the fallback.
KEYWORD_ENGINE = "lakebase"

# Which kinds of chunk search reads (4.2). "table" chunks stay out until a run adopts them.
SEARCH_KINDS = ("text",)

# Search only the filings the question asks about (4.3, backend/filters.py).
FACET_FILTERS = True

# A period a question gives by its date ("the three months ended September 30, 2026") is the filing whose own period
# ends then, whatever fiscal quarter the model called it (backend/filters.py `dated`); a year with no quarter is its
# 10-K (`whole_years`); no date at all is the newest 10-K and the 10-Qs since (`_now`); and the split route's planner is
# told when the periods it plans for ended (`calendar`). It all comes from the filings, so a new company needs no rule.
DATED_PERIODS = True

# Decline, before any search, a question whose every period no stored filing can report
# (NEO, R3; 5.4). Exact and free. See backend/filters.py `outside_index`.
DECLINE_OUTSIDE_INDEX = True

# Up to HYBRID_EXACT_LIMIT chunks the store scores every one, so the blend is exact. Past it,
# it scores a pool of the best vector matches (TOP_K * HYBRID_POOL_MULTIPLIER, at least
# HYBRID_POOL_MIN), and a chunk only a keyword would find can fall outside it.
HYBRID_EXACT_LIMIT = 20000
HYBRID_POOL_MULTIPLIER = 8
HYBRID_POOL_MIN = 50

# --- Which model writes the answer -----------------------------------------
# "groq"    gpt-oss on Groq, needs GROQ_API_KEY
# "ollama"  free and offline, needs Ollama running locally
PROVIDER = "groq"

TEMPERATURE = 0.2  # ollama. Groq has its own, below.

# Groq serves gpt-oss: the strong model writes answers, the cheap one does the small structured jobs.
GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_CHEAP_MODEL = "openai/gpt-oss-20b"
GROQ_FALLBACK_MODELS = [GROQ_CHEAP_MODEL]   # tried in order when the model above is rate limited

# gpt-oss is a reasoning model: reasoning_effort is "low" | "medium" | "high".
GROQ_TEMPERATURE = 1.0
GROQ_REASONING_EFFORT = "medium"

# Model and effort per pipeline stage. A stage not listed uses GROQ_MODEL at GROQ_REASONING_EFFORT.
GROQ_STAGES: dict[str, tuple[str, str]] = {
    "classify":  (GROQ_CHEAP_MODEL, "low"),
    "rewrite":   (GROQ_CHEAP_MODEL, "low"),
    "facets":    (GROQ_CHEAP_MODEL, "low"),
    "expand":    (GROQ_CHEAP_MODEL, "low"),
    "hyde":      (GROQ_CHEAP_MODEL, "low"),
    "check":     (GROQ_CHEAP_MODEL, "low"),     # 7.2: one call checks every claim of an answer
    "answer":    (GROQ_MODEL, "medium"),
    "decompose": (GROQ_MODEL, "high"),
    "figures":   (GROQ_MODEL, "medium"),  # low read a three-month column as nine months (NEO 6.1)
    "sort":      (GROQ_MODEL, "low"),     # medium sorted no better, and 20b left replies empty
}

# Labelling stages and the answer run at temperature 0, so one question gets one answer (NEO D8).
GROQ_STAGE_TEMPERATURES: dict[str, float] = {"classify": 0.0, "rewrite": 0.0, "facets": 0.0, "expand": 0.0,
                                             "hyde": 0.0, "answer": 0.0, "check": 0.0,
                                             "decompose": 0.0, "figures": 0.0, "sort": 0.0}

# The companies the live index follows; the pinned snapshot is the same six, fixed.
TRACKED_TICKERS = ("AAPL", "MSFT", "JPM", "JNJ", "WMT", "CVX")

# Their names, for the classifier's free rule: a question that names one is a filing question.
COMPANY_NAMES: dict[str, tuple[str, ...]] = {
    "AAPL": ("Apple",),
    "MSFT": ("Microsoft",),
    "JPM": ("JPMorgan", "JP Morgan", "J.P. Morgan"),
    "JNJ": ("Johnson & Johnson", "Johnson and Johnson", "J&J"),
    "WMT": ("Walmart",),
    "CVX": ("Chevron",),
}

GROQ_MAX_TOKENS = 8192       # reasoning tokens count toward this
GROQ_RETRY_ROUNDS = 2        # passes over the model list before giving up

# A reply that does not fit its schema is shown back to the model this many times (3.3).
STRUCTURED_RETRIES = 1
GROQ_RETRY_BACKOFF = 2.0     # seconds, used only if the API suggests nothing
GROQ_MAX_WAIT = 30.0         # never block longer than this between tries

# --- Bedrock as the fallback for the gpt-oss models (NEO D10) -----------------
# When Groq rate-limits a model that has a twin here, the call goes to the same model on AWS
# Bedrock's OpenAI-compatible endpoint (the judge's too) before any smaller Groq model.
# Skipped when AWS_BEARER_TOKEN_BEDROCK is not set.
BEDROCK_BASE_URL = "https://bedrock-mantle.us-east-1.api.aws/v1"
BEDROCK_TWINS: dict[str, str] = {GROQ_MODEL: "openai.gpt-oss-120b", GROQ_CHEAP_MODEL: "openai.gpt-oss-20b"}
BEDROCK_TIMEOUT = 180.0          # seconds; a high-effort answer thinks for a while
# A Groq rate limit asking for a wait up to this is waited out on Groq; a longer one (the daily
# cap) goes to Bedrock at once. 0 in the app; the eval raises it.
BEDROCK_AFTER_WAIT = 0.0
GROQ_SHORT_WAITS = 3             # short waits on one call before it goes to Bedrock
# None: Groq first, Bedrock as the fallback. "bedrock": that model is asked on Bedrock alone, so
# two runs are not blurred by which host wrote the answers. Recorded in the answer fingerprint.
ANSWER_HOST: str | None = None      # the answer model (`evaluation.evaluate --answer-host`)
CHEAP_HOST: str | None = None       # the cheap model's stages (`evaluation.expansion --host`)

OLLAMA_MODEL = "llama3.2:3b"     # fits comfortably in 4 GB of VRAM

# --- The guards (8.2, `backend.guards`) ----------------------------------------
# Which are on. None is a model call. An empty tuple is the build 8.1 attacked.
GUARDS: tuple[str, ...] = ("input", "spotlight", "passages", "output")

# --- What a call costs (1.7) -------------------------------------------------
# USD per 1M tokens, checked on the date below. Reasoning tokens are billed as output. A model
# missing here is unpriced: its question's cost is unknown, never $0.
PRICES_CHECKED = "2026-12-18"
PRICES: dict[str, dict[str, float]] = {
    "openai/gpt-oss-120b": {"input": 0.15, "cached_input": 0.075, "output": 0.60},
    "openai/gpt-oss-20b": {"input": 0.075, "cached_input": 0.037, "output": 0.30},
    # Bedrock: AWS's pricing page, Standard tier, US East (N. Virginia), checked 2026-12-18 (6.2).
    # 120b was 0.18/0.72 before (a tracker's rate), so earlier rows overstate its calls by 20%.
    # No cached tokens are reported.
    "openai.gpt-oss-120b": {"input": 0.15, "cached_input": 0.15, "output": 0.60},
    "openai.gpt-oss-20b": {"input": 0.07, "cached_input": 0.07, "output": 0.30},
}
OLLAMA_HOST = "http://localhost:11434"
OLLAMA_NUM_PREDICT = 2048
OLLAMA_TIMEOUT = 300             # seconds; local models can be slow

# --- SEC EDGAR (ingestion/edgar.py) ----------------------------------------
FILINGS_DIR = DATA_DIR / "filings"                  # data/filings/{ticker}/{fiscal_year}/{period}/
SNAPSHOT_CHUNKS_DIR = DATA_DIR / "snapshot_chunks"  # the snapshot's chunks (db.ingest.snapshot_chunks)
KEYWORD_CACHE_DIR = DATA_DIR / "keyword_cache"      # rebuilt only when the chunks change (db/keyword.py)

# The SEC allows 10 requests a second and answers a faster client with a 403 lockout.
EDGAR_MAX_REQUESTS_PER_SECOND = 10
EDGAR_TIMEOUT = 30.0          # seconds per request; a 10-K can be 10 MB
EDGAR_RETRIES = 5             # tries per request on 429, 5xx or a dropped connection
EDGAR_RETRY_BACKOFF = 1.0     # seconds, doubled per try, when the SEC suggests nothing
EDGAR_MAX_WAIT = 60.0         # never wait longer than this between tries
EDGAR_TICKER_MAP_MAX_AGE_DAYS = 7   # the ticker -> CIK map is re-downloaded when older than this

# --- Evaluation judge (1.6, NEO D1) -------------------------------------------
# RAGAS grades with DeepSeek on Bedrock, a different family from the gpt-oss models that write the
# answers. One model for every metric; grades are keyed by it. Ids drop the ":0" version suffix.
JUDGE_MODEL = "deepseek.v3.2"   # confirm with  python -m evaluation.judge --ping
JUDGE_BASE_URL = BEDROCK_BASE_URL
# Pinned to MiniLM so a change of search model re-grades nothing.
JUDGE_EMBED_MODEL = MINILM
JUDGE_MAX_TOKENS = 8192         # RAGAS's default of 1024 can cut a long structured reply short
JUDGE_RETRIES = 3               # waits on a throttled call before recording it as failed
JUDGE_CONCURRENCY = 8           # grades in flight at once; a throttled one backs off
JUDGE_CACHE_DIR = DATA_DIR / "judge_cache"
ANSWER_CACHE_DIR = DATA_DIR / "answer_cache"

# --- The API (2.5) ----------------------------------------------------------
# Browsers may call the API only from these origins (comma-separated in the environment variable).
API_ALLOWED_ORIGINS = [o.strip() for o in os.environ.get(
    "ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()]
API_RATE_PER_MINUTE = 10       # questions per visitor (IP address)
API_RATE_PER_DAY = 100
API_MAX_BODY_BYTES = 8_192
API_MAX_QUESTION_CHARS = 1_000
API_MAX_HISTORY_TURNS = 4      # turns kept for follow-ups; HISTORY_TURNS is what the prompt uses
API_MAX_HISTORY_CHARS = 4_000  # per turn
# Behind a proxy the client's address is in X-Forwarded-For. Trust it only when one is in front,
# or anyone can claim any address and dodge the rate limit.
API_TRUST_FORWARDED_FOR = os.environ.get("TRUST_FORWARDED_FOR", "") == "1"
API_KEYWORD_RECHECK_SECONDS = 300   # how often to check whether the chunks changed

# --- Tracing (8.3) -----------------------------------------------------------
# MLflow keeps the ablation runs and a trace of each question. The evaluation always logs; the API only with
# TRACING=1, because a trace holds the visitor's question.
TRACING = os.environ.get("TRACING", "") == "1"
MLFLOW_DIR = DATA_DIR / "mlflow"
MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{(MLFLOW_DIR / 'mlflow.db').as_posix()}"

# --- Logging ---------------------------------------------------------------
# Set LOG_FILE to None to keep everything on stderr.
LOG_LEVEL = "INFO"
LOG_FILE = DATA_DIR / "groundedqa.log"

# --- Query processing ------------------------------------------------------
HISTORY_TURNS = 4            # past exchanges the rewriter and the direct-answer path can see
SHORT_FOLLOWUP_WORDS = 4     # a follow-up this short leans on the previous turn: resolve it before searching
