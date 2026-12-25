"""Every tunable number in the project, in one place."""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent   # server/
REPO_ROOT = PROJECT_ROOT.parent                          # holds .env and data/

load_dotenv(REPO_ROOT / ".env")  # API keys land in the environment

DATA_DIR = REPO_ROOT / "data"

# --- Retrieval -------------------------------------------------------------
# The search model, CLS-pooled. Questions and stored passages must be embedded by the same one.
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_DIM = 384
EMBED_MAX_TOKENS = 512     # the rest of a chunk is never seen by the search
# Set where there is no PyTorch (the deployed service): the folder of the same model exported by tools/onnx_export.py.
EMBED_ONNX = os.environ.get("EMBED_ONNX", "")

CHUNK_WORDS = 160
CHUNK_OVERLAP_WORDS = 40   # so a sentence split across chunks isn't lost

# Search returns SORT_POOL passages and the facts below; the "sort" stage orders them, and the best TOP_K go to the
# answer model (backend/sorter.py).
SORT_POOL = 60
TOP_K = 20

# XBRL facts: how many the sorter chooses from, and how many are kept, for a question and for each step of a split one.
# FACT_CANDIDATES is how many the database's text search returns for scoring.
FACTS = True
FACT_POOL, FACT_K = 40, 12
FACT_STEP_POOL, FACT_STEP_K = 20, 6
FACT_CANDIDATES = 400

# The numeric verifier and the claim checker read each answer once it is sent (backend/verdict.py).
VERDICT = True

# The cheap model writes the passage a filing would answer with; searched beside the question (backend/hyde.py).
HYDE = True

# Quarter, comparison and summary questions become at most this many sub-questions (backend/decompose.py).
DECOMPOSE = True
DECOMPOSE_MAX_STEPS = 4

# Cosine similarity below this counts as "not related", on the search model's scale.
MIN_SIMILARITY = 0.46
# A chunk whose keyword score reaches this fraction of the best one is kept on that evidence alone.
KEYWORD_RESCUE = 0.6
KEYWORD_WEIGHT = 0.35      # in the blend: 0.0 pure meaning, 1.0 pure keyword

SEARCH_KINDS = ("text",)   # "table" chunks are stored, not searched

# Decline, before any search, a question whose every period no stored filing can report (`filters.outside_index`).
DECLINE_OUTSIDE_INDEX = True

# Up to HYBRID_EXACT_LIMIT chunks the store scores every one. Past it, it scores a pool of the best vector matches, and
# a chunk only a keyword would find can fall outside.
HYBRID_EXACT_LIMIT = 20000
HYBRID_POOL_MULTIPLIER = 8
HYBRID_POOL_MIN = 50

# --- Models ----------------------------------------------------------------
# The strong model writes and sorts; the cheap one does the small structured jobs.
GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_CHEAP_MODEL = "openai/gpt-oss-20b"
GROQ_FALLBACK_MODELS = [GROQ_CHEAP_MODEL]   # tried in order when the model above is rate limited

GROQ_TEMPERATURE = 1.0
GROQ_REASONING_EFFORT = "medium"            # "low" | "medium" | "high"

# Model and effort per pipeline stage. A stage not listed uses GROQ_MODEL at GROQ_REASONING_EFFORT.
GROQ_STAGES: dict[str, tuple[str, str]] = {
    "classify":  (GROQ_CHEAP_MODEL, "low"),
    "rewrite":   (GROQ_CHEAP_MODEL, "low"),
    "facets":    (GROQ_CHEAP_MODEL, "low"),
    "hyde":      (GROQ_CHEAP_MODEL, "low"),
    "check":     (GROQ_CHEAP_MODEL, "low"),
    "answer":    (GROQ_MODEL, "medium"),
    "decompose": (GROQ_MODEL, "high"),
    "figures":   (GROQ_MODEL, "medium"),  # low read a three-month column as nine months
    "sort":      (GROQ_MODEL, "low"),     # medium sorted no better, and 20b left replies empty
}
GROQ_STAGE_TEMPERATURES: dict[str, float] = dict.fromkeys(GROQ_STAGES, 0.0)   # one question gets one answer

# The companies the live index follows; the pinned snapshot holds the same ones, fixed. A new one also needs its fiscal
# year in utils/prompts.py. Every word of a name is ignored when facts are searched, so leave out names made of everyday
# words ("United Health" would hide every line about health).
TRACKED_TICKERS = ("AAPL", "MSFT", "JPM", "JNJ", "WMT", "CVX",
                   "NVDA", "AMZN", "GOOGL", "META", "TSLA", "KO", "DIS", "BA", "UNH")
COMPANY_NAMES: dict[str, tuple[str, ...]] = {
    "AAPL": ("Apple",),
    "MSFT": ("Microsoft",),
    "JPM": ("JPMorgan", "JP Morgan", "J.P. Morgan"),
    "JNJ": ("Johnson & Johnson", "Johnson and Johnson", "J&J"),
    "WMT": ("Walmart",),
    "CVX": ("Chevron",),
    "NVDA": ("NVIDIA",),
    "AMZN": ("Amazon",),
    "GOOGL": ("Alphabet", "Google"),
    "META": ("Meta", "Facebook"),
    "TSLA": ("Tesla",),
    "KO": ("Coca-Cola", "Coca Cola"),
    "DIS": ("Disney",),
    "BA": ("Boeing",),
    "UNH": ("UnitedHealth",),
}

GROQ_MAX_TOKENS = 8192       # reasoning tokens count toward this
GROQ_RETRY_ROUNDS = 2        # passes over the model list before giving up
GROQ_RETRY_BACKOFF = 2.0     # seconds, used only if the API suggests nothing
GROQ_MAX_WAIT = 30.0         # never block longer than this between tries
STRUCTURED_RETRIES = 1       # times a reply that does not fit its schema is shown back to the model

# AWS Bedrock serves the same models. A rate-limited call goes there before any smaller Groq model, when
# AWS_BEARER_TOKEN_BEDROCK is set (NEO D10). The evaluation's judge uses the same endpoint.
BEDROCK_BASE_URL = "https://bedrock-mantle.us-east-1.api.aws/v1"
BEDROCK_TWINS: dict[str, str] = {GROQ_MODEL: "openai.gpt-oss-120b", GROQ_CHEAP_MODEL: "openai.gpt-oss-20b"}
BEDROCK_TIMEOUT = 180.0
# A Groq rate limit asking for a wait up to this is waited out on Groq, GROQ_SHORT_WAITS times at most. 0 in the app;
# the evaluation raises it.
BEDROCK_AFTER_WAIT = 0.0
GROQ_SHORT_WAITS = 3
# "bedrock" asks the strong (ANSWER) or the cheap model on Bedrock alone, so a run is not blurred by the host.
ANSWER_HOST: str | None = None
CHEAP_HOST: str | None = None

# The guards that are on (backend/guards.py).
GUARDS: tuple[str, ...] = ("input", "spotlight", "passages", "output")

# USD per 1M tokens; reasoning tokens are billed as output. A model missing here is unpriced: its question's cost is
# unknown, never $0. Bedrock reports no cached tokens.
PRICES_CHECKED = "2026-12-18"
PRICES: dict[str, dict[str, float]] = {
    "openai/gpt-oss-120b": {"input": 0.15, "cached_input": 0.075, "output": 0.60},
    "openai/gpt-oss-20b": {"input": 0.075, "cached_input": 0.037, "output": 0.30},
    "openai.gpt-oss-120b": {"input": 0.15, "cached_input": 0.15, "output": 0.60},
    "openai.gpt-oss-20b": {"input": 0.07, "cached_input": 0.07, "output": 0.30},
}

# --- SEC EDGAR (ingestion/edgar.py) ----------------------------------------
FILINGS_DIR = DATA_DIR / "filings"                  # {ticker}/{fiscal_year}/{period}/
EDGAR_MAX_REQUESTS_PER_SECOND = 10                  # the SEC locks out a faster client
EDGAR_TIMEOUT = 30.0
EDGAR_RETRIES = 5
EDGAR_RETRY_BACKOFF = 1.0     # seconds, doubled per try, when the SEC suggests nothing
EDGAR_MAX_WAIT = 60.0
EDGAR_TICKER_MAP_MAX_AGE_DAYS = 7

# --- Evaluation ------------------------------------------------------------
# RAGAS's judge: another family than the models that write the answers. Grades are keyed by both names.
JUDGE_MODEL = "deepseek.v3.2"   # confirm with  python -m evaluation.judge
JUDGE_BASE_URL = BEDROCK_BASE_URL
JUDGE_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
JUDGE_MAX_TOKENS = 8192         # RAGAS's default of 1024 can cut a long structured reply short
JUDGE_RETRIES = 3
JUDGE_CONCURRENCY = 8
JUDGE_CACHE_DIR = DATA_DIR / "judge_cache"
ANSWER_CACHE_DIR = DATA_DIR / "answer_cache"

# --- The API ---------------------------------------------------------------
# The folder of the built page (web/dist). Set, this is the deployed site: it serves the page beside the API, hides the
# API's own docs, and logs to stderr only.
WEB_DIR = os.environ.get("WEB_DIR", "")
API_ALLOWED_ORIGINS = [o.strip() for o in os.environ.get(
    "ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()]
API_RATE_PER_MINUTE = 10       # questions per visitor (IP address)
# The public site's limits, kept in the database (api/limits.py). 0 questions a day: none, for your own machine.
API_QUESTIONS_PER_DAY = int(os.environ.get("QUESTIONS_PER_DAY", "0"))
API_QUESTIONS_PER_VISITOR = int(os.environ.get("QUESTIONS_PER_VISITOR", "15"))
API_CREDIT_USD = float(os.environ.get("CREDIT_USD", "10"))      # in all; raise it to go on
API_QUESTION_RESERVE_USD = 0.02     # held for a question until its cost is known; the dearest so far cost $0.011
API_FILINGS_CACHE_SECONDS = 6 * 3600   # the list of filings changes a few times a month, and asking wakes the database
API_MAX_BODY_BYTES = 8_192
API_MAX_QUESTION_CHARS = 1_000
API_MAX_HISTORY_TURNS = 4
API_MAX_HISTORY_CHARS = 4_000  # per turn
# Trust X-Forwarded-For's last address only behind a proxy, which adds it: anyone can write the ones before it.
API_TRUST_FORWARDED_FOR = os.environ.get("TRUST_FORWARDED_FOR", "") == "1"

# --- Tracing and logging ---------------------------------------------------
# The evaluation always logs to MLflow; the API only with TRACING=1, because a trace holds the visitor's question.
TRACING = os.environ.get("TRACING", "") == "1"
MLFLOW_DIR = DATA_DIR / "mlflow"
MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{(MLFLOW_DIR / 'mlflow.db').as_posix()}"
LOG_LEVEL = "INFO"
LOG_FILE = None if WEB_DIR else DATA_DIR / "groundedqa.log"   # None: stderr only

# --- Conversation ----------------------------------------------------------
HISTORY_TURNS = 4            # past exchanges the rewriter and the direct answer see
SHORT_FOLLOWUP_WORDS = 4     # a follow-up this short leans on the previous turn
