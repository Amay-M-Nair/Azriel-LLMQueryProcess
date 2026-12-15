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
# The search model: bge-small since 4.6 (NEO.md). 130 MB, downloads once on
# first use. Neon's vectors must come from this model: changing it means
# re-embedding them (python -m db.ingest --reembed).
EMBED_MODEL = BGE_SMALL
EMBED_DIM = 384  # output size of both models above

# MUST stay under what the embedding model can read in one go - MiniLM
# truncated at 256 tokens, about 175 words; bge-small reads 512, about 350.
# A larger chunk is not an error and not a warning: the overflow is simply
# never seen by the search, so those words can never be found.
CHUNK_WORDS = 160
CHUNK_OVERLAP_WORDS = 40   # overlap so a sentence split across chunks isn't lost
TOP_K = 20                 # how many chunks to hand the model (5 until the owner's build, 2026-12-11)

# The cross-encoder reranker (ROADMAP 5.1, vectorstore/reranker.py): search
# returns RERANK_CANDIDATES chunks and the reranker keeps the best TOP_K. The
# name is the ONNX export under data/models/; None searches without it.
# The owner's build (2026-12-11, NEO "Build C"): mxbai-rerank-xsmall-v1 (fp32 ONNX)
# reads each passage with its filing's header line. With TOP_K = RERANK_CANDIDATES
# it puts the 20 the model is given in order, best first, rather than cutting them.
RERANKER: str | None = "reranker-mxbai"
RERANK_CANDIDATES = 20
RERANK_HEADER = True
RERANKER_THREADS = 2       # as on a 2-vCPU instance (D12)

# Multi-query (ROADMAP 5.2, backend/multi_query.py): the cheap model writes
# MULTI_QUERY_COUNT more search queries for the question; each is searched
# within the same filings and the lists are fused with RRF (RRF_K) before the
# reranker orders them against the question itself. Off until measured.
MULTI_QUERY = False
MULTI_QUERY_COUNT = 3

# HyDE (ROADMAP 5.3, backend/hyde.py): the cheap model writes the passage a
# filing would answer the question with, figures left as placeholders; it is
# embedded and searched (its keyword half reads the question) beside the
# question's own search. On since the owner's yes (2026-12-15, NEO 5.3): recall@20
# +0.126, wrong refusals 6 -> 2, answers a tie, ~7 s more a question.
HYDE = True

# What the reranker reads when the search runs more than once (5.2, 5.3):
# "rrf" the RRF top RERANK_CANDIDATES of the fused lists; "union" every chunk
# in any of them, from which it keeps the best TOP_K. "union" with HyDE (5.3).
EXPANSION_POOL = "union"

# The split route (ROADMAP 6.1, backend/decompose.py). A filing question that
# asks for a fourth quarter, compares periods, or asks for a summary is split by
# gpt-oss-120b (the "decompose" stage) into at most DECOMPOSE_MAX_STEPS
# sub-questions, each searched only in its own filing. The figures a calculation
# needs are read from the excerpts (the "figures" stage) and worked out by
# backend/calculator.py, not by the model.
DECOMPOSE = True
DECOMPOSE_MAX_STEPS = 4
DECOMPOSE_SUMMARIES = True     # summaries split too, one sub-question per part

# Cosine similarity below this counts as "not actually related". Without a
# floor the store always returns its k closest chunks even when nothing in
# the index is relevant, which invites the model to answer from noise.
# It is on the search model's scale: 0.12 for MiniLM; bge-small's cosines run
# far higher, and 0.46 cuts the same share of question-passage pairs that
# 0.12 cut for MiniLM (NEO.md, 4.6).
MIN_SIMILARITY = 0.46
MINILM_MIN_SIMILARITY = 0.12   # MiniLM's floor, for the rows measured with it (4.4, 4.6)

# ... but a chunk can be a decisive keyword match and still score badly on
# cosine - "who is Ingrid Halvorsen?" against a page that names her once.
# A chunk whose keyword score reaches this fraction of the best keyword score
# in the candidate set survives MIN_SIMILARITY on that evidence alone.
# Lower it to rescue more, raise it towards 1.0 to rescue only exact hits.
KEYWORD_RESCUE = 0.6

# How the meaning and keyword halves of hybrid search combine (ROADMAP 4.5):
#   "rrf"    reciprocal rank fusion: each chunk scores 1/(RRF_K + rank) in each
#            list, so only the order counts, never how the scores are scaled.
#   "blend"  the weighted blend of 0-1 scaled scores the baseline used,
#            KEYWORD_WEIGHT keyword to the rest meaning.
HYBRID_FUSION = "blend"
RRF_K = 60                 # the constant from Cormack et al. (2009), the usual default

# The blend's weight on keyword (BM25) matching: 0.0 = pure meaning, 1.0 =
# pure keyword. Keywords matter for lookups like a name or a figure's label;
# meaning matters for everything else.
KEYWORD_WEIGHT = 0.35

# Which engine scores the keyword half (NEO, 2.6, owner 2026-11-29):
#   "lakebase"  Neon's lakebase_text BM25 inside Postgres: no server memory, no
#               startup build. It tied CompactBM25 on the golden set, never worse.
#   "bm25"      our CompactBM25 in memory (~23 MB), the fallback while
#               lakebase_text (0.1.3) proves itself.
KEYWORD_ENGINE = "lakebase"

# Which kinds of chunk search reads (ROADMAP 4.2). Neon also holds "table"
# chunks, one table (or a run of its rows) each, built from the HTML's own rows
# and cells. They stay out of search until a measured run adopts them (NEO, 4.2).
SEARCH_KINDS = ("text",)

# Search only the filings the question asks about (ROADMAP 4.3): the companies
# and fiscal periods the facets stage reads become a filter (backend/filters.py).
FACET_FILTERS = True

# Decline, before any search, a question whose every period is a year no
# stored filing of that company can report ("Apple's revenue in fiscal 2019"
# when Apple's filings cover 2024-2026 and their comparatives reach 2022). 4.3 searches such a question unfiltered and leaves
# the model to decline from the nearest excerpts; this is exact and free
# (NEO, R3; part of ROADMAP 5.4). backend/filters.py, `outside_index`.
DECLINE_OUTSIDE_INDEX = True

# Blending BM25 into the ranking needs a candidate set that already contains
# the chunk which wins on keywords. Up to this many chunks the store scores
# every one of them, so the blend is exact. Past it, it takes a pool of the
# best vector matches instead - fast, but a chunk that only a keyword would
# have found can fall outside the pool and be missed.
HYBRID_EXACT_LIMIT = 20000
HYBRID_POOL_MULTIPLIER = 8   # pool = TOP_K * this ...
HYBRID_POOL_MIN = 50         # ... but never smaller than this

# --- Which model writes the answer -----------------------------------------
# "groq"      gpt-oss on Groq, needs GROQ_API_KEY -> https://console.groq.com/keys
# "ollama"    free and offline, needs Ollama running locally
PROVIDER = "groq"

TEMPERATURE = 0.2  # ollama. Groq has its own, below.

# Groq serves OpenAI's open-weight gpt-oss models. Two sizes, one API: the
# strong model writes answers, the cheap one does the small structured jobs.
GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_CHEAP_MODEL = "openai/gpt-oss-20b"
# Tried in order when the model above is rate limited or overloaded.
GROQ_FALLBACK_MODELS = [GROQ_CHEAP_MODEL]

# gpt-oss is a reasoning model. How hard it thinks is set by reasoning_effort
# ("low" | "medium" | "high"); OpenAI's guidance for gpt-oss is to sample at
# temperature 1.0 rather than to turn temperature down for accuracy. Both
# are starting points: ROADMAP 6.2 measures effort levels and 1.0 vs 0.3.
GROQ_TEMPERATURE = 1.0
GROQ_REASONING_EFFORT = "medium"

# Model and effort per pipeline stage (ROADMAP "Model settings per stage").
# A stage not listed uses GROQ_MODEL at GROQ_REASONING_EFFORT.
GROQ_STAGES: dict[str, tuple[str, str]] = {
    "classify":  (GROQ_CHEAP_MODEL, "low"),
    "rewrite":   (GROQ_CHEAP_MODEL, "low"),
    "facets":    (GROQ_CHEAP_MODEL, "low"),
    "expand":    (GROQ_CHEAP_MODEL, "low"),
    "hyde":      (GROQ_CHEAP_MODEL, "low"),
    "claims":    (GROQ_CHEAP_MODEL, "low"),
    "answer":    (GROQ_MODEL, "medium"),
    "decompose": (GROQ_MODEL, "high"),
    "figures":   (GROQ_MODEL, "medium"),  # low read a three-month column as nine months (NEO 6.1)
}

# Stages that label or restate a question run at temperature 0 (NEO, the SEC
# classifier): at 1.0 the same question was routed differently from one run to
# the next. Reading a question's facets is labelling too.
# The answer runs at 0 as well since the owner's choice after 3.3 (NEO, D8):
# at 1.0 the same question got different answers from run to run, which blurs
# every comparison Phase 4 makes. 6.2 still measures 1.0 against lower.
GROQ_STAGE_TEMPERATURES: dict[str, float] = {"classify": 0.0, "rewrite": 0.0, "facets": 0.0, "expand": 0.0,
                                             "hyde": 0.0, "answer": 0.0,
                                             "decompose": 0.0, "figures": 0.0}

# The companies the live index follows: the refresh job (2.7) adds each one's
# new 10-K and 10-Q filings. The pinned snapshot is the same six, fixed.
TRACKED_TICKERS = ("AAPL", "MSFT", "JPM", "JNJ", "WMT", "CVX")

# The tracked companies' names, for the classifier's free rule: a question that
# names one is a filing question without a model call. Tickers match too.
COMPANY_NAMES: dict[str, tuple[str, ...]] = {
    "AAPL": ("Apple",),
    "MSFT": ("Microsoft",),
    "JPM": ("JPMorgan", "JP Morgan", "J.P. Morgan"),
    "JNJ": ("Johnson & Johnson", "Johnson and Johnson", "J&J"),
    "WMT": ("Walmart",),
    "CVX": ("Chevron",),
}

# Reasoning tokens count toward this, so it has to leave room for thinking
# as well as for a Thorough answer.
GROQ_MAX_TOKENS = 8192
GROQ_RETRY_ROUNDS = 2        # passes over the model list before giving up

# A reply that does not fit its schema is shown back to the model with what is
# wrong, this many times, before the stage falls back (ROADMAP 3.3). One: a
# second invalid reply to the same question is a prompt problem, not bad luck.
STRUCTURED_RETRIES = 1
GROQ_RETRY_BACKOFF = 2.0     # seconds, used only if the API suggests nothing
GROQ_MAX_WAIT = 30.0         # never block longer than this between tries

# --- Bedrock as the fallback for gpt-oss-120b (NEO D10) ----------------------
# When Groq rate-limits a model that has a twin here, the call goes to the same
# open-weight model on AWS Bedrock before any smaller Groq model: the free
# tier's 200K tokens a day on 120b is about one full eval run. Bedrock's
# OpenAI-compatible endpoint (the judge's too) takes temperature and
# reasoning_effort, checked live on 2026-12-02; a structured reply's schema
# goes in the prompt there, as Bedrock does not enforce response_format.
# Skipped when AWS_BEARER_TOKEN_BEDROCK is not set.
BEDROCK_BASE_URL = "https://bedrock-mantle.us-east-1.api.aws/v1"
# gpt-oss-20b has a twin too (owner, 2026-12-14): Groq's free day is now 100
# requests on 20b, and every filing question spends one or two (facets, and
# the classifier when no rule settles it), so past ~50-100 questions a day the
# facets failed and the search lost its filters (NEO, 5.2).
BEDROCK_TWINS: dict[str, str] = {GROQ_MODEL: "openai.gpt-oss-120b", GROQ_CHEAP_MODEL: "openai.gpt-oss-20b"}
BEDROCK_TIMEOUT = 180.0          # seconds; a high-effort answer thinks for a while
# A Groq rate limit asking for a wait no longer than this is waited out on Groq
# (the per-minute limit); a longer one (the daily cap) goes to Bedrock at once.
# 0 in the app: a visitor never waits when Bedrock is free. The eval raises it,
# so a run stays on Groq until the daily cap and only the rest goes to Bedrock.
BEDROCK_AFTER_WAIT = 0.0
GROQ_SHORT_WAITS = 3             # short waits on one call before it goes to Bedrock
# None: Groq first, Bedrock as the fallback (above). "bedrock": the answer
# model (GROQ_MODEL) is asked on Bedrock alone, so a comparison of two runs is
# not blurred by which host wrote which answers (NEO, 4.5). Set by
# `evaluation.evaluate --answer-host bedrock`; the answer fingerprint records it.
ANSWER_HOST: str | None = None
# The same for the cheap model's stages (GROQ_CHEAP_MODEL): "bedrock" asks them
# on Bedrock alone. Evaluation only (`evaluation.expansion --host bedrock`);
# recorded in the answer fingerprint when set.
CHEAP_HOST: str | None = None

OLLAMA_MODEL = "llama3.2:3b"     # fits comfortably in 4 GB of VRAM

# --- What a call costs (ROADMAP 1.7) -----------------------------------------
# USD per 1M tokens, from the console.groq.com model pages, checked on the
# date below. Reasoning tokens are part of completion_tokens and billed as
# output. A model missing here is unpriced: its question's cost is unknown,
# never $0.
PRICES_CHECKED = "2026-11-27"
PRICES: dict[str, dict[str, float]] = {
    "openai/gpt-oss-120b": {"input": 0.15, "cached_input": 0.075, "output": 0.60},
    "openai/gpt-oss-20b": {"input": 0.075, "cached_input": 0.037, "output": 0.30},
    # Bedrock (NEO D10), the bedrock-mantle endpoint's rate as third-party price
    # trackers list it (2026-12-02; not yet checked on AWS's pricing page): the higher of the
    # two Bedrock rates listed, so a fallback is never under-costed. Bedrock
    # reports no cached tokens, so cached input is priced as input.
    "openai.gpt-oss-120b": {"input": 0.18, "cached_input": 0.18, "output": 0.72},
    # gpt-oss-20b's US rate as the same trackers list it (2026-12-14; not yet
    # checked on AWS's pricing page).
    "openai.gpt-oss-20b": {"input": 0.07, "cached_input": 0.07, "output": 0.30},
}
OLLAMA_HOST = "http://localhost:11434"
OLLAMA_NUM_PREDICT = 2048
OLLAMA_TIMEOUT = 300             # seconds; local models can be slow

# --- SEC EDGAR (ingestion/edgar.py) ----------------------------------------
# Filings are cached here as data/filings/{ticker}/{fiscal_year}/{period}/.
FILINGS_DIR = DATA_DIR / "filings"
# The pinned snapshot's chunks, cached on disk for checks that need their text
# (db.ingest.snapshot_chunks). The FAISS index that held them is retired (P5).
SNAPSHOT_CHUNKS_DIR = DATA_DIR / "snapshot_chunks"
# The keyword index built from Postgres, cached on disk and rebuilt only when
# the chunks change (db/keyword.py, ROADMAP 2.5).
KEYWORD_CACHE_DIR = DATA_DIR / "keyword_cache"

# The SEC's fair-access policy allows at most 10 requests per second per
# client, and answers a client that goes faster with a 403 lockout rather
# than a slower reply. So the limit is kept here, not discovered there.
EDGAR_MAX_REQUESTS_PER_SECOND = 10
EDGAR_TIMEOUT = 30.0          # seconds per request; a 10-K can be 10 MB
EDGAR_RETRIES = 5             # tries per request on 429, 5xx or a dropped connection
EDGAR_RETRY_BACKOFF = 1.0     # seconds, doubled per try, when the SEC suggests nothing
EDGAR_MAX_WAIT = 60.0         # never wait longer than this between tries

# The ticker -> CIK map changes when companies list, delist or rename, which
# is rare. Re-downloaded when the cached copy is older than this.
EDGAR_TICKER_MAP_MAX_AGE_DAYS = 7


# --- Evaluation judge (ROADMAP 1.6, NEO D1) ---------------------------------
# RAGAS grades the answers with DeepSeek on AWS Bedrock: a different family
# from the gpt-oss models that write them, so the judge is not marking its own
# work. One model for every metric; grades are keyed by it, so changing it
# re-grades everything. Needs AWS_BEARER_TOKEN_BEDROCK (a Bedrock API key).
# Bedrock's OpenAI-compatible endpoint for third-party models; ids there drop
# the ":0" version suffix.
JUDGE_MODEL = "deepseek.v3.2"   # confirm with  python -m evaluation.judge --ping
JUDGE_BASE_URL = BEDROCK_BASE_URL
# Answer relevancy and correctness embed locally, free. Pinned to MiniLM rather
# than following EMBED_MODEL, so a change of search model (4.6) re-grades nothing
# and every row's RAGAS scores stay on one scale.
JUDGE_EMBED_MODEL = MINILM
JUDGE_MAX_TOKENS = 8192         # RAGAS's default of 1024 can cut a long structured reply short
JUDGE_RETRIES = 3               # waits on a throttled call before recording it as failed
JUDGE_CONCURRENCY = 8           # grades in flight at once; a throttled one backs off
JUDGE_CACHE_DIR = DATA_DIR / "judge_cache"
ANSWER_CACHE_DIR = DATA_DIR / "answer_cache"


# --- The API (ROADMAP 2.5) --------------------------------------------------
# Browsers may call the API only from these origins. Comma-separated in the
# environment variable; the default is the Vite dev server (Phase 9).
API_ALLOWED_ORIGINS = [o.strip() for o in os.environ.get(
    "ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()]
API_RATE_PER_MINUTE = 10       # questions per visitor (IP address)
API_RATE_PER_DAY = 100
API_MAX_BODY_BYTES = 8_192     # a question, a few turns of history and filters fit in far less
API_MAX_QUESTION_CHARS = 1_000
API_MAX_HISTORY_TURNS = 4      # turns kept for follow-ups; HISTORY_TURNS is what the prompt uses
API_MAX_HISTORY_CHARS = 4_000  # per turn
# Behind a proxy (Cloud Run, Render) the client's address is in
# X-Forwarded-For. Only trust that header when such a proxy is in front:
# otherwise anyone can claim any address and dodge the rate limit.
API_TRUST_FORWARDED_FOR = os.environ.get("TRUST_FORWARDED_FOR", "") == "1"
API_KEYWORD_RECHECK_SECONDS = 300   # how often to check whether the chunks changed

# --- Logging ---------------------------------------------------------------
# Where the detail goes when the user gets a sentence. Set LOG_FILE to None to
# keep everything on stderr, which is what you want if the terminal is right
# there in front of you.
LOG_LEVEL = "INFO"
LOG_FILE = DATA_DIR / "groundedqa.log"




# --- Query processing ------------------------------------------------------
# How many past exchanges the rewriter and the direct-answer path can see.
# Enough to resolve "it" without burying the current question.
HISTORY_TURNS = 4

# A follow-up this short is usually a fragment leaning on the previous turn,
# so it is worth resolving before searching.
SHORT_FOLLOWUP_WORDS = 4

# The prompts themselves live in utils/prompts.py.
