# The deployed site: the page and the API in one small image, with no PyTorch in it (ROADMAP 9.4; NEO D12).
#
#   docker build -t azriel .
#   docker run -p 8080:8080 --env-file .env azriel        # http://localhost:8080

# --- The page -------------------------------------------------------------------------------------------------
FROM node:26-slim AS page
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# --- The search model, exported for onnxruntime and compared with PyTorch's ------------------------------------
FROM python:3.11-slim AS model
WORKDIR /build
COPY requirements.txt requirements-serve.txt ./
RUN grep -hE '^(--extra-index-url|(torch|sentence-transformers|onnx|onnxruntime|tokenizers|numpy|python-dotenv)==)' \
      requirements.txt requirements-serve.txt > model.txt \
    && pip install --no-cache-dir -r model.txt
COPY server/ingestion server/ingestion
COPY server/tools server/tools
COPY server/utils server/utils
RUN cd server && python -m tools.onnx_export

# --- What runs -------------------------------------------------------------------------------------------------
FROM python:3.11-slim
WORKDIR /app
COPY requirements-serve.txt ./
RUN pip install --no-cache-dir -r requirements-serve.txt && useradd --system --no-create-home site
COPY --from=model /build/data/models/embedder model
COPY --from=page /web/dist web
COPY server/api api
COPY server/backend backend
COPY server/db db
COPY server/ingestion ingestion
COPY server/utils utils
COPY server/schemas.py ./

# The public site's limits (server/api/limits.py) are on unless a deployment changes them. Keys are never in the image.
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PORT=8080 \
    WEB_DIR=/app/web EMBED_ONNX=/app/model \
    QUESTIONS_PER_DAY=50 QUESTIONS_PER_VISITOR=15 CREDIT_USD=10
USER site
EXPOSE 8080
# One process, though the host may suggest more (WEB_CONCURRENCY): each would hold a search model of its own.
CMD exec uvicorn api.app:app --host 0.0.0.0 --port "$PORT" --workers 1 --no-server-header
