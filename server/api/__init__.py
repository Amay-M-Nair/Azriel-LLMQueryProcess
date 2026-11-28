"""The HTTP API (ROADMAP 2.5): the pipeline served by FastAPI from Neon.

    uvicorn api.app:app --port 8000          # from server/; the port comes from $PORT when hosted

`app.py` holds the endpoints, `events.py` turns one question into the stream
of NDJSON events, `limits.py` the per-visitor rate limit, `services.py` what
the app shares between requests (the connection pool, the keyword index, the
answer provider).
"""
