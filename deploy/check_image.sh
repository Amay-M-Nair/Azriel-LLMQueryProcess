#!/usr/bin/env bash
# Start a built image as Render's free plan would (a tenth of a processor, 512 MB), with no keys and no database, and
# check all that needs neither: how long it takes, the page, what strangers may not see, the search model's vectors, and
# the memory.
#
#   bash deploy/check_image.sh azriel
set -euo pipefail
cd "$(dirname "$0")/.."
site=http://localhost:8080
size=(--cpus 0.1 --memory 512m --memory-swap 512m)          # no swap: more than that and it is stopped
id=$(docker run -d -p 8080:8080 "${size[@]}" -e WEB_CONCURRENCY=4 -e DATABASE_URL=postgresql://nobody@127.0.0.1:1/none "$1")
trap 'status=$?; [ $status = 0 ] || docker logs --tail 40 "$id"; docker rm -f "$id" > /dev/null' EXIT

status() { curl -s -o /dev/null -w '%{http_code}' --max-time 60 "$@"; }
expect() { [ "$2" = "$3" ] && echo "ok    $1" || { echo "WRONG $1: $2, not $3"; exit 1; }; }

SECONDS=0
until [ "$(status $site/health)" = 200 ] || [ $SECONDS -gt 240 ]; do sleep 1; done
expect "it starts without its database" "$(status $site/health)" 200
echo "ok    ready after $SECONDS s"
expect "one process, though the host suggests four" "$(docker top "$id" | tail -n +2 | wc -l)" 1
docker update --cpus 1 "$id" > /dev/null            # the checks below are not about time
page=$(curl -fsS $site/)
expect "the page" "$(grep -c '<div id="root">' <<< "$page")" 1
expect "the page's script" "$(status "$site$(grep -o '/assets/[^"]*\.js' <<< "$page" | head -1)")" 200
expect "no API docs for strangers" "$(status $site/docs)$(status $site/openapi.json)" 404404
expect "nothing outside the page's folder" "$(status --path-as-is $site/../requirements-serve.txt)" 404
expect "plain text is not a question" "$(status -d '{"question":"Net sales?"}' -H 'Content-Type: text/plain' $site/ask)" 415
expect "it says when the filings cannot be reached" \
  "$(status -d '{"question":"Net sales?"}' -H 'Content-Type: application/json' $site/ask)" 503
expect "it does not run as root" "$(docker exec "$id" id -un)" site
expect "no PyTorch, tests or keys inside" \
  "$(docker exec "$id" sh -c 'pip list 2> /dev/null | grep -ci "^torch\|^sentence"
      find / -path /proc -prune -o \( -name .env -o -path "/app/*" -name "test_*.py" \) -print 2> /dev/null | wc -l' \
      | tr -d '\n')" 00
echo "ok    memory: $(docker stats --no-stream --format '{{.MemUsage}}' "$id"); image $(docker image inspect --format '{{.Size}}' "$1" | awk '{printf "%.0f MB", $1 / 1e6}')"

# The site's own work for a question, on a tenth of a processor: in a container of its own, since it loads a second model.
docker run --rm -i "${size[@]}" -e GROQ_API_KEY=none -e AWS_BEARER_TOKEN_BEDROCK=none \
  -v "$PWD/server/tests/known_vectors.json:/tmp/known.json:ro" "$1" python - <<'PY'
import json, time
import numpy as np
from backend.providers.groq_provider import GroqProvider
from ingestion import embedder

def seconds(work, times=1):
    began = time.perf_counter()
    for _ in range(times):
        work()
    return (time.perf_counter() - began) / times

known = json.load(open("/tmp/known.json"))
apart = float(np.abs(embedder.embed(known["texts"]) - np.array(known["vectors"])).max())
print(f"ok    the search model is the database's: vectors differ by at most {apart:.1e}")
assert apart < 1e-3, "another model than the one the filings were embedded with"
print(f"ok    a question's vector: {seconds(lambda: embedder.embed(['What were Apple net sales in fiscal 2026?']), 10):.2f} s")
provider = GroqProvider()
for host, connect in (("Groq", provider._client), ("Bedrock", provider._bedrock_client)):
    print(f"ok    a connection to {host}: {seconds(connect):.2f} s the first time, {seconds(connect, 5):.2f} s after that")
PY
