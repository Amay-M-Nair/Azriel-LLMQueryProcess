#!/usr/bin/env bash
# Start a built image as the host would (1 CPU, 1 GB), with no keys and no database, and check all that needs neither:
# the page, what strangers may not see, the search model's vectors, and the memory.
#
#   bash deploy/check_image.sh azriel
set -euo pipefail
cd "$(dirname "$0")/.."
site=http://localhost:8080
id=$(docker run -d -p 8080:8080 --cpus 1 --memory 1g -e DATABASE_URL=postgresql://nobody@127.0.0.1:1/none "$1")
trap 'status=$?; [ $status = 0 ] || docker logs --tail 40 "$id"; docker rm -f "$id" > /dev/null' EXIT

status() { curl -s -o /dev/null -w '%{http_code}' --max-time 60 "$@"; }
expect() { [ "$2" = "$3" ] && echo "ok    $1" || { echo "WRONG $1: $2, not $3"; exit 1; }; }

for _ in $(seq 60); do [ "$(status $site/health)" = 200 ] && break; sleep 1; done
expect "it starts without its database" "$(status $site/health)" 200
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

docker cp server/tests/known_vectors.json "$id":/tmp/known.json > /dev/null
docker exec -i "$id" python - <<'PY'
import json, time
import numpy as np
from ingestion import embedder
known = json.load(open("/tmp/known.json"))
apart = float(np.abs(embedder.embed(known["texts"]) - np.array(known["vectors"])).max())
began = time.perf_counter()
for _ in range(20):
    embedder.embed(["What were Apple's total net sales in fiscal 2026?"])
print(f"ok    the search model is the database's: vectors differ by at most {apart:.1e}; "
      f"{1000 * (time.perf_counter() - began) / 20:.0f} ms a question")
assert apart < 1e-3, "another model than the one the filings were embedded with"
PY
echo "ok    memory: $(docker stats --no-stream --format '{{.MemUsage}}' "$id"); image $(docker image inspect --format '{{.Size}}' "$1" | awk '{printf "%.0f MB", $1 / 1e6}')"
