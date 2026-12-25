"""Ask the running site one question of each kind, and check that a visitor cannot dodge its limits. Python alone, nothing
to install.

    python deploy/try_site.py https://azriel-1epo.onrender.com

It uses up your own questions for the day (15), and that many of the site's 50.
"""

import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

SITE = sys.argv[1].rstrip("/")
SAMPLES = Path(__file__).resolve().parent.parent / "web" / "src" / "samples.ts"


def call(path: str, body: dict | None = None, **headers: str):
    """(status, body, seconds). The body is text, or the stream's events for a question."""
    request = urllib.request.Request(SITE + path, json.dumps(body).encode() if body else None,
                                     {"User-Agent": "try_site", **headers})
    if body:
        request.add_header("Content-Type", "application/json")
    began = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=300) as reply:
            text = reply.read().decode("utf-8")
            status = reply.status
    except urllib.error.HTTPError as error:
        text, status = error.read().decode("utf-8", "replace"), error.code
    if body and status == 200:
        return status, [json.loads(line) for line in text.splitlines() if line], time.monotonic() - began
    return status, text, time.monotonic() - began


def samples() -> list[tuple[str, str]]:
    """(kind, question) of each sample the page offers."""
    text = SAMPLES.read_text(encoding="utf-8")
    return list(zip(re.findall(r'\btype: "([^"]+)"', text), re.findall(r'\bquestion:\s*"((?:[^"\\]|\\.)*)"', text)))


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    wrong, history, spent = 0, [], 0.0
    status, page, seconds = call("/")
    print(f"the page: {status}, in {seconds:.1f} s (the first visit also wakes the site)")
    if status != 200 or '<div id="root">' not in page:
        print("WRONG: that is not the page:", page[:300])
        return 1
    for kind, question in samples():
        status, events, seconds = call("/ask", {"question": question, "history": history[-1:]})
        if status != 200:
            print(f"\nWRONG  {kind}: {status} {events}")
            wrong += 1
            continue
        by = {e["type"]: e for e in events}
        answer, done = by.get("answer", {}).get("answer"), by.get("done")
        good = bool(answer and done and answer["declined"] == (kind == "unanswerable"))
        wrong += not good
        said = (" ".join(c["text"] for c in answer["claims"]) or answer["decline_reason"]) if answer else str(events[-1:])
        history.append({"question": question, "answer": said[:4000]})
        spent += (done or {}).get("cost") or 0
        print(f"\n{'ok   ' if good else 'WRONG'}  {kind}: {question}\n       {said[:260]}\n       "
              f"{by.get('verdict', {}).get('verdict')}; answered in {(done or {}).get('total_seconds', 0):.0f} s, "
              f"{seconds:.0f} s in all")

    # Sums cost nothing: no model is asked. Each claims to come from somewhere else, the last in the header that counts:
    # Cloudflare must refuse that one, or write over it.
    def sum_from(n: int, *headers: str) -> int:
        return call("/ask", {"question": f"{n} + {n}"}, **{h: f"198.51.100.{n}" for h in headers})[0]

    codes = [sum_from(n, "X-Forwarded-For", "True-Client-IP") for n in range(1, 17)] + [sum_from(17, "CF-Connecting-IP")]
    held = 429 in codes and codes[-1] != 200
    wrong += not held
    print(f"\n{'ok   ' if held else 'WRONG'}  a visitor with a made-up address is "
          f"{'still counted as one: refused after ' + str(codes.index(429)) + ' more' if held else 'NOT held to the limits: ' + str(codes)}")
    print(f"\n{'All as it should be.' if not wrong else str(wrong) + ' WRONG.'} Answers cost ${spent:.3f}.")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
