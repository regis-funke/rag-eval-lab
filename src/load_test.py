"""Concurrent client for measuring /ask under load. Stdlib only.

    python src/load_test.py                    # 20 requests, 20 in flight
    python src/load_test.py --n 20 --concurrency 5

Exists so the sync-vs-async comparison in docs/07-async-serving.md is a
measurement, not an assertion. The client uses threads rather than asyncio
deliberately: the server is the thing under test, and a thread-per-request
client is the simplest tool that cannot itself be the bottleneck at these
request counts.

The A/B this was written for (working tree = async, HEAD = sync):

    uvicorn src.api:app --reload        # terminal 1, leave running
    python src/load_test.py             # terminal 2: async numbers
    git stash                           # --reload picks up the sync version
    python src/load_test.py             # sync numbers
    git stash pop                       # back to async

The script polls /health until the server answers before firing. The A/B
restarts the server between runs, and the first attempt at it measured a server
mid-restart: every connection was reset, which is a fact about the reload, not
about either handler. Waiting for readiness is part of the measurement design,
not a convenience.

Every request is a paid model call (gpt-4o-mini, k=4): a 20-request run costs
cents. The same question is sent every time so the server does identical work
per request and the spread measures contention, not question difficulty.
"""

import argparse
import http.client
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

DEFAULT_URL = "http://127.0.0.1:8000/ask"
DEFAULT_QUESTION = "What are BERT's two pre-training tasks?"


def one_request(url, question, timeout):
    """POST one question; return (seconds, error_or_None)."""
    payload = json.dumps({"question": question}).encode()
    req = urllib.request.Request(
        url, data=payload, headers={"Content-Type": "application/json"}
    )
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp.read()
        return time.perf_counter() - start, None
    # OSError covers URLError, TimeoutError and ConnectionResetError alike;
    # HTTPException covers a mid-response disconnect. The first version caught
    # only URLError, so a single reset crashed the run instead of being counted
    # - a load tester has to survive the failures it exists to count.
    except (OSError, http.client.HTTPException) as exc:
        return time.perf_counter() - start, f"{type(exc).__name__}: {exc}"


def wait_for_server(health_url, wait_s):
    """Poll /health until the server answers, up to wait_s seconds."""
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=2) as resp:
                body = json.loads(resp.read())
            print(f"server ready: {body.get('vectors', '?')} vectors")
            return
        except (OSError, http.client.HTTPException, json.JSONDecodeError):
            time.sleep(0.5)
    raise SystemExit(f"Server did not answer {health_url} within {wait_s:.0f}s.")


def percentile(sorted_times, p):
    """Nearest-rank percentile: honest at n=20, no interpolation to defend."""
    idx = min(len(sorted_times) - 1, max(0, round(p / 100 * len(sorted_times)) - 1))
    return sorted_times[idx]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=20, help="Total requests.")
    parser.add_argument(
        "--concurrency", type=int, default=20, help="Requests in flight at once."
    )
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--question", default=DEFAULT_QUESTION)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument(
        "--wait", type=float, default=30.0, help="Seconds to wait for /health."
    )
    args = parser.parse_args()

    wait_for_server(args.url.rsplit("/", 1)[0] + "/health", args.wait)
    print(f"{args.n} requests, {args.concurrency} in flight -> {args.url}")
    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(
            pool.map(
                lambda _: one_request(args.url, args.question, args.timeout),
                range(args.n),
            )
        )
    wall = time.perf_counter() - wall_start

    errors = [e for _, e in results if e]
    times = sorted(t for t, e in results if not e)
    if errors:
        print(f"{len(errors)} errors, first: {errors[0]}")
    if not times:
        raise SystemExit("No successful requests - is the server running?")

    print(f"ok {len(times)}/{args.n} · wall {wall:.1f}s")
    print(
        f"p50 {percentile(times, 50):.2f}s · "
        f"p95 {percentile(times, 95):.2f}s · "
        f"max {times[-1]:.2f}s"
    )


if __name__ == "__main__":
    main()
