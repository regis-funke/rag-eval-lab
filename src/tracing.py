"""Optional tracing, off unless configured.

    from tracing import callbacks
    chain.invoke(question, config={"callbacks": callbacks()})

`callbacks()` returns a list, empty when Langfuse is not configured. Every call
site passes it unconditionally, so the traced and untraced paths are the same
code and there is no "works only with tracing on" branch to maintain.

**Why Langfuse rather than LangSmith.** LangSmith is one environment variable
away from working here and would have been less code. It is also tied to the
framework this pipeline happens to use, and the point of docs/08 was that the
pipeline should not be tied to any single vendor. Langfuse is self-hostable,
takes traces from things that are not LangChain, and its managed offering has
an EU region - which matters for the same reason the Bedrock region is pinned
in providers.py. The cost is an explicit callback handler instead of an
implicit one, which this file is.

**What tracing adds that the eval harness does not already have.** The sweep
records latency and characters of context, both measured locally. It cannot see
token counts or money, because those are facts the provider returns and nothing
here was reading them. Cost per answer is the number that decides whether a
configuration is affordable at volume, and until now this repo has been using
context length as a proxy for it. See docs/09-tracing.md.

Configuration (see .env.example):

    LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST
"""

import os

from dotenv import load_dotenv

load_dotenv()

# Both keys must be present. A public key alone is a half-configured state that
# would otherwise fail inside the callback on the first LLM call, which is a
# confusing place to learn about it.
_REQUIRED = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")

_handler = None
_checked = False


def enabled():
    """True when both Langfuse keys are set."""
    return all(os.environ.get(name) for name in _REQUIRED)


def callbacks():
    """Return LangChain callbacks: one Langfuse handler, or none.

    The handler is built once and reused. Constructing one per request would
    open a fresh client per call, and the batching that keeps tracing off the
    critical path only works if the client outlives the request.

    An import or construction failure degrades to no tracing with a printed
    warning rather than raising. Tracing is observability, not function: a
    broken telemetry backend must not take the pipeline down with it.
    """
    global _handler, _checked

    if not enabled():
        return []

    if not _checked:
        _checked = True
        try:
            from langfuse.langchain import CallbackHandler

            _handler = CallbackHandler()
        except Exception as exc:  # pragma: no cover - environment problem
            print(f"tracing disabled: {type(exc).__name__}: {exc}")
            _handler = None

    return [_handler] if _handler else []


def flush():
    """Send anything still buffered. Call before a short-lived process exits.

    The SDK batches in a background thread, so a script that finishes quickly
    can exit with traces still queued - the failure mode being an eval run that
    completed and reported nothing.
    """
    if not enabled():
        return
    try:
        from langfuse import get_client

        get_client().flush()
    except Exception as exc:  # pragma: no cover
        print(f"tracing flush failed: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    if not enabled():
        raise SystemExit(
            "Langfuse not configured. Set LANGFUSE_PUBLIC_KEY and "
            "LANGFUSE_SECRET_KEY in .env (see .env.example)."
        )
    print(f"host: {os.environ.get('LANGFUSE_HOST', 'https://cloud.langfuse.com')}")
    print(f"callbacks: {callbacks()}")
    flush()
    print("ok")
