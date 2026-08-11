"""One factory for chat models, so the pipeline does not know its provider.

    from providers import get_chat_model
    llm = get_chat_model("bedrock", "eu.anthropic.claude-sonnet-4-20250514-v1:0")

Three providers: `openai` (the default everywhere), `bedrock` (Amazon, via the
Converse API) and `azure` (Azure OpenAI, deployed through Azure AI Foundry).
Every one returns a plain LangChain `BaseChatModel`, so each consumer here keeps
piping it into an LCEL chain and nothing downstream changes.

**Generators only. Embeddings stay on OpenAI.** `chroma_db/` was built with
`text-embedding-3-large`; the question is embedded at query time and compared
against those vectors, so both sides have to live in the same vector space.
Swapping the embedding provider does not compare generators, it compares two
different indexes - and the repo's own rule is to vary one axis at a time.

Missing configuration raises here, at construction, naming the variable. The
alternative is an authentication error on the first question of an eval run
that has already spent money on the questions before it.

Credentials, all read from the environment (see .env.example):

    openai   OPENAI_API_KEY
    bedrock  AWS_DEFAULT_REGION, plus either
             AWS_BEARER_TOKEN_BEDROCK (a Bedrock API key - simplest), or
             AWS_ACCESS_KEY_ID + AWS_SECRET_ACCESS_KEY, or a ~/.aws profile
    azure    AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT, OPENAI_API_VERSION

Only the region is checked for Bedrock: boto3 accepts several credential
sources and picking one for the caller would be wrong. The region is different
- see the note in the bedrock branch.
"""

import os

from dotenv import load_dotenv

load_dotenv()

# (provider, model) rather than a bare model string: the pair is what identifies
# a generator now, and splitting them across two constants invites mismatches.
DEFAULT_PROVIDER = "openai"
DEFAULT_MODEL = "gpt-4o-mini"

PROVIDERS = ("openai", "bedrock", "azure")


def _require(*names):
    """Raise unless every named environment variable is set and non-empty."""
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        raise RuntimeError(
            f"Missing environment variable(s): {', '.join(missing)}. "
            "See the credentials note in src/providers.py."
        )


def get_chat_model(provider=DEFAULT_PROVIDER, model=DEFAULT_MODEL, temperature=0):
    """Return a chat model for `provider`, or raise before any call is made.

    temperature defaults to 0 for the same reason it does everywhere else here:
    the same context should produce the same answer twice, or the eval set is
    measuring sampling noise.

    Imports are inside the branches so that using one provider does not require
    the others' packages to be installed.
    """
    if provider == "openai":
        _require("OPENAI_API_KEY")
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, temperature=temperature)

    if provider == "bedrock":
        # Region is required explicitly rather than left to boto3's default
        # chain. Two reasons, and the first one changed under this project:
        # AWS retired the per-model, per-region access page in favour of
        # enabling serverless models automatically on first invocation, so an
        # unset region is no longer an access problem - but model *ranges* and
        # cross-region inference profile IDs are still regional, and where the
        # inference happens is a data-residency question worth being explicit
        # about rather than inheriting from a default.
        _require("AWS_DEFAULT_REGION")
        try:
            from langchain_aws import ChatBedrockConverse
        except ImportError as exc:  # pragma: no cover - environment problem
            raise RuntimeError(
                "bedrock provider needs langchain-aws: pip install langchain-aws"
            ) from exc

        # `model` must be the exact ID from the Bedrock console. Newer Claude
        # models are only reachable through a cross-region inference profile,
        # so the ID carries a region prefix (eu.anthropic..., us.anthropic...)
        # rather than the bare anthropic... one that appears in most blog posts.
        return ChatBedrockConverse(
            model=model,
            temperature=temperature,
            region_name=os.environ["AWS_DEFAULT_REGION"],
        )

    if provider == "azure":
        # `model` here is the *deployment* name chosen in Azure AI Foundry, not
        # the model name. They are frequently different, and naming the
        # deployment after the model is the cheapest way to avoid the confusion.
        _require("AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT", "OPENAI_API_VERSION")
        from langchain_openai import AzureChatOpenAI

        return AzureChatOpenAI(azure_deployment=model, temperature=temperature)

    raise ValueError(f"Unknown provider {provider!r}. Expected one of {PROVIDERS}.")


def describe(provider, model):
    """Short label for reports and logs, e.g. 'bedrock:claude-sonnet-4'."""
    return f"{provider}:{model}"


if __name__ == "__main__":
    # Phase 1 checkpoint: one cheap call per configured provider. Providers that
    # are not configured are reported and skipped rather than raising, so this
    # is runnable before all three accounts exist.
    import sys

    targets = [(DEFAULT_PROVIDER, DEFAULT_MODEL)]
    if len(sys.argv) > 2:
        targets = [(sys.argv[1], sys.argv[2])]

    for provider, model in targets:
        label = describe(provider, model)
        try:
            reply = get_chat_model(provider, model).invoke("Reply with the word: ok")
            print(f"{label}: {reply.content.strip()[:40]}")
        except Exception as exc:
            print(f"{label}: FAILED - {type(exc).__name__}: {exc}")
