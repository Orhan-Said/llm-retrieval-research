"""The judge's connections: an OpenAI client pinned to OpenAI and metered per
metric, and the local embedding model that answer_relevancy uses, one call at a time.

Why the client is pinned: openai 3.66.0 reads OPENAI_BASE_URL and
OPENAI_CUSTOM_HEADERS (and OPENAI_ORG_ID, OPENAI_PROJECT_ID) from the environment
in the client's constructor (.venv/.../openai/lib/_client_auth.py lines 203-206,
227-228 and 236-251 for the sync client; 669-672, 694 and 702 for the async one). A gateway
exported in the shell for other work would then receive the OpenAI key and every
graded answer and context, and serve whatever model it maps to the judge's name.
Passing base_url only fixes the first: headers from OPENAI_CUSTOM_HEADERS are
merged under explicit default_headers, not replaced. So the client is built with
those variables hidden, and the key comes from .env first (lrr.keys), like the
generator's.

Why the embeddings are serialised: ragas 0.4.4 runs each local encode through
run_sync_in_async, which starts a new ThreadPoolExecutor per call
(ragas/embeddings/huggingface_provider.py:97-102 and 152-163,
ragas/embeddings/utils.py:73-86). With several rows in flight, one
SentenceTransformer would run encodes from several threads at once, which the
generation side avoids for the same models (Bench.local in lrr.arms.base).
"""

from __future__ import annotations

import contextvars
import json
import threading
import typing as t
from dataclasses import dataclass

import httpx2 as httpx
from openai import AsyncOpenAI
from ragas.embeddings import HuggingFaceEmbeddings

from lrr.egress import quiet
from lrr.keys import api_key, hidden_from_env
from lrr.prices import cost

OPENAI_URL = "https://api.openai.com/v1"
# Read by the OpenAI client's constructor; none of them may come from the shell.
SHELL_SETTINGS = ("OPENAI_BASE_URL", "OPENAI_CUSTOM_HEADERS", "OPENAI_ORG_ID",
                  "OPENAI_PROJECT_ID", "OPENAI_ADMIN_KEY", "OPENAI_WEBHOOK_SECRET")


@dataclass
class Usage:
    calls: int = 0
    fresh_input: int = 0
    cached_input: int = 0
    output: int = 0

    def add(self, body: dict) -> None:
        usage = body.get("usage") or {}
        prompt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
        cached = int(details.get("cached_tokens") or 0)
        self.calls += 1
        self.fresh_input += prompt - cached
        self.cached_input += cached
        self.output += int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)

    def usd(self, model: str) -> float:
        return cost(model, self.fresh_input, self.cached_input, 0, self.output)


# Which Usage the request in flight belongs to. Tasks that Ragas starts inherit it.
METER: contextvars.ContextVar[Usage | None] = contextvars.ContextVar("meter", default=None)


async def _count_tokens(response: httpx.Response) -> None:
    """httpx response hook: add the usage the API reported to the current meter."""
    meter = METER.get()
    if meter is None or response.status_code != 200:
        return
    await response.aread()
    try:
        meter.add(json.loads(response.content))
    except (ValueError, AttributeError):
        pass  # a body that is not a JSON object reported no usage


def metered_client(transport: httpx.AsyncBaseTransport | None = None) -> AsyncOpenAI:
    quiet()  # no Ragas usage events and no tracing, whatever the shell asks for
    http = httpx.AsyncClient(event_hooks={"response": [_count_tokens]}, transport=transport,
                             timeout=120)
    with hidden_from_env(SHELL_SETTINGS):
        return AsyncOpenAI(api_key=api_key("OPENAI_API_KEY"), base_url=OPENAI_URL,
                           http_client=http, max_retries=6)


class SerialEmbeddings(HuggingFaceEmbeddings):
    """Ragas' local HuggingFace embeddings, with one encode at a time."""

    def _setup_local_model(self) -> None:
        self._encode_lock = threading.Lock()
        super()._setup_local_model()

    def _embed_text_local(self, text: str, **kwargs: t.Any) -> list[float]:
        with self._encode_lock:
            return super()._embed_text_local(text, **kwargs)

    def _embed_texts_local(self, texts: list[str], **kwargs: t.Any) -> list[list[float]]:
        with self._encode_lock:
            return super()._embed_texts_local(texts, **kwargs)
