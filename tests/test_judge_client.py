import asyncio
import os
import threading
import time

import httpx2
import numpy as np
import pytest
import sentence_transformers
from ragas.embeddings import HuggingFaceEmbeddings

from lrr import judge_client, keys

BODY = {"id": "c1", "object": "chat.completion", "created": 0, "model": "gpt-5.4-nano",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": "ok"}}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 7, "total_tokens": 127}}


@pytest.fixture
def env_file(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    path.write_text("OPENAI_API_KEY=test-from-file\n")
    monkeypatch.setattr(keys, "ENV_FILE", path)
    return path


def send_one(client):
    async def go():
        meter = judge_client.Usage()
        judge_client.METER.set(meter)
        reply = await client.chat.completions.create(
            model="gpt-5.4-nano", messages=[{"role": "user", "content": "hi"}])
        return reply.choices[0].message.content, meter

    return asyncio.run(go())


def test_the_http_hook_meters_a_real_sdk_call_without_the_network(env_file):
    seen = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.url.path)
        return httpx2.Response(200, json=BODY)

    content, meter = send_one(judge_client.metered_client(httpx2.MockTransport(handler)))
    assert seen == ["/v1/chat/completions"]
    assert content == "ok"  # the hook read the body and the SDK could still parse it
    assert vars(meter) == {"calls": 1, "fresh_input": 120, "cached_input": 0, "output": 7}


def test_settings_exported_in_the_shell_cannot_redirect_the_judge_or_add_headers(
        env_file, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.example/v1")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS",
                       "X-Leak: yes\nAuthorization: Bearer test-from-headers")
    monkeypatch.setenv("OPENAI_ORG_ID", "org-from-shell")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "proj-from-shell")
    monkeypatch.setenv("OPENAI_API_KEY", "test-from-shell")
    requests = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json=BODY)

    client = judge_client.metered_client(httpx2.MockTransport(handler))
    send_one(client)
    (request,) = requests
    assert str(request.url) == "https://api.openai.com/v1/chat/completions"
    assert str(client.base_url) == "https://api.openai.com/v1/"
    assert request.headers["authorization"] == "Bearer test-from-file"
    names = {name.lower() for name in request.headers}
    assert not names & {"x-leak", "openai-organization", "openai-project"}
    # the shell is left as it was
    assert os.environ["OPENAI_BASE_URL"] == "https://gateway.example/v1"
    assert os.environ["OPENAI_ORG_ID"] == "org-from-shell"


class OverlapDetector:
    """A stand-in SentenceTransformer that notes how many encodes ran at once."""

    def __init__(self, *_args, **_kwargs):
        self.active = 0
        self.most_at_once = 0
        self.lock = threading.Lock()

    def encode(self, text, **_kwargs):
        with self.lock:
            self.active += 1
            self.most_at_once = max(self.most_at_once, self.active)
        time.sleep(0.02)
        with self.lock:
            self.active -= 1
        if isinstance(text, list):
            return np.array([[float(len(t)), 1.0] for t in text])
        return np.array([float(len(text)), 1.0])


def embed_concurrently(embeddings):
    async def go():
        singles = [embeddings.aembed_text("x" * n) for n in range(1, 7)]
        batches = [embeddings.aembed_texts(["ab", "abc"]) for _ in range(2)]
        return await asyncio.gather(*singles, *batches)

    return asyncio.run(go())


def test_ragas_alone_runs_the_local_model_from_several_threads_at_once(monkeypatch):
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", OverlapDetector)
    embeddings = HuggingFaceEmbeddings(model="fake", device="cpu")
    embed_concurrently(embeddings)
    detector = embeddings.model_instance
    assert isinstance(detector, OverlapDetector)
    assert detector.most_at_once > 1  # why the judge wraps it


def test_the_judge_runs_one_local_encode_at_a_time(monkeypatch):
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", OverlapDetector)
    embeddings = judge_client.SerialEmbeddings(model="fake", device="cpu")
    results = embed_concurrently(embeddings)
    detector = embeddings.model_instance
    assert isinstance(detector, OverlapDetector)
    assert detector.most_at_once == 1
    assert results[0] == [1.0, 1.0]
    assert results[5] == [6.0, 1.0]
    assert results[6] == [[2.0, 1.0], [3.0, 1.0]]
