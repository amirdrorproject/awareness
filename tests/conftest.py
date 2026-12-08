"""Shared fakes for the beta tests.

The default tests run offline: Supabase is switched off (no env vars, so
prompts fall back to their files and nothing is saved), and Anthropic is
replaced by a fake client that records what the agent was sent. Tests marked
`live` read the real Supabase and only run with RUN_LIVE_TESTS=1.
"""

import os
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import api.index
import api.library


class FakeMessages:
    """Stands in for client.beta.messages: records every request and answers
    with a fixed text reply."""

    def __init__(self, reply_text: str, tool_use: dict | None = None):
        self.reply_text = reply_text
        # If set, the first response calls this tool ({"name", "input"}).
        self.tool_use = tool_use
        self.requests: list[dict] = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        if self.tool_use and len(self.requests) == 1:
            block = SimpleNamespace(type="tool_use", id="toolu_1", **self.tool_use)
            return SimpleNamespace(
                content=[block],
                stop_reason="tool_use",
                model=kwargs["model"],
                usage=SimpleNamespace(
                    input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0
                ),
            )
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=self.reply_text)],
            stop_reason="end_turn",
            model=kwargs["model"],
            usage=SimpleNamespace(
                input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0
            ),
        )


class FakeParse:
    """Stands in for client.messages (structured calls: observer, turn log):
    records every request and returns `output` as the parsed result."""

    def __init__(self, output=None):
        self.output = output
        self.requests: list[dict] = []

    def parse(self, **kwargs):
        self.requests.append(kwargs)
        return SimpleNamespace(
            parsed_output=self.output,
            stop_reason="end_turn",
            model=kwargs["model"],
            usage=SimpleNamespace(
                input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0
            ),
        )


class FakeAnthropic:
    def __init__(self, reply_text: str = "", parsed_output=None, tool_use: dict | None = None):
        self.beta = SimpleNamespace(messages=FakeMessages(reply_text, tool_use))
        self.messages = FakeParse(parsed_output)


def pytest_collection_modifyitems(config, items):
    if os.environ.get("RUN_LIVE_TESTS") == "1":
        return
    skip = pytest.mark.skip(reason="live test: set RUN_LIVE_TESTS=1 to read the real Supabase")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def offline(monkeypatch):
    """No Supabase, a dummy Anthropic key, and Pinecone that fails if touched."""
    for name in ("SUPABASE_URL", "SUPABASE_SECRET_KEY", "PINECONE_API_KEY", "PINECONE_INDEX_NAME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    def no_pinecone(*args, **kwargs):
        raise AssertionError("The chat path must not touch Pinecone (the career agent's index).")

    monkeypatch.setattr(api.index, "Pinecone", no_pinecone)
    monkeypatch.setattr(api.library, "Pinecone", no_pinecone)


@pytest.fixture
def chat(offline, monkeypatch):
    """Posts to /api/chat with a fake Anthropic client. Returns (response json,
    the requests the agent sent to Claude)."""
    client = TestClient(api.index.app)

    def post(tool_use: dict | None = None, **body):
        fake = FakeAnthropic("מה התפקיד שלך?", tool_use=tool_use)
        monkeypatch.setattr(api.index.anthropic, "Anthropic", lambda **kwargs: fake)
        body.setdefault("messages", [{"role": "user", "content": "היי"}])
        response = client.post("/api/chat", json=body)
        assert response.status_code == 200, response.text
        return response.json(), fake.beta.messages.requests

    return post
