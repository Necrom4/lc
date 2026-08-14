# Copyright (c) 2026 Mark Qvist - See LICENSE.md and README.md

"""
Regression tests for streaming token usage accounting.

Covers three fixes:
  1. Streaming requests request `stream_options.include_usage`, so the
     OpenAI-compatible backend actually emits usage stats in the stream.
  2. `_stream_complete` captures the usage-bearing final chunk, which
     carries an empty `choices` array (llama.cpp shape).
  3. The agent aggregates usage across all model calls made during a
     single turn (tool-use turns make multiple sequential calls) into
     one per-turn record, with the conversation snapshot taken at the
     last model call.

All tests are self-contained and require no network access.
"""

import json
import sys
import os
import tempfile
from pathlib import Path

# Import from the source tree, not a potentially stale installation
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from unittest import mock

from lc.models.openai import OpenAIBackend
from lc.agent import Agent


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class FakeStreamResponse:
    """File-like object yielding SSE lines as bytes, like urllib's response."""

    def __init__(self, chunks):
        self._chunks = chunks

    def __iter__(self):
        for chunk in self._chunks:
            yield (chunk if isinstance(chunk, bytes) else chunk.encode("utf-8"))


class FakeBlockingResponse:
    def __init__(self, data):
        self._data = data

    def read(self):
        return json.dumps(self._data).encode("utf-8")


def make_backend(**overrides):
    cfg = {
        "base_url": "http://localhost:1234/v1",
        "model": "test-model",
        "api_key": "",
        "temperature": 0.0,
        "max_tokens": 64,
    }
    cfg.update(overrides)
    return OpenAIBackend(cfg)


def sse_line(obj):
    return f"data: {json.dumps(obj)}\n"


STREAM_CHUNK_COMMON = {"id": "chatcmpl-test", "object": "chat.completion.chunk",
                       "created": 0, "model": "test-model"}


# ---------------------------------------------------------------------------
# 1. Payload: streaming requests must set stream_options.include_usage
# ---------------------------------------------------------------------------

def test_streaming_payload_requests_include_usage():
    backend = make_backend()
    captured = {}

    def fake_urlopen(req, timeout=None):
        captured["request"] = req
        body = json.loads(req.data.decode("utf-8"))
        assert body["stream"] is True, "stream flag must be set when streaming"
        assert body["stream_options"] == {"include_usage": True}, \
            "streaming payload must request include_usage"
        return FakeStreamResponse([
            sse_line({**STREAM_CHUNK_COMMON, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}}]}),
            sse_line({**STREAM_CHUNK_COMMON, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
            sse_line({**STREAM_CHUNK_COMMON, "choices": [],
                      "usage": {"prompt_tokens": 11, "completion_tokens": 64, "total_tokens": 75}}),
            "data: [DONE]\n",
        ])

    with mock.patch("lc.models.openai.urllib.request.urlopen", side_effect=fake_urlopen):
        sink = mock.Mock()
        result = backend.complete(messages=[{"role": "user", "content": "hi"}],
                                  tools=None, chunk_callback=sink)
        assert "request" in captured, "request was not sent"
        assert result["usage"]["prompt_tokens"] == 11
        assert result["usage"]["completion_tokens"] == 64
        assert result["usage"]["total_tokens"] == 75
        assert result["message"]["content"] == "ok"


def test_blocking_payload_does_not_set_stream_options():
    backend = make_backend()
    captured = {}

    def fake_urlopen(req, timeout=None):
        captured["request"] = req
        body = json.loads(req.data.decode("utf-8"))
        assert body["stream"] is False, "stream flag must be false when blocking"
        assert "stream_options" not in body, "blocking payload must not set stream_options"
        return FakeBlockingResponse({
            "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 2, "total_tokens": 13},
        })

    with mock.patch("lc.models.openai.urllib.request.urlopen", side_effect=fake_urlopen):
        result = backend.complete(messages=[{"role": "user", "content": "hi"}],
                                  tools=None, chunk_callback=None)
        assert result["usage"]["total_tokens"] == 13


# ---------------------------------------------------------------------------
# 2. Stream parsing: usage-only final chunk has empty choices array
# ---------------------------------------------------------------------------

def test_stream_complete_captures_usage_with_empty_choices():
    """The llama.cpp usage chunk is `{"choices": [], "usage": {...}}`.

    It must be captured even though the choices guard skips chunks without
    choices, so the usage capture happens before that guard.
    """
    backend = make_backend()
    response = FakeStreamResponse([
        sse_line({**STREAM_CHUNK_COMMON, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hel"}}]}),
        sse_line({**STREAM_CHUNK_COMMON, "choices": [{"index": 0, "delta": {"content": "lo"}}]}),
        sse_line({**STREAM_CHUNK_COMMON, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
        sse_line({**STREAM_CHUNK_COMMON, "choices": [],
                  "usage": {"prompt_tokens": 11, "completion_tokens": 64, "total_tokens": 75}}),
        "data: [DONE]\n",
    ])

    chunks_seen = []
    def sink(kind, delta):
        chunks_seen.append((kind, delta))

    result = backend._stream_complete(response, sink)

    assert result["message"]["content"] == "Hello"
    assert result["usage"] == {"prompt_tokens": 11, "completion_tokens": 64, "total_tokens": 75}
    assert ("content", "Hel") in chunks_seen and ("content", "lo") in chunks_seen


def test_stream_complete_without_usage_chunk_returns_no_usage():
    """Servers that never emit usage must yield a result without a usage key."""

    backend = make_backend()
    response = FakeStreamResponse([
        sse_line({**STREAM_CHUNK_COMMON, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hi"}}]}),
        sse_line({**STREAM_CHUNK_COMMON, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
        "data: [DONE]\n",
    ])

    result = backend._stream_complete(response, mock.Mock())
    assert result["message"]["content"] == "Hi"
    assert "usage" not in result


# ---------------------------------------------------------------------------
# 3. Agent: per-turn aggregation across multiple model calls
# ---------------------------------------------------------------------------

class StubBackend:
    def __init__(self, responses):
        self.config = {"quirks": []}
        self.responses = list(responses)
        self.calls = 0

    def complete(self, messages, tools=None, chunk_callback=None):
        response = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return response


class FakeToolkit:
    gate_level = 0

    def __init__(self):
        self.tools = {"ping": {"name": "ping", "description": "Ping test", "parameters": {}}}
        self._schemas = {"ping": {"properties": {}}}
        self._gate_levels = {}

    def get_modality(self, method):
        return "text"

    def dispatch(self, tool_name, arguments, gate_level=None):
        return "pong"


class FakeControlPlane:
    stream_response = False

    def event_connecting(self): pass
    def event_finalize_stream(self): pass
    def event_thinking(self, d): pass
    def event_stream_chunk(self, d): pass
    def event_prepare_tool(self): pass
    def event_connected(self): pass
    def event_response(self, content, reasoning): pass
    def event_tool_call(self, name, args): pass
    def event_tool_result(self, result, modality): pass
    def event_gate_request(self, name, level, args): return True


class FakeConfig:
    quirks_path = Path(tempfile.mkdtemp())
    loading = {"user_quirks": False}


class FakeSession:
    def __init__(self):
        self.conversation = []
        self.control_plane = FakeControlPlane()
        self.loaded_skills = []
        self.config = FakeConfig()
        self.usage_records = []

    def record_turn_usage(self, usage, conversation=None):
        self.usage_records.append((usage, conversation))


def _make_agent(session, responses, toolkits=None):
    backend = StubBackend(responses)
    agent = Agent(session=session, model_backend=backend,
                  toolkits=toolkits or {}, gate_level=None)
    return agent, backend


def test_agent_aggregates_usage_across_tool_loop():
    """A tool-use turn makes two model calls; usage must be a single
    aggregated per-turn record with the last-call prompt snapshot."""
    responses = [
        {"message": {"role": "assistant", "content": "", "tool_calls": [
            {"id": "t1", "type": "function",
             "function": {"name": "Fake.ping", "arguments": "{}"}}]},
         "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}},
        {"message": {"role": "assistant", "content": "done"},
         "usage": {"prompt_tokens": 30, "completion_tokens": 12, "total_tokens": 42}},
    ]

    session = FakeSession()
    session.conversation.append({"role": "user", "content": "hi"})
    agent, backend = _make_agent(session, responses, toolkits={"Fake": FakeToolkit()})

    output = agent.run_turn("hi")

    assert output == "done"
    assert backend.calls == 2
    assert len(session.usage_records) == 1, "exactly one aggregated record per turn"

    usage, snapshot = session.usage_records[0]
    assert usage == {"prompt_tokens": 30, "completion_tokens": 17, "total_tokens": 47}, usage
    # Snapshot must be the last model call's prompt: tool messages present,
    # final assistant response not yet part of the conversation.
    assert [m["role"] for m in snapshot] == ["user", "assistant", "tool"]
    assert [m["role"] for m in session.conversation] == ["user", "assistant", "tool", "assistant"]
    # The final assistant message must NOT be in the recorded snapshot
    assert session.conversation[-1]["content"] == "done"


def test_agent_records_single_call_turn_unchanged():
    """A plain content turn (no tools) records its single call's usage as-is."""
    responses = [
        {"message": {"role": "assistant", "content": "hello"},
         "usage": {"prompt_tokens": 20, "completion_tokens": 3, "total_tokens": 23}},
    ]

    session = FakeSession()
    session.conversation.append({"role": "user", "content": "hi"})
    agent, backend = _make_agent(session, responses)

    output = agent.run_turn("hi")

    assert output == "hello"
    assert backend.calls == 1
    assert len(session.usage_records) == 1
    usage, snapshot = session.usage_records[0]
    assert usage == {"prompt_tokens": 20, "completion_tokens": 3, "total_tokens": 23}
    # Snapshot is the prompt as sent: only the user message
    assert [m["role"] for m in snapshot] == ["user"]


def test_agent_no_usage_no_record():
    """If the backend returns no usage at all, no record is written."""
    responses = [{"message": {"role": "assistant", "content": "hello"}}]

    session = FakeSession()
    session.conversation.append({"role": "user", "content": "hi"})
    agent, backend = _make_agent(session, responses)

    output = agent.run_turn("hi")

    assert output == "hello"
    assert backend.calls == 1
    assert session.usage_records == []


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"\nAll {len(tests)} tests passed")
