# Copyright (c) 2026 Mark Qvist - See LICENSE.md and README.md

"""
Deterministic tests for the token statistics display (config toggle,
formatting helpers, resume summary). No network access required.
"""

import io
import os
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from lc.session import Session
from lc.config import Config, DEFAULT_CONFIG


def make_fake_session(token_stats=True, total=143221, inp=139112, outp=4109,
                      limit=250000, name="resumed-01", turn_count=7,
                      tool_call_count=3):
    """Minimal session-like object exercising the display paths."""

    class FakeConfig:
        def __init__(self):
            self.display = {"token_stats": token_stats}
            self.path = Path(tempfile.mkdtemp())
            self.model = {"context_limit": limit}

    class FakeSession:
        CONTEXT_PREVIEW_MESSAGES = 4

        def __init__(self):
            self.session_id = "0123456789abcdef"
            self.session_name = name
            self.conversation = [
                {"role": "system", "content": "You are lc."},
                {"role": "user", "content": "First question"},
                {"role": "assistant", "content": "First answer"},
                {"role": "user", "content": "Second question"},
                {"role": "assistant", "content": "Second answer"},
            ]
            self.tool_call_count = tool_call_count
            self.turn_count = turn_count
            self.total_tokens = total
            self.input_tokens = inp
            self.output_tokens = outp
            self.working_dir = Path.cwd()
            self.config = FakeConfig()

        def get_model_config(self, model_name=None):
            return {"context_limit": limit}

    # Bind the real Session helpers so the fake exercises production code
    FakeSession._format_token_count = Session._format_token_count
    FakeSession._token_stats_line   = Session._token_stats_line
    FakeSession._context_limit      = Session._context_limit
    FakeSession._display_resume_context = Session._display_resume_context

    return FakeSession()


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def test_format_token_count():
    s = make_fake_session()
    assert s._format_token_count(0) == "0"
    assert s._format_token_count(512) == "512"
    assert s._format_token_count(999) == "999"
    assert s._format_token_count(1000) == "1K"
    assert s._format_token_count(89000) == "89K"
    assert s._format_token_count(250000) == "250K"
    assert s._format_token_count(1300000) == "1.3M"


def test_token_stats_line():
    from lc.planes import TTYRenderer

    s = make_fake_session(inp=89000, limit=250000)
    assert s._token_stats_line(formatting=False) == "89K/250K - 36%"
    # Default (terminal) formatting wraps the line in DIM
    assert s._token_stats_line() == f"{TTYRenderer.DIM}89K/250K - 36%{TTYRenderer.DIM}"

    s = make_fake_session(inp=512, limit=250000)
    assert s._token_stats_line(formatting=False) == "512/250K - 0%"

    # Missing configured limit falls back to 128000
    s = make_fake_session(inp=64000)
    s.config.model = {}
    s.get_model_config = lambda model_name=None: {}
    assert s._token_stats_line(formatting=False) == "64K/128K - 50%"

    # Zero input tokens -> 0% and "0"
    s = make_fake_session(inp=0, total=0, outp=0)
    assert s._token_stats_line(formatting=False) == "0/250K - 0%"


# ---------------------------------------------------------------------------
# Resume summary
# ---------------------------------------------------------------------------

def test_resume_summary_full_stats_when_enabled():
    s = make_fake_session(token_stats=True)
    buf = io.StringIO()
    with redirect_stdout(buf):
        s._display_resume_context()
    out = buf.getvalue()

    assert "Resuming Session: resumed-01..." in out
    assert " Messages: 4 | Tokens: 143,221 (139,112 in / 4,109 out) | Tools: 3 | Turns: 7" in out
    assert " Context: 139K/250K - 56%" in out  # round(139112/250000*100)


def test_resume_summary_tokens_omitted_when_disabled():
    s = make_fake_session(token_stats=False)
    buf = io.StringIO()
    with redirect_stdout(buf):
        s._display_resume_context()
    out = buf.getvalue()

    assert " Messages: 4 | Tools: 3 | Turns: 7" in out
    assert "Tokens:" not in out
    assert "Context:" not in out


def test_resume_summary_tokens_omitted_when_no_usage():
    # No recorded usage: token info is omitted entirely
    s = make_fake_session(token_stats=True, total=0, inp=0, outp=0)
    buf = io.StringIO()
    with redirect_stdout(buf):
        s._display_resume_context()
    out = buf.getvalue()

    assert " Messages: 4 | Tools: 3 | Turns: 7" in out
    assert "Tokens:" not in out
    assert "Context:" not in out


# ---------------------------------------------------------------------------
# Config integration (display.token_stats default and toggle)
# ---------------------------------------------------------------------------

def _load_config_with_display(display_lines: list):
    tmpdir = Path(tempfile.mkdtemp())
    config_text = DEFAULT_CONFIG
    # Replace the default [display] section body with the test variant
    lines = config_text.splitlines()
    out = []
    in_display = False
    written = False
    for line in lines:
        if line.strip() == "[display]":
            in_display = True
            out.append(line)
            continue
        if in_display:
            if line.startswith("[") or (line.strip() and not line.startswith("#") and not line.startswith(" ")):
                # Next section started
                in_display = False
            else:
                continue
            out.append(line)
            continue
        out.append(line)
    display_block = ["[display]"] + display_lines
    text = "\n".join(out).replace("token_stats = yes\n", "")
    # Insert the test display block at the [display] position
    text = text.replace("[display]", "\n".join(display_block), 1)
    (tmpdir / "config").write_text(text)
    return Config.load(tmpdir)


def test_token_stats_config_defaults_to_true():
    # Config without any token_stats entry gets the True default
    config = _load_config_with_display(["  # no token stats line"])
    assert config.display["token_stats"] is True


def test_token_stats_config_toggle_off():
    config = _load_config_with_display(["  token_stats = no"])
    assert config.display["token_stats"] is False


def test_token_stats_config_toggle_on_explicit():
    config = _load_config_with_display(["  token_stats = yes"])
    assert config.display["token_stats"] is True


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"\nAll {len(tests)} tests passed")
