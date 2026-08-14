# Copyright (c) 2026 Mark Qvist - See LICENSE.md and README.md

"""
Deterministic tests for the `--sessions` listing (`cli.list_sessions`).

Verifies: single name-or-ID column, 36-char render cap, no directory
column, column set/headers, and sort order. No network access required.
"""

import io
import os
import sys
import time
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from RNS.vendor import umsgpack as mp
from lc.cli import list_sessions
from lc.session import SessionManager


class FakeConfig:
    def __init__(self, path):
        self.path = path


def make_session_dir(sessions):
    """Write msgpack session files into a fresh temp dir. Returns the path.

    sessions: list of dicts with keys name, session_id, updated_at,
    message_count, total_tokens, working_dir.
    """
    tmp = Path(tempfile.mkdtemp())
    sessions_dir = tmp / "sessions"
    sessions_dir.mkdir()

    for i, s in enumerate(sessions):
        data = {
            "version": 1,
            "session_id": s.get("session_id", f"session-id-{i:036d}"),
            "name": s.get("name"),
            "created_at": s.get("updated_at", 0) - 100,
            "updated_at": s.get("updated_at", 0),
            "conversation": [{"role": "user", "content": f"msg {j}"}
                             for j in range(s.get("message_count", 0))],
            "stats": {"total_tokens": s.get("total_tokens", 0)},
            "working_dir": s.get("working_dir", "/some/dir"),
        }
        with open(sessions_dir / f"session_{i}.msgpack", "wb") as f:
            f.write(mp.packb(data))

    return tmp


def capture(config):
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = list_sessions(config)
    return rc, buf.getvalue().splitlines()


def test_empty_sessions_list():
    config = FakeConfig(Path(tempfile.mkdtemp()))
    rc, lines = capture(config)
    assert rc == 0
    assert lines == ["No sessions found."]


def test_headers_and_no_directory_column():
    config = FakeConfig(make_session_dir([
        {"name": "named", "session_id": "a" * 36, "updated_at": 100,
         "message_count": 3, "total_tokens": 12345},
    ]))
    rc, lines = capture(config)
    assert rc == 0
    header = lines[0]
    assert "Session" in header
    assert "Msgs" in header and "Tokens" in header and "Updated" in header
    # No leftover name/ID split and no directory column
    assert "Name" not in header and "ID" not in header and "Directory" not in header
    # Row has the name, not the ID
    assert "a" * 36 not in lines[2]
    assert "named" in lines[2]
    # Token count formatted with thousands separator
    assert "12,345" in lines[2]
    assert "/some/dir" not in "\n".join(lines)


def test_name_or_id_fallback():
    config = FakeConfig(make_session_dir([
        {"name": None, "session_id": "b" * 36, "updated_at": 200,
         "message_count": 1, "total_tokens": 0},
        {"name": "named-session", "session_id": "c" * 36, "updated_at": 100,
         "message_count": 2, "total_tokens": 0},
    ]))
    rc, lines = capture(config)
    assert rc == 0
    rows = [l for l in lines[2:] if l.strip()]
    # Newest first
    assert "b" * 36 in rows[0]      # unnamed -> full session ID
    assert "c" * 36 not in rows[0]
    assert "named-session" in rows[1]
    assert "c" * 36 not in rows[1]


def test_long_name_truncated_to_session_id_width():
    long_name = "X" * 80
    config = FakeConfig(make_session_dir([
        {"name": long_name, "session_id": "d" * 36, "updated_at": 300,
         "message_count": 1, "total_tokens": 0},
    ]))
    rc, lines = capture(config)
    row = lines[2]
    # Truncated to 35 chars + ellipsis = 36 (full session ID width)
    assert "…" in row
    assert row.startswith("X" * 35 + "…")
    assert len(row.split()[0]) == 36
    assert "d" * 36 not in row


def test_session_id_width_rendering():
    """The name/ID column occupies exactly 36 chars: short names are
    padded, full IDs fill it, nothing exceeds it."""
    config = FakeConfig(make_session_dir([
        {"name": "short", "session_id": "e" * 36, "updated_at": 400,
         "message_count": 0, "total_tokens": 0},
        {"name": None, "session_id": "f" * 36, "updated_at": 300,
         "message_count": 0, "total_tokens": 0},
    ]))
    rc, lines = capture(config)
    named_row = lines[2]
    id_row = lines[3]
    assert named_row[0:36] == "short".ljust(36)
    assert id_row[0:36] == "f" * 36
    assert len(named_row[0:36]) == 36
    assert len(id_row[0:36]) == 36


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"\nAll {len(tests)} tests passed")
