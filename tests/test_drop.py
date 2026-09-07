# Copyright (c) 2026 Mark Qvist - See LICENSE.md and README.md

"""
Deterministic verification of Session.drop_messages (/drop) behaviour:
structural integrity of tool exchanges, dry-run semantics, analyzer
reconciliation and pre-drop backup. No network access required.
"""

import os
import sys
import types
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from lc.context import ContextAnalyzer
from lc.session import Session


# ---------------------------------------------------------------------------
# Synthetic building blocks
# ---------------------------------------------------------------------------

S  = {"role": "system",    "content": "system"}           # 6 chars
U1 = {"role": "user",      "content": "u-one-msg"}        # 9 chars
A1 = {"role": "assistant", "content": "assistant-one"}    # 13 chars
U2 = {"role": "user",      "content": "user-two-msg"}     # 12 chars
A2 = {"role": "assistant", "content": "assistant-two"}    # 13 chars
U3 = {"role": "user",      "content": "user-three-msg"}   # 14 chars
U4 = {"role": "user",      "content": "user-four-msg"}    # 13 chars


def tc_assistant(ids, content=None):
    return {"role": "assistant",
            "content": content,
            "tool_calls": [{"id": cid, "type": "function",
                            "function": {"name": "Shell.exec", "arguments": "{}"}}
                           for cid in ids]}


def tool_result(call_id, content, name="Shell.exec"):
    return {"role": "tool", "tool_call_id": call_id, "name": name, "content": content}


class RecordingBackup:
    """Minimal context-shift-manager stand-in that records backup calls."""

    def __init__(self):
        self.calls = 0
        self.backup_path = Path("/tmp/lc-test-backup")

    def _create_backup(self):
        self.calls += 1
        return self.backup_path


def _session(conversation=None):
    """Real Session.drop_messages logic on a minimal, unpersisted instance."""
    session = Session.__new__(Session)
    session.session_id = "test-drop"
    session.turn_count = 0
    session.conversation = list(conversation) if conversation else [dict(S)]
    session.loaded_skills = []
    session.context_analyzer = ContextAnalyzer(session)
    session.context_shift_manager = None
    session.input_tokens = 0
    session.save = types.MethodType(lambda self: None, session)
    return session


def record(analyzer, usage, snapshot, session):
    """Record a turn and refresh the in-context baseline like
    Session.record_turn_usage does."""
    analyzer.session.conversation = list(snapshot)
    analyzer.record_turn(usage, snapshot)
    analyzer.session.input_tokens = usage.get("prompt_tokens", 0)
    analyzer.session.turn_count += 1


# ---------------------------------------------------------------------------
# Basic semantics
# ---------------------------------------------------------------------------

def test_drop_single_plain_message():
    session = _session([S, U1, A1])
    dropped = session.drop_messages(1)
    assert dropped == [A1]
    assert session.conversation == [S, U1]


def test_drop_defaults_to_one():
    session = _session([S, U1, A1])
    dropped = session.drop_messages()
    assert dropped == [A1]


def test_drop_n_plain_messages():
    session = _session([S, U1, A1, U2, A2])
    dropped = session.drop_messages(3)
    assert dropped == [A1, U2, A2]
    assert session.conversation == [S, U1]


def test_drop_system_prompt_preserved():
    session = _session([S, U1, A1])
    dropped = session.drop_messages(2)
    assert dropped == [U1, A1]
    assert session.conversation == [S]


def test_drop_invalid_n():
    session = _session([S, U1, A1])
    try:
        session.drop_messages(0)
        assert False, "n=0 must raise"
    except ValueError: pass

    try:
        session.drop_messages(99)
        assert False, "n > available must raise"
    except ValueError: pass


def test_drop_dry_run_does_not_mutate():
    conv = [S, U1, tc_assistant(["c1"]), tool_result("c1", "HUGE" * 1000)]
    session = _session(conv)
    original = list(session.conversation)

    candidates = session.drop_messages(1, dry_run=True)
    assert len(candidates) == 2                       # exchange fully expanded
    assert session.conversation == original           # untouched
    assert session.input_tokens == 0

    # The real drop then removes exactly the previewed candidates
    dropped = session.drop_messages(1)
    assert dropped == candidates
    assert session.conversation == [S, U1]


# ---------------------------------------------------------------------------
# Tool exchange integrity
# ---------------------------------------------------------------------------

def test_drop_tool_result_expands_to_assistant():
    conv = [S, U1, tc_assistant(["c1"]), tool_result("c1", "x" * 1000)]
    session = _session(conv)
    dropped = session.drop_messages(1)
    assert [m["role"] for m in dropped] == ["assistant", "tool"]
    assert session.conversation == [S, U1]


def test_drop_within_exchange_no_extra_expansion():
    conv = [S, U1, tc_assistant(["c1"]), tool_result("c1", "x" * 1000)]
    session = _session(conv)
    dropped = session.drop_messages(2)
    assert [m["role"] for m in dropped] == ["assistant", "tool"]
    assert session.conversation == [S, U1]


def test_drop_nested_exchanges_stops_at_boundary():
    conv = [S, U1, tc_assistant(["cA"]), tool_result("cA", "a"),
            tc_assistant(["cB"]), tool_result("cB", "b" * 1000)]
    session = _session(conv)
    dropped = session.drop_messages(1)
    assert [m["role"] for m in dropped] == ["assistant", "tool"]
    assert dropped[0]["tool_calls"][0]["id"] == "cB"
    # First exchange is retained, complete and valid
    assert session.conversation == [S, U1, tc_assistant(["cA"]), tool_result("cA", "a")]


def test_drop_parallel_tool_calls_expand_all_results():
    conv = [S, U1, tc_assistant(["cX", "cY"]), tool_result("cX", "x"),
            tool_result("cY", "Y" * 1000)]
    session = _session(conv)
    dropped = session.drop_messages(1)
    assert [m["role"] for m in dropped] == ["assistant", "tool", "tool"]
    assert session.conversation == [S, U1]


def test_drop_orphan_tool_drops_what_it_can():
    # Pre-malformed conversation: a tool result with no referencing assistant.
    # The drop removes the orphan and warns, but never touches the system.
    session = _session([S, U1, tool_result("orphan", "data")])
    dropped = session.drop_messages(1)
    assert dropped == [tool_result("orphan", "data")]
    assert session.conversation == [S, U1]


# ---------------------------------------------------------------------------
# Bookkeeping reconciliation
# ---------------------------------------------------------------------------

def test_drop_reconciles_analyzer_and_token_baseline():
    """Mirrors the documented test_context_analyzer arithmetic through turn 3
    (S=40, U1=60, A1=46, U2=43, A2=72, U3=77), then appends an unrecorded
    tool exchange and drops just the huge tool result. The expansion removes
    the assistant tool-call message too, and the analyzer must rebase onto
    the pruned conversation without ghost-counting."""
    session = _session([S, U1, A1, U2, A2, U3])
    analyzer = session.context_analyzer

    record(analyzer, {"prompt_tokens": 100, "completion_tokens": 20}, [S, U1], session)
    session.conversation = [S, U1, A1]
    record(analyzer, {"prompt_tokens": 190, "completion_tokens": 30}, [S, U1, A1, U2], session)
    session.conversation = [S, U1, A1, U2, A2]
    record(analyzer, {"prompt_tokens": 340, "completion_tokens": 40}, [S, U1, A1, U2, A2, U3], session)

    # Unrecorded tool exchange at the end: assistant tool call + huge result
    session.conversation += [tc_assistant(["c1"]), tool_result("c1", "y" * 1000)]
    session.input_tokens = 340
    assert len(session.conversation) == 8

    dropped = session.drop_messages(1)
    assert [m["role"] for m in dropped] == ["assistant", "tool"]

    # Conversation pruned back to the six recorded messages
    assert session.conversation == [S, U1, A1, U2, A2, U3]
    assert len(session.conversation) == 6

    # Tracked entries at/after the removal point are discarded; retained
    # indices are untouched and sum to the new in-context baseline.
    assert analyzer.get_message_token_count(5) == 77   # U3 still tracked
    assert analyzer.get_message_token_count(6) == 0    # removed index
    assert session.input_tokens == 40 + 60 + 46 + 43 + 72 + 77
    assert analyzer._last_conversation_length == 6
    assert analyzer._last_prompt_tokens == session.input_tokens

    # A subsequent estimate anchors on the rebased baseline, adding only
    # genuinely new messages (no ghost-counting of the dropped exchange).
    session.conversation.append(U4)
    assert analyzer.estimate_current_tokens(session.conversation) == \
        session.input_tokens + analyzer._estimate_message_tokens(U4)


def test_drop_reconciles_loaded_skills():
    load_msg = tc_assistant(["s1"])
    load_msg["tool_calls"] = [{"id": "s1", "type": "function",
                               "function": {"name": "skills.load_skill",
                                            "arguments": '{"name": "docs"}'}}]
    conv = [S, U1, load_msg, tool_result("s1", "skill docs", name="skills.load_skill")]
    session = _session(conv)
    session.loaded_skills = ["docs"]
    session.drop_messages(1)
    assert session.loaded_skills == []


# ---------------------------------------------------------------------------
# Backup
# ---------------------------------------------------------------------------

def test_drop_creates_backup_before_mutation():
    session = _session([S, U1, A1])
    backup = RecordingBackup()
    session.context_shift_manager = backup

    session.drop_messages(1)

    assert backup.calls == 1
    assert session.conversation == [S, U1]


def test_drop_dry_run_does_not_backup():
    session = _session([S, U1, A1])
    backup = RecordingBackup()
    session.context_shift_manager = backup

    session.drop_messages(1, dry_run=True)

    assert backup.calls == 0
    assert len(session.conversation) == 3


def test_drop_backup_failure_is_non_fatal():
    class BrokenBackup:
        def _create_backup(self):
            raise OSError("disk full")

    session = _session([S, U1, A1])
    session.context_shift_manager = BrokenBackup()

    dropped = session.drop_messages(1)   # must not raise
    assert dropped == [A1]
    assert session.conversation == [S, U1]


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"\nAll {len(tests)} tests passed")
