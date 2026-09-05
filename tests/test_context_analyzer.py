# Copyright (c) 2026 Mark Qvist - See LICENSE.md and README.md

"""
Deterministic verification of ContextAnalyzer / ContextShiftManager
arithmetic and bookkeeping, using synthetic session data with exact
expected values. No network access required.

These tests encode the *current* implementation behaviour precisely, so
that (a) regressions are caught, and (b) known inconsistencies (documented
inline) are pinned down with concrete numbers for evaluation.
"""

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from lc.context import ContextAnalyzer, ContextShiftManager


# ---------------------------------------------------------------------------
# Synthetic session
# ---------------------------------------------------------------------------

# Fixed messages with known character counts
S  = {"role": "system",    "content": "system"}           # 6 chars
U1 = {"role": "user",      "content": "u-one-msg"}        # 9 chars
A1 = {"role": "assistant", "content": "assistant-one"}    # 13 chars
U2 = {"role": "user",      "content": "user-two-msg"}     # 12 chars
A2 = {"role": "assistant", "content": "assistant-two"}    # 13 chars
U3 = {"role": "user",      "content": "user-three-msg"}   # 14 chars
A3 = {"role": "assistant", "content": "assistant-three"}  # 15 chars
U4 = {"role": "user",      "content": "user-four-msg"}    # 13 chars

FULL_CONV = [S, U1, A1, U2, A2, U3, A3]


def message_chars(msg):
    return len(msg["content"])


class FakeConfig:
    def __init__(self, limit=128000, factor=0.35):
        self.path = Path(tempfile.mkdtemp())
        self.model = {"context_limit": limit, "context_shift_factor": factor}


class FakeSession:
    def __init__(self, session_id="test-session-0001", limit=128000, factor=0.35):
        self.session_id = session_id
        self.turn_count = 0
        self.conversation = []
        self.input_tokens = 0
        self.config = FakeConfig(limit=limit, factor=factor)
        self.context_analyzer = None
        self.context_shift_manager = None
        self.loaded_skills = []

    def get_model_config(self, name=None):
        return self.config.model

    def _context_limit(self):
        return self.config.model.get("context_limit", 128000)

    def rebuild_loaded_skills(self):
        pass


def make_analyzer(session=None):
    session = session or FakeSession()
    return ContextAnalyzer(session)


def record(analyzer, usage, snapshot):
    """Record a turn and bump the session turn counter like Session.execute does."""
    analyzer.session.conversation = list(snapshot)
    bd = analyzer.record_turn(usage, snapshot)
    # Mirror Session.record_turn_usage: the current in-context baseline is
    # refreshed from the recorded prompt on every turn.
    analyzer.session.input_tokens = usage.get("prompt_tokens", 0)
    analyzer.session.turn_count += 1
    return bd


def first_by_index(bd):
    """Per-index map with FIRST-match wins, mirroring
    ContextAnalyzer.get_message_token_count semantics. A breakdown can hold
    two entries for one index (proportional delta + completion attribution);
    the completion entry is shadowed by the delta entry."""
    result = {}
    for m in bd.message_tokens:
        if m.index not in result:
            result[m.index] = m.estimated_tokens
    return result


# ---------------------------------------------------------------------------
# Heuristic estimation
# ---------------------------------------------------------------------------

def test_estimate_message_tokens_text():
    analyzer = make_analyzer()
    assert analyzer._estimate_message_tokens({"role": "user", "content": "hello"}) == 3  # (5+10)/4
    assert analyzer._estimate_message_tokens({"role": "user", "content": ""}) == 2       # (0+10)/4 = 2.5 -> 2
    assert analyzer._estimate_message_tokens({"role": "user", "content": "x" * 400}) == 102  # (400+10)/4


def test_estimate_message_tokens_multimodal_token_allowances():
    """Multimodal media parts contribute token-level allowances applied
    AFTER the character-to-token conversion.

    Text chars (3) + overhead(10) => int(13/4) = 3, then + token allowance:
    image 300, video 2000, audio 1000.
    """
    analyzer = make_analyzer()

    image_msg = {"role": "user", "content": [
        {"type": "text", "text": "img"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}
    video_msg = {"role": "user", "content": [
        {"type": "text", "text": "vid"},
        {"type": "input_video", "input_video": {"data": "base64stuff"}}]}
    audio_msg = {"role": "user", "content": [
        {"type": "text", "text": "aud"},
        {"type": "input_audio", "input_audio": {"data": "base64stuff"}}]}

    assert analyzer._estimate_message_tokens(image_msg) == 3 + analyzer.IMAGE_TOKENS   # 303
    assert analyzer._estimate_message_tokens(video_msg) == 3 + analyzer.VIDEO_TOKENS   # 2003
    assert analyzer._estimate_message_tokens(audio_msg) == 3 + analyzer.AUDIO_TOKENS   # 1003

    # Plain text unaffected by the allowance logic
    assert analyzer._estimate_message_tokens({"role": "user", "content": "hello"}) == 3

    # Multiple image parts each contribute their allowance
    two_images = {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBBB"}}]}
    assert analyzer._estimate_message_tokens(two_images) == 2 + 2 * analyzer.IMAGE_TOKENS  # 602


def test_record_turn_multimodal_attribution_weights_media_parts():
    """Media parts carry token-equivalent character weight in the
    proportional distribution, so image-bearing messages receive a share of
    the prompt delta proportional to their real cost rather than ~zero.

    Weight of an image part = IMAGE_TOKENS * CHARS_PER_TOKEN = 1200 chars.
    """
    analyzer = make_analyzer()
    session = analyzer.session

    # Baseline + one intermediate turn so multimodal messages are "new" later
    record(analyzer, {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}, [S, U1])
    session.conversation = [S, U1, A1]
    record(analyzer, {"prompt_tokens": 150, "completion_tokens": 10, "total_tokens": 160}, [S, U1, A1])

    text_msg = {"role": "user", "content": "x" * 100}
    image_tool = {"role": "tool", "tool_call_id": "t1", "name": "View.image", "content": [
        {"type": "text", "text": "Image: photo.png"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}

    bd = analyzer.record_turn({"prompt_tokens": 450, "completion_tokens": 10, "total_tokens": 460},
                              [S, U1, A1, image_tool, text_msg])
    session.turn_count += 1

    by_index = first_by_index(bd)
    # new messages: image_tool@3, text_msg@4; delta = 300
    # weights: image_tool = 16 text chars + 1200 image = 1216; text_msg = 100
    assert by_index[3] == 285
    assert by_index[4] == 14

    # Same but with an image-only message (no text part at all), on a fresh
    # analyzer to keep new-message detection clean:
    analyzer2 = make_analyzer()
    record(analyzer2, {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}, [S, U1])
    record(analyzer2, {"prompt_tokens": 150, "completion_tokens": 10, "total_tokens": 160}, [S, U1, A1])

    image_only = {"role": "tool", "tool_call_id": "t2", "name": "View.image", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}
    bd2 = analyzer2.record_turn({"prompt_tokens": 450, "completion_tokens": 10, "total_tokens": 460},
                                [S, U1, A1, image_only, text_msg])

    by_index2 = first_by_index(bd2)
    # weights: image_only = 1200 (image part, 0 text); text_msg = 100
    assert by_index2[3] == 285
    assert by_index2[4] == 14


# ---------------------------------------------------------------------------
# record_turn distribution arithmetic
# ---------------------------------------------------------------------------

def test_record_turn_distribution_and_completion_shadowing():
    analyzer = make_analyzer()
    session = analyzer.session

    # Turn 1: snapshot [S, U1], prompt 100, completion 20
    bd1 = record(analyzer, {"prompt_tokens": 100, "completion_tokens": 20}, [S, U1])
    assert bd1.prompt_tokens == 100
    msgs1 = first_by_index(bd1)
    assert msgs1 == {0: 40, 1: 60}  # int(100*6/15), int(100*9/15)
    assert analyzer._last_conversation_length == 2
    assert analyzer._last_prompt_tokens == 100

    # After turn 1 the assistant reply is appended to the live conversation
    session.conversation = [S, U1, A1]

    # Turn 2: snapshot [S, U1, A1, U2], prompt 190, completion 30
    bd2 = record(analyzer, {"prompt_tokens": 190, "completion_tokens": 30}, [S, U1, A1, U2])
    msgs2 = first_by_index(bd2)
    # delta = 90 over new messages [A1@2 (13 chars), U2@3 (12 chars)]: int(90*13/25), int(90*12/25)
    assert msgs2[2] == 46
    assert msgs2[3] == 43
    msg2_list = [(m.index, m.role, m.estimated_tokens, m.is_estimated) for m in bd2.message_tokens]
    # Completion is attached to the LAST assistant in the snapshot = A1 (index 2),
    # appended after the delta entry for the same index.
    assert (2, "assistant", 30, False) in msg2_list
    assert len([m for m in bd2.message_tokens if m.index == 2]) == 2

    # NOTE/INCONSISTENCY (shadowing): get_message_token_count returns the FIRST
    # match across breakdowns, so the completion entry (30) is shadowed by the
    # delta entry (46) for the same index. Completion tokens of a turn never
    # surface in per-message counts; they are effectively counted one turn
    # late, as part of the next prompt delta.
    assert analyzer.get_message_token_count(2) == 46

    # Turn 3: snapshot [S, U1, A1, U2, A2, U3], prompt 340, completion 40
    session.conversation = [S, U1, A1, U2, A2]
    bd3 = record(analyzer, {"prompt_tokens": 340, "completion_tokens": 40}, [S, U1, A1, U2, A2, U3])
    msgs3 = first_by_index(bd3)
    # delta = 150 over [A2@4 (13), U3@5 (14)]: int(150*13/27), int(150*14/27)
    assert msgs3[4] == 72
    assert msgs3[5] == 77
    assert analyzer._last_conversation_length == 6
    assert analyzer._last_prompt_tokens == 340


def test_estimate_current_tokens_anchor_and_new_messages():
    analyzer = make_analyzer()
    session = analyzer.session

    # No history: pure heuristic
    assert analyzer.estimate_current_tokens([S, U1]) == \
        analyzer._estimate_message_tokens(S) + analyzer._estimate_message_tokens(U1)

    record(analyzer, {"prompt_tokens": 100, "completion_tokens": 20}, [S, U1])
    session.conversation = [S, U1, A1]

    # A3 appended (not yet recorded): estimate = anchor (100) + heuristic(A1)
    assert analyzer.estimate_current_tokens([S, U1, A1]) == 100 + 5  # (13+10)/4 = 5

    record(analyzer, {"prompt_tokens": 190, "completion_tokens": 30}, [S, U1, A1, U2])
    session.conversation = [S, U1, A1, U2, A2]

    # One new message since last record: anchor 190 + heuristic(A2) = 190 + 5
    assert analyzer.estimate_current_tokens([S, U1, A1, U2, A2]) == 190 + 5


# ---------------------------------------------------------------------------
# Context shift flow
# ---------------------------------------------------------------------------

def _build_shift_scenario(limit=350):
    """Build a session with three recorded turns and one unrecorded assistant
    reply, sized so that the next turn triggers a shift that retains the
    tracked user message U3 (index 5). Returns (session, analyzer, manager)."""
    session = FakeSession(limit=limit, factor=0.35)
    analyzer = ContextAnalyzer(session)
    session.context_analyzer = analyzer
    session.conversation = [S, U1, A1, U2, A2, U3]

    record(analyzer, {"prompt_tokens": 100, "completion_tokens": 20}, [S, U1])
    session.conversation = [S, U1, A1]
    record(analyzer, {"prompt_tokens": 190, "completion_tokens": 30}, [S, U1, A1, U2])
    session.conversation = [S, U1, A1, U2, A2]
    record(analyzer, {"prompt_tokens": 340, "completion_tokens": 40}, [S, U1, A1, U2, A2, U3])
    session.conversation = [S, U1, A1, U2, A2, U3, A3]

    manager = ContextShiftManager(session)
    session.context_shift_manager = manager
    return session, analyzer, manager


def test_shift_triggers_and_reconstructs_conversation():
    session, analyzer, manager = _build_shift_scenario(limit=350)

    # Pre-turn: user appends U4 -> conversation length 8
    session.conversation.append(U4)

    # Estimate: anchor 340 + heuristic(A3=6) + heuristic(U4=5) = 351 >= 350
    assert analyzer.estimate_current_tokens(session.conversation) == 351

    shifted, msg = session.context_shift_manager.perform_shift()
    assert shifted
    assert "removed 3 messages" in msg

    # First user message preserved, system preserved, notification inserted
    assert session.conversation[0] is S
    assert session.conversation[1] is U1
    assert session.conversation[2]["role"] == "user"
    assert "Context shifted" in session.conversation[2]["content"]
    # Retained messages: U3, A3, U4
    assert [m for m in session.conversation[3:]] == [U3, A3, U4]
    assert len(session.conversation) == 6

    # Notification content for first shift (removed range [2..5) contains
    # U2, a user message, so removed_turns counts 1)
    assert "[Context shifted: removed 3 messages (~161 tokens), 1 prior turns condensed.]" \
        in session.conversation[2]["content"]

    # Manager cumulative stats
    assert manager.shift_count == 1
    assert manager.cumulative_removed_messages == 3
    assert manager.cumulative_removed_tokens == 161
    assert manager.cumulative_removed_turns == 1  # U2 was in the removed range

    # input_tokens recalculated from coherent per-message values:
    # 40 (S) + 60 (U1) + heur(notif) + 77 (U3 tracked) + 6 (A3) + 5 (U4)
    notif_heur = analyzer._estimate_message_tokens(session.conversation[2])
    assert session.input_tokens == 40 + 60 + notif_heur + 77 + 6 + 5


def test_shift_indices_account_for_notification_offset():
    """After a shift the analyzer's per-message indices account for the
    notification message inserted into the new conversation. Retained
    messages keep tracked entries at their ACTUAL new positions, and the
    notification does not collide with any tracked entry.

    Concrete: pre-shift U3 has a tracked delta entry (77) at index 5. The
    shift removes [2..5) and inserts the notification at index 2, so U3
    lands at index 3. Its entry must move to 3 (5 - 3 + 1), not 2.
    """
    session, analyzer, manager = _build_shift_scenario(limit=350)
    session.conversation.append(U4)
    session.context_shift_manager.perform_shift()

    # New conversation: [S@0, U1@1, notification@2, U3@3, A3@4, U4@5]
    assert session.conversation[3] is U3
    notification = session.conversation[2]

    # The notification slot returns a heuristic for the notification itself,
    # not U3's tracked count.
    assert analyzer.get_message_token_count(2) == analyzer._estimate_message_tokens(notification)
    # U3 at its actual index returns its tracked (delta-derived) count.
    assert analyzer.get_message_token_count(3) == 77

    # recalculate_from_messages totals coherent per-message values:
    # 40 (S) + 60 (U1) + heur(notif) + 77 (U3) + 6 (A3) + 5 (U4)
    expected = 40 + 60 + analyzer._estimate_message_tokens(notification) + 77 + 6 + 5
    assert analyzer.recalculate_from_messages(session.conversation) == expected


def test_no_churn_after_shift_when_turn_records():
    """After a shift, the next turn records fresh usage (post-shift prompt),
    which replaces the stale pre-shift anchor. Without a record (e.g. a
    failed turn), the stale anchor would double-count retained messages."""
    session, analyzer, manager = _build_shift_scenario(limit=350)
    session.conversation.append(U4)
    shifted, _ = manager.perform_shift()
    assert shifted
    # Post-shift conversation: [S, U1, notif, U3, A3, U4]

    # Turn 4 model call happens with the shifted conversation; snapshot is
    # exactly the post-shift conversation. Prompt is smaller (200).
    record(analyzer, {"prompt_tokens": 200, "completion_tokens": 50}, list(session.conversation))
    session.conversation.append(A3) if False else None
    # Final assistant reply appended
    session.conversation.append({"role": "assistant", "content": "turn-four-reply"})

    # Next user turn
    session.conversation.append({"role": "user", "content": "user-five-msg"})

    estimate = analyzer.estimate_current_tokens(session.conversation)
    # anchor = 200 (fresh, post-shift), new since record = [final reply, user five]
    heur_reply = (15 + 10) // 4  # "turn-four-reply" is 15 chars
    heur_u5 = (13 + 10) // 4     # "user-five-msg" is 13 chars
    assert estimate == 200 + heur_reply + heur_u5
    # Should not trigger an immediate second shift for a 350 limit
    assert not manager.should_shift(estimate)


def test_no_reshift_after_shift_without_record():
    """Regression: after a shift, an estimate made before any new turn record
    (interjection, interrupt, resume) must anchor on the recalculated
    in-context size, not the stale pre-shift recorded prompt. Previously this
    caused the shift manager to re-engage on every subsequent message,
    eradicating the remaining context."""
    session, analyzer, manager = _build_shift_scenario(limit=350)
    session.conversation.append(U4)
    shifted, _ = manager.perform_shift()
    assert shifted

    # No record_turn happens between the shift and the next message
    # (simulates an aborted/interjected turn after the shift).
    session.conversation.append({"role": "user", "content": "user-six-msg"})

    estimate = analyzer.estimate_current_tokens(session.conversation)
    # Anchored on the post-shift recalculated baseline plus only the new
    # message - not the stale pre-shift recorded prompt (340).
    assert estimate == session.input_tokens + analyzer._estimate_message_tokens(session.conversation[-1])
    assert estimate < 350
    assert not manager.should_shift(estimate)


def test_estimate_anchors_on_input_tokens_after_shift():
    """The pre-fix anchor (last recorded breakdown prompt_tokens) was stale
    after a shift; the current baseline must come from session.input_tokens,
    which is refreshed by both turn records and context shifts."""
    session, analyzer, manager = _build_shift_scenario(limit=350)
    session.conversation.append(U4)
    manager.perform_shift()

    pre_shift_anchor = 340  # last recorded prompt before the shift
    assert analyzer.turn_breakdowns[-1].prompt_tokens == pre_shift_anchor
    # Although the breakdown still carries the pre-shift value, the session
    # baseline has been recalculated to the reduced context.
    assert session.input_tokens < pre_shift_anchor

    # No record after shift; the estimate must NOT fall back onto the stale
    # breakdown anchor.
    session.conversation.append({"role": "user", "content": "user-six-msg"})
    estimate = analyzer.estimate_current_tokens(session.conversation)
    assert estimate < pre_shift_anchor
    assert not manager.should_shift(estimate)


def test_from_dict_clamps_desynced_length():
    """Sessions corrupted by the pre-fix length desynchronization (negative
    persisted last_conversation_length) must be repaired on load instead of
    ghost-counting messages in every estimate."""
    session, analyzer, _ = _build_shift_scenario(limit=100000)
    session.conversation = list(FULL_CONV)
    data = analyzer.to_dict()

    # Simulate the pre-fix corruption: negative persisted length.
    data["last_conversation_length"] = -52
    restored_session = FakeSession(session_id="resumed-corrupt", limit=100000)
    restored_session.conversation = list(FULL_CONV)
    restored = ContextAnalyzer.from_dict(restored_session, data)
    assert restored._last_conversation_length == len(FULL_CONV)  # repaired
    assert restored_session.input_tokens == restored.recalculate_from_messages(restored_session.conversation)

    restored_session.conversation.append(U4)
    estimate = restored.estimate_current_tokens(restored_session.conversation)
    # Baseline + only the genuinely new message - no ghost-counting.
    assert estimate == restored_session.input_tokens + restored._estimate_message_tokens(U4)
    assert estimate < 100000


def test_shift_under_limit_is_noop():
    session, analyzer, manager = _build_shift_scenario(limit=100000)
    session.conversation.append(U4)
    shifted, msg = manager.perform_shift()
    assert not shifted
    assert msg == ""
    assert manager.shift_count == 0
    assert len(session.conversation) == 8  # unchanged


def test_should_shift_boundaries():
    session = FakeSession(limit=1000, factor=0.35)
    manager = ContextShiftManager(session)
    assert not manager.should_shift(999)
    assert manager.should_shift(1000)
    assert manager.should_shift(1001)
    session.config.model["context_shift_factor"] = 0.0
    assert not manager.should_shift(100000)  # factor 0 disables shifting
    session.config.model["context_shift_factor"] = -1.0
    assert not manager.should_shift(100000)


# ---------------------------------------------------------------------------
# Session resume (serialization round-trip)
# ---------------------------------------------------------------------------

def test_from_dict_restores_last_conversation_length():
    """_last_conversation_length is persisted, so a resumed session does not
    treat the whole conversation as "new". Sessions without a token-stats
    baseline (input_tokens == 0) are repaired on load by measuring the
    restored conversation directly and rebasing the length tracker on it,
    so the first pre-turn estimate anchors on the true in-context size and
    only genuinely new messages are added."""
    session, analyzer, _ = _build_shift_scenario(limit=100000)
    session.conversation = list(FULL_CONV)

    data = analyzer.to_dict()
    assert isinstance(data, dict)
    assert data["last_conversation_length"] == 6  # last snapshot [S,U1,A1,U2,A2,U3]

    restored_session = FakeSession(session_id="resumed-0001", limit=100000)
    restored_session.conversation = list(FULL_CONV)
    restored = ContextAnalyzer.from_dict(restored_session, data)

    assert restored._last_prompt_tokens == 340
    assert restored._last_conversation_length == len(FULL_CONV)  # rebased on restore
    # Repaired baseline: direct measurement of the restored conversation
    # (S=40 + U1=60 + A1=46 + U2=43 + A2=72 + U3=77 + heur(A3)=6)
    assert restored_session.input_tokens == 344

    # Resume: user appends U4, shift check runs BEFORE any new record.
    restored_session.conversation.append(U4)
    estimate = restored.estimate_current_tokens(restored_session.conversation)

    # True context = repaired baseline (344) + only U4 is new
    true_context = restored_session.input_tokens + restored._estimate_message_tokens(U4)
    assert true_context == 349
    assert estimate == true_context  # no double-count/ghost of the full history

    # First post-resume record: the recorded snapshot is the model-call
    # state (the reply is appended to the conversation only afterwards).
    # A3 was rebased into the baseline, so the delta is attributed only to
    # genuinely new U4: delta = 380 - 340 = 40 over U4 (13 chars).
    snapshot = list(restored_session.conversation)  # excludes the reply
    bd = restored.record_turn({"prompt_tokens": 380, "completion_tokens": 25, "total_tokens": 405}, snapshot)
    by_index = first_by_index(bd)
    assert by_index[7] == 40  # only U4 is new
    # Completion tokens still attach to the last assistant in the snapshot
    # (A3@6), per the documented completion-shadowing semantics.
    assert by_index[6] == 25
    # System prompt and other old messages received no share of this delta
    assert 0 not in by_index


def test_from_dict_legacy_list_format_derives_length():
    """Legacy sessions (list-format context_analysis) restore
    _last_conversation_length from the highest tracked message index, and
    receive a repaired measurement baseline like any pre-token-stats
    session."""
    session, analyzer, _ = _build_shift_scenario(limit=100000)
    session.conversation = list(FULL_CONV)

    legacy = analyzer.to_dict()["turns"]  # old format: bare list of breakdowns
    assert isinstance(legacy, list)

    restored_session = FakeSession(session_id="resumed-0002", limit=100000)
    restored_session.conversation = list(FULL_CONV)
    restored = ContextAnalyzer.from_dict(restored_session, legacy)

    assert restored._last_prompt_tokens == 340
    assert restored._last_conversation_length == len(FULL_CONV)  # rebased on restore
    assert restored_session.input_tokens == 344  # repaired baseline

    restored_session.conversation.append(U4)
    estimate = restored.estimate_current_tokens(restored_session.conversation)
    assert estimate == restored_session.input_tokens + restored._estimate_message_tokens(U4)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"\nAll {len(tests)} tests passed")
