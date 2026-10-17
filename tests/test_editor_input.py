# Tests for the inline editor's escape-sequence consumption: the editor is
# the last line of defence against terminal query responses that arrive
# after the startup probes have finished reading. Covers:
#
#   - complete CSI sequences are consumed to their final byte, never
#     partially: cursor reports, DA1 and cell-size replies are swallowed
#     whole and produce no buffer insertions
#   - the exact response burst from the leak regression (kitty APC + cell
#     size + DA1) is fully consumed across reads, leaving zero characters
#   - OSC/APC strings are consumed to BEL or ST
#   - known keys still work: arrows, home/end, delete, ctrl+arrow, SS3,
#     Alt+Enter
#   - Alt+printable consumes both bytes and does not leak the character

import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lc.editor import InlineEditor, KeyType


def editor_with_input(data: str) -> InlineEditor:
    # Construct without __init__: the escape parser only reads sys.stdin
    editor = object.__new__(InlineEditor)
    return editor


def read_keys(data: str):
    # Feed raw bytes through the real input dispatch (_read_key consumes the
    # ESC, then delegates to the escape parser) until input is exhausted;
    # returns (key_types, leftover_input)
    editor = editor_with_input(data)
    keys = []
    stdin = io.StringIO(data)
    old = sys.stdin
    sys.stdin = stdin
    try:
        try:
            while True:
                key = editor._read_key()
                if stdin.tell() == 0: break
                keys.append(key.type)
                if stdin.tell() >= len(data): break
        except Exception:
            pass
    finally:
        sys.stdin = old
    return keys, stdin.read()


def first_key(data: str) -> KeyType:
    editor = editor_with_input(data)
    old = sys.stdin
    sys.stdin = io.StringIO(data)
    try:
        return editor._read_key().type
    finally:
        sys.stdin = old




##############################
# Response swallowing        #
##############################

def test_csi_cursor_report_swallowed():
    assert first_key("\x1b[23;1R") == KeyType.UNKNOWN


def test_csi_da1_swallowed():
    assert first_key("\x1b[?62;52;c") == KeyType.UNKNOWN


def test_csi_cell_size_swallowed():
    assert first_key("\x1b[4;31;14t") == KeyType.UNKNOWN


def test_apc_kitty_response_swallowed():
    assert first_key("\x1b_Gi=31;OK\x1b\\") == KeyType.UNKNOWN


def test_leak_burst_fully_consumed():
    # The exact burst from the regression report: after three parser calls
    # (kitty APC, cell-size CSI, DA1 CSI) nothing may remain to be inserted
    # at the prompt
    burst = "\x1b_Gi=31;OK\x1b\\\x1b[4;31;14t\x1b[?62;52;c"
    keys, leftover = read_keys(burst)
    assert keys == [KeyType.UNKNOWN, KeyType.UNKNOWN, KeyType.UNKNOWN]
    assert leftover == ""


##############################
# Known keys                 #
##############################

def test_arrows_still_work():
    assert first_key("\x1b[A") == KeyType.UP
    assert first_key("\x1b[B") == KeyType.DOWN
    assert first_key("\x1b[C") == KeyType.RIGHT
    assert first_key("\x1b[D") == KeyType.LEFT


def test_home_end_delete():
    assert first_key("\x1b[H") == KeyType.HOME
    assert first_key("\x1b[F") == KeyType.END
    assert first_key("\x1b[1~") == KeyType.HOME
    assert first_key("\x1b[4~") == KeyType.END
    assert first_key("\x1b[3~") == KeyType.DELETE


def test_ctrl_arrows():
    assert first_key("\x1b[1;5C") == KeyType.WORD_RIGHT
    assert first_key("\x1b[1;5D") == KeyType.WORD_LEFT


def test_ss3_home_end():
    assert first_key("\x1bOH") == KeyType.HOME
    assert first_key("\x1bOF") == KeyType.END


def test_alt_enter_submits():
    assert first_key("\x1b\r") == KeyType.SUBMIT
    assert first_key("\x1b\n") == KeyType.SUBMIT


def test_alt_printable_consumes_both_bytes():
    # Alt+x: UNKNOWN, and the x is consumed - not leaked as a character
    keys, leftover = read_keys("\x1bx")
    assert keys == [KeyType.UNKNOWN]
    assert leftover == ""


def test_unknown_csi_not_leaked():
    # A recognised-introducer CSI with unknown final byte: consumed whole
    keys, leftover = read_keys("\x1b[200~")
    assert keys == [KeyType.UNKNOWN]
    assert leftover == ""


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
