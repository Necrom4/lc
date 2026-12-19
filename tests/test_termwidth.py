# Tests for the terminal_size() resolution policy in the markdown renderer:
#
#   - ioctl on stdout wins over COLUMNS/LINES (stale env cannot override
#     the true window size of a tty)
#   - COLUMNS/LINES are consulted when the ioctl does not answer (pipes,
#     pagers, scripts)
#   - per-dimension fallback: an ioctl answer for one dimension is kept
#     even when the other falls through to the environment
#   - a zero (unset winsize, fresh pty) counts as unanswered
#   - 80x24 as last resort; invalid, zero and negative env values ignored
#   - the formatter/renderer accessors clamp to their usable minimums

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import lc.rendering.util as util
from lc.rendering.util import terminal_size
from lc.rendering.markdown import MarkdownFormatter, StreamingMarkdownRenderer
from lc.rendering import markdown as md


def set_env(monkeypatch, columns=None, lines=None):
    monkeypatch.delenv("COLUMNS", raising=False)
    monkeypatch.delenv("LINES", raising=False)
    if columns is not None: monkeypatch.setenv("COLUMNS", columns)
    if lines is not None:   monkeypatch.setenv("LINES", lines)


def stub_ioctl(monkeypatch, columns, lines):
    monkeypatch.setattr(util.os, "get_terminal_size",
                        lambda fd: os.terminal_size((columns, lines)))


def break_ioctl(monkeypatch):
    def raise_oserror(fd): raise OSError("not a tty")
    monkeypatch.setattr(util.os, "get_terminal_size", raise_oserror)


def test_ioctl_wins_over_stale_env(monkeypatch):
    set_env(monkeypatch, "80", "24")
    stub_ioctl(monkeypatch, 40, 12)
    assert terminal_size() == (40, 12)


def test_env_used_when_ioctl_silent(monkeypatch):
    set_env(monkeypatch, "100", "30")
    break_ioctl(monkeypatch)
    assert terminal_size() == (100, 30)


def test_per_dimension_mix(monkeypatch):
    # ioctl answers columns only (zero lines): env fills the gap
    set_env(monkeypatch, "80", "50")
    stub_ioctl(monkeypatch, 40, 0)
    assert terminal_size() == (40, 50)


def test_unset_winsize_falls_through(monkeypatch):
    set_env(monkeypatch, "120", "36")
    stub_ioctl(monkeypatch, 0, 0)      # fresh pty, unset winsize
    assert terminal_size() == (120, 36)


def test_last_resort_default(monkeypatch):
    set_env(monkeypatch)
    break_ioctl(monkeypatch)
    assert terminal_size() == (80, 24)


def test_invalid_env_values_ignored(monkeypatch):
    set_env(monkeypatch, "wide", "-40")   # non-integer columns, negative lines
    break_ioctl(monkeypatch)
    assert terminal_size() == (80, 24)


def test_zero_env_values_ignored(monkeypatch):
    set_env(monkeypatch, "0", "0")
    break_ioctl(monkeypatch)
    assert terminal_size() == (80, 24)


def test_formatter_clamps_minimum(monkeypatch):
    set_env(monkeypatch, "2", None)
    break_ioctl(monkeypatch)
    assert MarkdownFormatter()._get_terminal_width() == 4


def test_renderer_clamps_minimums(monkeypatch):
    set_env(monkeypatch, "1", "1")
    break_ioctl(monkeypatch)
    renderer = StreamingMarkdownRenderer(MarkdownFormatter(), sys.stdout)
    assert renderer._get_terminal_width() == 4
    assert renderer._get_terminal_height() == 3


def test_markdown_reexports_terminal_size():
    # The renderer keeps working through the shared resolver in util
    assert md.terminal_size is terminal_size
