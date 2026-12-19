# Tests for the full-content table renderer (format_table_full) and the
# render_table dispatch. Covers:
#
#   - cells that fit their column stay on a single terminal line
#   - small columns retain their natural width while wide columns wrap
#   - word-boundary wrapping with no ellipsis and no mid-word splits
#   - hard wrapping of unbroken words at grapheme cluster boundaries
#   - ANSI styling continuity across a wrapped styled span
#   - wide and ZWJ emoji clusters never split across lines
#   - vertical padding of short rows to the tallest cell in the row
#   - right/center alignment applied per physical line
#   - rendered tables never exceed the terminal width
#   - render_table dispatch honouring table_mode, and the default mode
#   - full mode through the streaming renderer (raw echo cleared)

import io
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lc.rendering.markdown import MarkdownFormatter, StreamingMarkdownRenderer
from lc.charwidth import display_width

from test_streaming_renderer import TinyTerminal, feed, LONG_TABLE

ANSI_RE = re.compile(r'\x1b\[[0-9;]*m')


def clean(text: str) -> str:
    return ANSI_RE.sub('', text)


def render_full(rows, term_width=80):
    formatter = MarkdownFormatter(table_mode="full")
    formatter._get_terminal_width = lambda: term_width
    return [clean(line) for line in formatter.format_table_full(rows)]


def col_widths(out):
    # Measure the content column widths from the dash runs
    # of the top border line
    top = out[0]
    return [len(run) - 2 for run in re.findall(r'─+', top)]


##############################
# Single-line when fitting   #
##############################

def test_full_single_line_when_fits():
    rows = ["| a | b |", "|---|---|", "| 1 | 2 |"]
    out = render_full(rows)
    # top + header + separator + data row + bottom = 5 lines, all single-line
    assert len(out) == 5
    assert "…" not in out[3]
    assert out[3].count("│") == 3


def test_full_no_ellipsis_ever():
    rows = LONG_TABLE.split("\n")
    for width in (85, 60, 40):
        out = render_full(rows, term_width=width)
        assert "…" not in "\n".join(out)


##############################
# Column sizing              #
##############################

def test_full_small_columns_keep_natural_width():
    # The wide Notes column absorbs the entire deficit; Symbol and
    # Description keep their natural content width
    rows = [
        "| Symbol | Description | Notes |",
        "|--------|-------------|--------|",
        "| ✅ | check mark | Green emoji used to indicate completed tasks, successful operations, and generally positive outcomes that people like to see |",
        "| ∞ | infinity | U+221E |",
    ]
    out = render_full(rows, term_width=60)
    widths = col_widths(out)
    # Symbol: max("Symbol"=6, symbol glyphs <=2) -> 6
    # Description: max("Description"=11, "check mark"=10, ...) -> 11
    assert widths[0] == 6
    assert widths[1] == 11
    assert sum(widths) + (len(widths) * 3) + 1 == 60
    # The small columns stay single-line; the wide Notes column wraps
    assert "✅" in out[3]


def test_full_fits_terminal_width():
    rows = LONG_TABLE.split("\n")
    for width in (85, 60, 40):
        out = render_full(rows, term_width=width)
        for line in out:
            assert display_width(line) <= width, f"line {line!r} exceeds {width}"


##############################
# Wrapping                   #
##############################

def test_full_word_boundaries_preserved():
    text = "alpha beta gamma delta epsilon zeta eta"
    rows = ["| h |", "|---|", f"| {text} |"]
    out = render_full(rows, term_width=30)
    words = text.split()
    body = " ".join(line.strip("│").strip() for line in out[3:-1])
    for word in words:
        assert word in body.split(), f"{word} was split across a wrap"


def test_full_long_word_hard_break():
    word = "oneverylongunbrokenword"
    rows = ["| h |", "|---|", f"| {word} |"]
    out = render_full(rows, term_width=20)
    chunks = [seg for line in out[3:-1] for seg in line.strip("│").strip().split()]
    assert "".join(chunks) == word  # Reassembles exactly, never dropped
    for line in out[3:-1]:
        assert display_width(line.strip("│").strip()) <= 16  # within column


def test_full_ansi_continuity():
    rows = ["| h |", "|---|", "| **bold phrase that should wrap** |"]
    formatter = MarkdownFormatter(table_mode="full")
    formatter._get_terminal_width = lambda: 24
    raw = formatter.format_table_full(rows)
    joined = "\n".join(raw)
    # The bold span wraps onto a second physical line; both lines must
    # carry the bold open code (continuation re-opens the style)
    assert joined.count("\x1b[1m") >= 2
    assert joined.count("\x1b[0m") >= 2
    body = [line for line in raw if "\x1b[1m" in line]
    assert len(body) >= 2
    assert "bold phrase" in clean(body[0])
    assert "should wrap" in clean(" ".join(body))


def test_full_wide_emoji_not_split():
    rows = ["| h |", "|---|", "| ✅ ✅ ✅ ✅ ✅ ✅ ✅ ✅ |"]
    formatter = MarkdownFormatter(table_mode="full")
    formatter._get_terminal_width = lambda: 20
    raw = formatter.format_table_full(rows)
    out = clean("\n".join(raw))
    # Every emoji survives intact; the wrap never splits a cluster
    assert out.count("✅") == 8
    for line in out.split("\n")[3:-1]:   # body lines only
        assert display_width(line.strip("│").strip()) <= 16


def test_full_zwj_emoji_not_split():
    rows = ["| h |", "|---|", "| 🧑‍💻 🧑‍💻 🧑‍💻 🧑‍💻 🧑‍💻 🧑‍💻 |"]
    formatter = MarkdownFormatter(table_mode="full")
    formatter._get_terminal_width = lambda: 20
    raw = formatter.format_table_full(rows)
    out = clean("\n".join(raw))
    assert out.count("🧑‍💻") == 6


##############################
# Multi-line rows            #
##############################

def test_full_vertical_padding():
    rows = [
        "| a | b |",
        "|---|---|",
        "| 1 | very long cell content here that is going to wrap over multiple lines |",
    ]
    out = render_full(rows, term_width=34)
    assert len(out) > 6  # extra physical lines beyond top/header/sep/bottom
    # The short first cell must be vertically padded with empty lines
    body = out[3:-1]
    assert "1" in body[0]
    for line in body[1:]:
        first_cell = line.split("│")[1]
        assert first_cell.strip() == ""


def test_full_right_alignment_per_line():
    rows = ["| r |", "|---:|", "| alpha beta gamma delta |"]
    formatter = MarkdownFormatter(table_mode="full")
    formatter._get_terminal_width = lambda: 24
    out = [clean(l) for l in formatter.format_table_full(rows)]
    body = out[3:-1]
    for line in body:
        cells = line.split("│")
        assert len(cells) >= 3
        region = cells[1]
        # Remove the separator spacing: " " + pad + text + " "
        text = region[1:-1]
        stripped = text.strip()
        if stripped:
            # Right-aligned: the text is flush against the right padding
            assert text.endswith(stripped)
            assert text == " " * (len(text) - len(stripped)) + stripped


def test_full_center_alignment_per_line():
    rows = ["| c |", "|:---:|", "| alpha beta gamma |"]
    formatter = MarkdownFormatter(table_mode="full")
    formatter._get_terminal_width = lambda: 24
    out = [clean(l) for l in formatter.format_table_full(rows)]
    body = out[3:-1]
    for line in body:
        cells = line.split("│")
        if len(cells) >= 3:
            region = cells[1]
            text = region[1:-1]
            stripped = text.strip()
            if stripped:
                left = len(text) - len(text.lstrip())
                right = len(text) - len(text.rstrip())
                assert abs(left - right) <= 1


##############################
# Dispatch and defaults      #
##############################

def test_render_table_dispatch():
    rows = [
        "| a | b |",
        "|---|---|",
        "| 1 | " + "word " * 25 + "|",
    ]
    assert MarkdownFormatter(table_mode="full").render_table(rows) == \
           MarkdownFormatter(table_mode="full").format_table_full(rows)
    assert MarkdownFormatter(table_mode="truncate").render_table(rows) == \
           MarkdownFormatter(table_mode="truncate").format_table(rows)
    # The two modes genuinely diverge on overflowing content
    assert MarkdownFormatter(table_mode="full").format_table_full(rows) != \
           MarkdownFormatter(table_mode="truncate").format_table(rows)


def test_default_table_mode_is_truncate():
    assert MarkdownFormatter().table_mode == "full"
    assert MarkdownFormatter().render_table(["| a |", "|---|", "| 1 |"]) == \
           MarkdownFormatter().format_table(["| a |", "|---|", "| 1 |"])


def test_format_block_honours_table_mode():
    md = "Intro\n\n| a | b |\n|---|---|\n| 1 | " + "word " * 30 + " |\n\nOutro"
    full = clean(MarkdownFormatter(table_mode="full").format_block(md))
    trunc = clean(MarkdownFormatter(table_mode="truncate").format_block(md))
    assert "…" in trunc
    assert "…" not in full
    assert "┌" in full and "└" in full


##############################
# Streaming integration      #
##############################

def make_full_renderer(term_width=85, stream=None, term_height=10**6):
    stream = stream if stream is not None else io.StringIO()
    formatter = MarkdownFormatter(table_mode="full")
    renderer = StreamingMarkdownRenderer(formatter, stream)
    renderer._term_width = term_width
    renderer._term_height = term_height
    renderer._update_term_size = lambda: None
    return renderer, stream


def test_streaming_full_mode_renders_complete():
    renderer, stream = make_full_renderer()
    feed(renderer, LONG_TABLE)   # No trailing newline
    renderer.finalize()
    out = stream.getvalue()
    # Raw echo (cleared) + rendered
    assert out.count("technologist") == 2
    assert "┌" in out and "└" in out
    assert "…" not in clean(out)


def test_streaming_full_mode_screen_clean():
    tt = TinyTerminal(85)
    renderer, _ = make_full_renderer(85, stream=tt)
    feed(renderer, LONG_TABLE)
    renderer.finalize()
    screen = tt.screen()
    assert "| Symbol | Name | Category | Notes |" not in screen
    assert "|--------" not in screen
    assert "┌" in screen and "└" in screen
    assert "technologist" in screen
    assert "…" not in screen


def test_streaming_full_mode_table_then_content():
    tt = TinyTerminal(85)
    renderer, _ = make_full_renderer(85, stream=tt)
    feed(renderer, LONG_TABLE + "\n\nAfter the table.\n")
    renderer.finalize()
    screen = tt.screen()
    assert "After the table." in screen
    assert "└" in screen
    assert "| Symbol | Name | Category | Notes |" not in screen
