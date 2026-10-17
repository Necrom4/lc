# Tests for general paragraph word-wrapping (Phase 2) in both the batch
# formatter and the streaming renderer. Covers:
#
#   - long paragraphs hard-wrap to the render width; every physical line
#     fits, continuation lines start at column zero, no words lost
#   - bold/italic/code emphasis that crosses a wrap break: the emitted line
#     is reset and the continuation re-opens the style
#   - a short inline code span moves whole to the next line; an over-long
#   word hard-splits at the margin
#   - content of exactly the render width stays a single line
#   - headers stay raw (unwrapped), code fence content never wraps
#   - blank lines are preserved
#   - wrap=False and auto-without-tty leave paragraphs unwrapped (piping)
#   - tables, blockquotes and lists are unaffected by the paragraph path
#   - streaming parity: a streamed paragraph renders identically to the
#     batch, with no raw residue, even when wrapped across many lines

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lc.rendering.markdown import MarkdownFormatter

from test_streaming_renderer import TinyTerminal, feed

ANSI_RE = re.compile(r'\x1b\[[0-9;]*m')

TERM_WIDTH = 40

PARA = ("A paragraph that is long enough to require wrapping, with bold text "
        "crossing the boundary and inline code plus trailing words.")


def clean(text: str) -> str:
    return ANSI_RE.sub('', text)


def make_formatter(term_width=TERM_WIDTH, wrap=True) -> MarkdownFormatter:
    formatter = MarkdownFormatter(wrap=wrap)
    formatter._get_terminal_width = lambda: term_width
    return formatter


def render_batch(md: str, term_width=TERM_WIDTH, **kwargs) -> str:
    return make_formatter(term_width, **kwargs).format_block(md).rstrip("\n")


##############################
# Paragraph wrapping         #
##############################

def test_paragraph_wraps_within_width():
    out = render_batch(PARA + "\n")
    formatter = make_formatter()
    lines = clean(out).split("\n")
    assert len(lines) > 1
    for line in lines:
        assert formatter.visible_width(line) <= TERM_WIDTH
    # continuation lines start at column zero
    for line in lines[1:]:
        assert not line.startswith(" ")
    # no words lost
    joined = " ".join(lines)
    for word in ("paragraph", "boundary", "trailing", "words."):
        assert word in joined


def test_style_crossing_wrap_break_resets_and_reopens():
    md = "text before **bold text that crosses the wrap boundary** after\n"
    out = render_batch(md)
    lines = out.split("\n")
    assert len(lines) > 1
    assert "\x1b[1m" in out
    # every SGR style opened on a physical line is closed on it: an open
    # style at the break is RESET at the end of the emitted line and
    # re-opened at the start of the continuation
    # no physical line may end with an open style: every style sequence is
    # closed by a RESET before the line break
    for line in lines:
        open_after = -1
        reset_at = -1
        for m in re.finditer(r'\x1b\[([0-9;]*)m', line):
            if m.group(1) == "0": reset_at = m.start()
            else:                 open_after = m.start()
        assert open_after < reset_at, line
    assert "**" not in clean(out)


def test_inline_code_span_moves_whole():
    md = ("short words filling up the row before a `code span` that must not "
          "be split across the wrap boundary\n")
    out = render_batch(md)
    formatter = make_formatter()
    lines = out.split("\n")
    assert len(lines) > 1
    for line in lines:
        assert formatter.visible_width(line) <= TERM_WIDTH
    # the code span appears intact on exactly one physical line
    spans = [l for l in lines if "code span" in clean(l)]
    assert len(spans) == 1


def test_overlong_word_hard_splits_at_margin():
    md = "prefix " + "u" * 90 + " suffix\n"
    out = render_batch(md)
    formatter = make_formatter()
    lines = clean(out).split("\n")
    assert len(lines) >= 3
    for line in lines:
        assert formatter.visible_width(line) <= TERM_WIDTH


def test_exact_width_stays_single_line():
    text = "x" * TERM_WIDTH
    out = render_batch(text + "\n")
    assert clean(out) == text


def test_header_stays_raw_unwrapped():
    header = ("# A header line that is deliberately much longer than the "
              "render width and stays raw")
    out = render_batch(header + "\n")
    lines = clean(out).split("\n")
    # marker consumed, content intact on a single over-wide line
    assert len(lines) == 1
    assert lines[0] == header.lstrip("# ")
    assert len(lines[0]) > TERM_WIDTH


def test_code_block_content_never_wraps():
    code = "code " + "x" * 90
    out = render_batch("```\n" + code + "\n```\n")
    lines = clean(out).split("\n")
    content_lines = [l for l in lines if "xxxx" in l]
    assert len(content_lines) == 1
    assert len(content_lines[0]) > TERM_WIDTH


def test_blank_lines_preserved():
    out = render_batch("First.\n\nSecond.\n")
    assert clean(out).split("\n") == ["First.", "", "Second."]


##############################
# Wrap policy                #
##############################

def test_wrap_disabled_leaves_paragraph_unwrapped():
    out = render_batch(PARA + "\n", wrap=False)
    assert len(clean(out).split("\n")) == 1


def test_auto_wrap_disabled_without_tty(monkeypatch):
    class NotATty:
        def isatty(self): return False
    monkeypatch.setattr(sys, "stdout", NotATty())
    out = make_formatter(wrap=None).format_block(PARA + "\n").rstrip("\n")
    assert len(clean(out).split("\n")) == 1


def test_auto_wrap_enabled_on_tty(monkeypatch):
    class IsTty:
        def isatty(self): return True
    monkeypatch.setattr(sys, "stdout", IsTty())
    out = make_formatter(wrap=None).format_block(PARA + "\n").rstrip("\n")
    assert len(clean(out).split("\n")) > 1


##############################
# Structural isolation       #
##############################

def test_table_unaffected_by_paragraph_wrap():
    md = ("| A | B |\n|---|---|\n| 1 | 2 |\n\n" + PARA + "\n")
    out = render_batch(md, term_width=60)
    lines = clean(out).split("\n")
    assert any("┌" in l for l in lines)      # table box present
    assert any("A" in l and "B" in l for l in lines[:3])   # header row


def test_blockquote_unaffected():
    out = render_batch("> A quoted line that is long enough to wrap within "
                       "the quote body rendering.\n")
    for line in clean(out).split("\n"):
        assert line.startswith(" │")


def test_list_item_wraps_once_not_twice():
    # The list path must not wrap, then re-wrap through the paragraph tail
    md = ("- a list item long enough to wrap around once at the render "
          "width boundary\n")
    out = render_batch(md)
    formatter = make_formatter()
    for line in out.split("\n"):
        assert formatter.visible_width(line) <= TERM_WIDTH


##############################
# Streaming                  #
##############################

def make_streaming_renderer(stream, term_width=TERM_WIDTH, term_height=10**6):
    formatter = make_formatter(term_width)
    from lc.rendering.markdown import StreamingMarkdownRenderer
    renderer = StreamingMarkdownRenderer(formatter, stream)
    renderer._term_width = term_width
    renderer._term_height = term_height
    renderer._update_term_size = lambda: None
    return renderer


def test_streaming_paragraph_matches_batch():
    md = (PARA + " It keeps going with **bold crossing a break** and more "
          "words until several physical lines are produced.\n\nTail.\n")

    batch_term = TinyTerminal(width=TERM_WIDTH)
    batch_term.write(make_formatter(TERM_WIDTH).format_block(md).rstrip("\n"))

    stream_term = TinyTerminal(width=TERM_WIDTH)
    renderer = make_streaming_renderer(stream_term)
    feed(renderer, md)
    renderer.finalize()

    assert clean(stream_term.screen()) == clean(batch_term.screen())


def test_streaming_wrapped_paragraph_fits_width():
    stream_term = TinyTerminal(width=TERM_WIDTH)
    renderer = make_streaming_renderer(stream_term)
    feed(renderer, PARA + " More trailing content to extend the paragraph "
                          "across multiple visual rows.\n")
    renderer.finalize()
    lines = stream_term.screen().split("\n")
    assert len(lines) > 2
    for line in lines:
        assert len(line) <= TERM_WIDTH


def test_streaming_no_raw_residue_after_wrap():
    # the raw echo wraps natively at the margin; after re-render no source
    # line may survive doubled or misaligned below the formatted block
    md = PARA + " Trailing.\n"
    stream_term = TinyTerminal(width=TERM_WIDTH)
    renderer = make_streaming_renderer(stream_term)
    feed(renderer, md)
    renderer.finalize()
    screen = clean(stream_term.screen())
    assert screen.count("A paragraph") == 1
    assert not any(l.startswith("- ") for l in screen.split("\n"))


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
