# Tests for blockquote rendering (is_blockquote / _format_blockquote) in
# both the batch formatter and the streaming renderer. Covers:
#
#   - margin + dim vertical bar + italic on a plain quote line
#   - long quotes wordwrap to the render width with the bar on every
#     physical line, and italic re-opens on continuation lines
#   - nesting depth renders one bar per '>' level
#   - empty quote lines render the bare bar
#   - inline emphasis and code inside a quote survive; italic persists
#     across the emphasis RESETs and across wrap breaks
#   - quoted pipes do not start a table, in batch or streaming
#   - '>' inside a code fence stays raw content
#   - a normal paragraph following a quote is not italicised
#   - QUOTE_MARGIN controls the left margin
#   - _wrap_cell regression: styles re-open on the continuation even when
#     the break space is the last token on the emitted line
#   - streaming parity: a streamed quote renders identically to the batch

import io
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lc.rendering.markdown import MarkdownFormatter

from test_streaming_renderer import TinyTerminal, feed

ANSI_RE = re.compile(r'\x1b\[[0-9;]*m')

TERM_WIDTH = 40


def clean(text: str) -> str:
    return ANSI_RE.sub('', text)


def make_formatter(term_width=TERM_WIDTH) -> MarkdownFormatter:
    formatter = MarkdownFormatter()
    formatter._get_terminal_width = lambda: term_width
    return formatter


def render_batch(md: str, term_width=TERM_WIDTH) -> str:
    # The app-side callers rstrip the block output too; do the same here
    # so batch and streamed screens compare equal
    return make_formatter(term_width).format_block(md).rstrip("\n")


def has_italic(text: str) -> bool:
    return "\x1b[3m" in text


##############################
# Plain quotes               #
##############################

def test_plain_quote_bar_and_italic():
    out = render_batch("> Lorem ipsum dolor sit amet.\n")
    assert clean(out) == " │ Lorem ipsum dolor sit amet."
    assert has_italic(out)
    assert "\x1b[2m│\x1b[0m" in out      # bar is dim


def test_empty_quote_line_renders_bare_bar():
    out = render_batch(">\n")
    assert clean(out) == " │"
    assert not has_italic(out)


def test_normal_line_is_not_quote():
    out = render_batch("A normal line.\n")
    assert clean(out) == "A normal line."
    assert "│" not in out


def test_quote_marker_stripped():
    out = render_batch("> Quoted > inside text.\n")
    assert clean(out) == " │ Quoted > inside text."


##############################
# Wrapping                   #
##############################

def test_long_quote_wraps_with_bar_on_every_line():
    md = "> Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor.\n"
    out = render_batch(md)
    lines = out.split("\n")
    assert len(lines) > 1
    for line in lines:
        assert line.startswith(" \x1b[2m│\x1b[0m")
        assert len(clean(line)) <= TERM_WIDTH
    assert clean("\n".join(lines)) == (
        " │ Lorem ipsum dolor sit amet,\n"
        " │ consectetur adipiscing elit, sed do\n"
        " │ eiusmod tempor."
    )


def test_wrapped_continuation_reopens_italic():
    out = render_batch(
        "> Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor.\n")
    for line in out.split("\n"):
        # every content line opens with italic after the bar prefix
        assert "\x1b[3m" in line.split("│\x1b[0m ")[-1]


def test_no_style_bleeds_into_following_paragraph():
    out = render_batch("> A quote line.\n\nNormal paragraph.\n")
    final = out.split("\n")[-1]
    assert final == "Normal paragraph."      # no dangling italic escape


##############################
# Nesting                    #
##############################

def test_nested_depth_two():
    out = render_batch(">> Nested **bold quote** content here.\n")
    assert clean(out) == " │ │ Nested bold quote content here."
    assert out.count("\x1b[2m│\x1b[0m") == 2
    assert "\x1b[1mbold quote\x1b[0m" in out


def test_nested_depth_three_wraps():
    md = ">>> Nesting level three with enough words to force a wrap of the content block.\n"
    out = render_batch(md)
    for line in out.split("\n"):
        assert line.startswith(" \x1b[2m│\x1b[0m \x1b[2m│\x1b[0m \x1b[2m│\x1b[0m")
        assert len(clean(line)) <= TERM_WIDTH


##############################
# Inline interaction         #
##############################

def test_inline_code_in_quote():
    out = render_batch("> Run `make test` before shipping.\n")
    assert clean(out) == " │ Run make test before shipping."
    assert "\x1b[48;5;238m\x1b[38;5;250mmake test\x1b[0m" in out


def test_italic_survives_emphasis_resets_across_wrap():
    md = "> A quote with **bold emphasis** and `code` inside that wraps onto the next line.\n"
    out = render_batch(md)
    lines = out.split("\n")
    assert len(lines) >= 2
    # after the bold span's RESET, italic is re-opened on the same line
    bold_reset = lines[0].index("\x1b[1mbold emphasis\x1b[0m") + len("\x1b[1mbold emphasis\x1b[0m")
    assert lines[0][bold_reset:].startswith("\x1b[3m")
    # the continuation line re-opens italic after the wrap break
    assert lines[1].split("\x1b[0m ")[-1].startswith("\x1b[3m")


##############################
# Quote vs table             #
##############################

def test_quoted_pipes_do_not_start_table():
    out = render_batch("> A quote | with pipes | that is not a table at all.\n")
    assert "┌" not in out and "└" not in out
    assert clean(out).split("\n")[0].startswith(" │ A quote | with pipes")


def test_table_after_quote_still_renders():
    md = "> A quote.\n\n| a | b |\n|---|---|\n| 1 | 2 |\n"
    out = render_batch(md)
    assert "│ A quote." in clean(out)
    assert "┌" in out and "└" in out


def test_streamed_quoted_pipes_do_not_start_table():
    term = TinyTerminal(width=85)
    renderer = make_streaming_renderer(term)
    feed(renderer, "> A quote | with pipes | inside.\n\nAfter.\n")
    renderer.finalize()
    screen = term.screen()
    assert "┌" not in screen
    assert "│ A quote | with pipes | inside." in screen


##############################
# Code fence                 #
##############################

def test_quote_inside_code_fence_stays_raw():
    out = render_batch("```\n> not a quote\n```\n")
    assert "> not a quote" in clean(out)
    assert "│ not a quote" not in clean(out)


##############################
# Margin constant            #
##############################

def test_quote_margin_is_configurable():
    formatter = make_formatter()
    try:
        formatter.QUOTE_MARGIN = 0
        assert clean("\n".join(formatter._format_blockquote("> x"))) == "│ x"
        formatter.QUOTE_MARGIN = 3
        assert clean("\n".join(formatter._format_blockquote("> x"))) == "   │ x"
    finally:
        del formatter.QUOTE_MARGIN
    # class default restored via the deletion of the instance override
    assert MarkdownFormatter.QUOTE_MARGIN == 1


##############################
# _wrap_cell regression      #
##############################

def test_wrap_cell_reopens_style_when_break_is_last_token():
    # When the wrapping space is the last token on the emitted line, the
    # overflowing word still needs the open styles re-applied
    formatter = make_formatter()
    text = formatter.ITALIC + "A quote | with pipes | that is not a table."
    lines = formatter._wrap_cell(text, 37)
    assert len(lines) == 2
    assert lines[1].startswith(formatter.ITALIC)


##############################
# Streaming                  #
##############################

def make_streaming_renderer(stream, term_width=85):
    formatter = make_formatter(term_width)
    from lc.rendering.markdown import StreamingMarkdownRenderer
    renderer = StreamingMarkdownRenderer(formatter, stream)
    renderer._term_width = term_width
    renderer._term_height = 10**6
    renderer._update_term_size = lambda: None
    return renderer


def test_streaming_quote_renders_formatted():
    term = TinyTerminal(width=85)
    renderer = make_streaming_renderer(term)
    feed(renderer, "> Lorem ipsum dolor sit amet.\n")
    renderer.finalize()
    screen = term.screen()
    assert ">" not in screen
    assert "│ Lorem ipsum dolor sit amet." in screen


def test_streaming_quote_wraps_within_width():
    term = TinyTerminal(width=40)
    renderer = make_streaming_renderer(term, term_width=40)
    feed(renderer, "> Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor.\n")
    renderer.finalize()
    screen = term.screen()
    lines = screen.split("\n")
    assert len(lines) == 3
    for line in lines:
        assert line.startswith(" │")
        assert len(line) <= 40


def test_streaming_matches_batch():
    md = ("> A streamed quote with **bold** content that is long enough to "
          "require word wrapping at the terminal margin.\n\nTail.\n")
    batch = clean(render_batch(md, term_width=40))
    term = TinyTerminal(width=40)
    renderer = make_streaming_renderer(term, term_width=40)
    feed(renderer, md)
    renderer.finalize()
    assert term.screen() == batch
