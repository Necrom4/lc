# Tests for list rendering (unordered + ordered) in both the batch formatter
# and the streaming renderer. Covers:
#
#   - dash/asterisk/plus markers replaced by a dim bullet
#   - nesting normalised to two columns per level, tabs expanded, deep
#     nesting clamped to LIST_LEVEL_MAX
#   - ordered markers ("N." and "N)") kept, dim, content wrapped with a
#     hanging indent under the first content column
#   - long items word-wrap; continuation lines hang under the item text
#     and every physical line fits the render width
#   - over-long words hard-split without escaping the width
#   - inline emphasis and code survive across wrap breaks
#   - "-tag" (no space) and "*emphasis*" are not treated as lists
#   - "---" is still a horizontal rule, not a list
#   - wrap=False / auto-without-tty leaves items unwrapped (pipe parity)
#   - a paragraph after a list is not indented
#   - streaming parity: a streamed list renders identically to the batch,
#     with no raw marker residue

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


def make_formatter(term_width=TERM_WIDTH, wrap=True) -> MarkdownFormatter:
    formatter = MarkdownFormatter(wrap=wrap)
    formatter._get_terminal_width = lambda: term_width
    return formatter


def render_batch(md: str, term_width=TERM_WIDTH, **kwargs) -> str:
    # The app-side callers rstrip the block output too; do the same here
    # so batch and streamed screens compare equal
    return make_formatter(term_width, **kwargs).format_block(md).rstrip("\n")


def has_bullet(text: str) -> bool:
    return "\x1b[2m•\x1b[0m" in text


##############################
# Plain items                #
##############################

def test_plain_item_bullet():
    out = render_batch("- Hello there.\n")
    assert clean(out) == "• Hello there."
    assert has_bullet(out)


def test_all_markers_render_as_bullet():
    for marker in ("-", "*", "+"):
        out = render_batch(f"{marker} Same item.\n")
        assert clean(out) == "• Same item."


def test_dash_without_space_is_not_a_list():
    out = render_batch("-tag-stays-verbatim\n")
    assert clean(out) == "-tag-stays-verbatim"
    assert "•" not in clean(out)


def test_asterisk_emphasis_is_not_a_list():
    out = render_batch("*emphasis not a list*\n")
    assert "•" not in clean(out)
    assert "\x1b[3m" in out   # italic applied


def test_horizontal_rule_is_not_a_list():
    out = render_batch("---\n")
    assert "•" not in clean(out)
    assert "─" in clean(out)


##############################
# Nesting                    #
##############################

def test_nesting_normalised():
    out = render_batch("- top\n  - level one\n    - level two\n")
    lines = clean(out).split("\n")
    assert lines[0] == "• top"
    assert lines[1] == "  • level one"
    assert lines[2] == "    • level two"


def test_nesting_three_space_indent_is_one_level():
    out = render_batch("- top\n   - under it\n")
    assert clean(out).split("\n")[1] == "  • under it"


def test_nesting_tabs_expanded():
    out = render_batch("- top\n\t- tabbed\n")
    # tab = 4 columns → level 2
    assert clean(out).split("\n")[1] == "    • tabbed"


def test_nesting_clamped():
    out = render_batch(" " * 24 + "- deep\n")
    assert clean(out) == " " * (2 * MarkdownFormatter.LIST_LEVEL_MAX) + "• deep"


##############################
# Wrapping & hanging indent  #
##############################

LONG = ("- a top level item that is quite long and will certainly exceed the "
        "terminal width and needs to wrap\n")


def test_long_item_wraps_with_hanging_indent():
    out = render_batch(LONG)
    lines = clean(out).split("\n")
    assert len(lines) > 1
    assert lines[0].startswith("• ")
    for line in lines[1:]:
        assert line.startswith("  ")
        assert not line.startswith("•")
    # no content lost, words intact
    words = " ".join(l.strip() for l in lines).replace("• ", "")
    assert "wrap" in words and "terminal" in words


def test_wrapped_lines_fit_width():
    out = render_batch(LONG)
    formatter = make_formatter()
    for line in out.split("\n"):
        assert formatter.visible_width(line) <= TERM_WIDTH


def test_overlong_word_hard_splits_within_width():
    md = ("- item with an " + "u" * 70 + " tail\n")
    out = render_batch(md)
    formatter = make_formatter()
    lines = clean(out).split("\n")
    assert len(lines) >= 2
    for line in lines:
        assert formatter.visible_width(line) <= TERM_WIDTH


def test_inline_formatting_survives_wrap():
    md = ("- an item with **bold text that is long enough to cross the wrap "
          "boundary** and `code` at the end\n")
    out = render_batch(md)
    formatter = make_formatter()
    lines = out.split("\n")
    assert len(lines) > 1
    for line in lines:
        assert formatter.visible_width(line) <= TERM_WIDTH
    # emphasis opens in the styled run and closes with RESET; no stray
    # asterisks survive on screen
    assert "**" not in clean(out)
    assert "\x1b[1m" in out


def test_ordered_item_marker_dim():
    out = render_batch("1. first item\n2. second item\n")
    lines = clean(out).split("\n")
    assert lines[0] == "1. first item"
    assert lines[1] == "2. second item"
    assert "\x1b[2m1.\x1b[0m" in out


def test_ordered_paren_style():
    out = render_batch("3) paren style item\n")
    assert clean(out) == "3) paren style item"
    assert "\x1b[2m3)\x1b[0m" in out


def test_ordered_hanging_indent_matches_marker_width():
    # "10." is three columns, so continuations hang at four
    md = ("10. ordered item that is also quite long and will wrap with a "
          "hanging indent\n")
    out = render_batch(md)
    lines = clean(out).split("\n")
    assert len(lines) > 1
    assert lines[0].startswith("10. ")
    for line in lines[1:]:
        assert line.startswith("    ") and not line.startswith("     x")
    # continuation column aligns with the first content column
    assert lines[0][4] != " " and lines[1][4] != " "


def test_ordered_long_number_wraps_within_width():
    md = ("123456. an ordered item with a wide marker and enough content to "
          "force a wrap of the body\n")
    out = render_batch(md)
    formatter = make_formatter()
    lines = clean(out).split("\n")
    assert len(lines) > 1
    for line in lines:
        assert formatter.visible_width(line) <= TERM_WIDTH


##############################
# Wrap policy                #
##############################

def test_wrap_disabled_leaves_item_unwrapped():
    out = render_batch(LONG, wrap=False)
    lines = clean(out).split("\n")
    assert len(lines) == 1
    assert lines[0] == ("• a top level item that is quite long and will "
                        "certainly exceed the terminal width and needs to wrap")


def test_auto_wrap_disabled_without_tty(monkeypatch):
    class NotATty:
        def isatty(self): return False
    monkeypatch.setattr(sys, "stdout", NotATty())
    out = make_formatter(wrap=None).format_block(LONG).rstrip("\n")
    assert len(clean(out).split("\n")) == 1


def test_auto_wrap_enabled_on_tty(monkeypatch):
    class IsTty:
        def isatty(self): return True
    monkeypatch.setattr(sys, "stdout", IsTty())
    out = make_formatter(wrap=None).format_block(LONG).rstrip("\n")
    assert len(clean(out).split("\n")) > 1


##############################
# Context                    #
##############################

def test_paragraph_after_list_not_indented():
    out = render_batch("- an item\n\nA paragraph.\n")
    assert clean(out).split("\n")[-1] == "A paragraph."


def test_item_inside_code_fence_stays_raw():
    out = render_batch("```\n- not a list\n```\n")
    assert "- not a list" in clean(out)
    assert "•" not in clean(out)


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


def test_streaming_list_renders_formatted():
    term = TinyTerminal(width=85)
    renderer = make_streaming_renderer(term)
    feed(renderer, "- a streamed item\n")
    renderer.finalize()
    screen = term.screen()
    assert screen.split("\n")[0] == "• a streamed item"


def test_streaming_wrapped_list_hangs_and_fits():
    term = TinyTerminal(width=40)
    renderer = make_streaming_renderer(term, term_width=40)
    feed(renderer, LONG)
    renderer.finalize()
    lines = term.screen().split("\n")
    assert len(lines) > 1
    assert lines[0].startswith("• ")
    for line in lines[1:]:
        assert line.startswith("  ")
        assert len(line) <= 40


def test_streaming_no_raw_marker_residue():
    term = TinyTerminal(width=40)
    renderer = make_streaming_renderer(term, term_width=40)
    feed(renderer, "- first item long enough to wrap around the terminal edge here\n\n- second\n")
    renderer.finalize()
    for line in term.screen().split("\n"):
        assert not line.startswith("- ")


def test_streaming_matches_batch():
    md = ("- a streamed item with **bold** content long enough to require "
          "word wrapping at the terminal margin\n\n"
          "  - nested with `code`\n\n"
          "1. ordered and also quite long so that it has to wrap as well\n\n"
          "Tail paragraph.\n")

    batch_term = TinyTerminal(width=40)
    batch_term.write(make_formatter(40).format_block(md).rstrip("\n"))

    stream_term = TinyTerminal(width=40)
    renderer = make_streaming_renderer(stream_term, term_width=40)
    feed(renderer, md)
    renderer.finalize()

    assert clean(stream_term.screen()) == clean(batch_term.screen())


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
