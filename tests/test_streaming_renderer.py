# Regression tests for the StreamingMarkdownRenderer's provisional output
# accounting. Covers:
#
#   - display_width semantics (control characters are zero-width)
#   - _provisional_cursor_offset as a pure function of renderer state
#   - a table whose final row never receives a newline (end of output) must
#     still be rendered in full when the stream is finalized
#   - the provisional block clear must not leave raw markdown rows on screen
#     (verified against a minimal terminal emulator, not byte streams)
#   - the line following a completed table must not be swallowed

import io
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lc.rendering.markdown import MarkdownFormatter, StreamingMarkdownRenderer, display_width


LONG_TABLE = """| Symbol | Name | Category | Notes |
|--------|------|----------|--------|
| ✅ | check mark | status | Green check mark emoji, commonly used to indicate completed tasks, successful operations, and generally positive outcomes |
| ❌ | cross mark | status | Red cross mark emoji used for failures, errors, and rejected items; the bold variant is U+274C while the text-style variant is U+2717 |
| ⚠️ | warning | status | Warning sign U+26A0 followed by variation selector U+FE0F to force emoji presentation in most renderers |
| ✓ | check (text) | status | U+2713 |
| → | arrow right | arrows | U+2192, directional indicator used in flows and transitions |
| ⇄ | paired arrows | arrows | U+21C4 |
| 🚀 | rocket | emoji | U+1F680, supplementary plane character requiring surrogate pairs in UTF-16 and four bytes in UTF-8 encoding |
| 📁 | folder | emoji | U+1F4C1 |
| ⏳ | hourglass | emoji | U+23F3 with sand still flowing, often used to signal that a process is currently running and the user should wait |
| € | euro | currency | U+20AC, Latin-1 supplement character that is narrow width in most terminal monospace fonts |
| ± | plus-minus | math | U+00B1 |
| ∞ | infinity | math | U+221E |
| 🇩🇰 | flag | emoji | Danish flag built from regional indicator symbols U+1F1E9 and U+1F1F0, which pair together to form a single flag glyph |
| 🧑‍💻 | technologist | emoji ZWJ | Person at computer assembled from U+1F9D1 plus zero-width joiner U+200D plus U+1F4BB, a multi-codepoint sequence that may render as three separate glyphs in terminals |"""


def make_renderer(term_width=85, stream=None, term_height=10**6):
    stream = stream if stream is not None else io.StringIO()
    renderer = StreamingMarkdownRenderer(MarkdownFormatter(), stream)
    renderer._term_width = term_width
    renderer._term_height = term_height
    # Freeze the terminal size: _write_provisional refreshes it from the
    # environment when a provisional block starts, which would clobber the
    # injected test dimensions (and desync them from the emulator's width)
    renderer._update_term_size = lambda: None
    return renderer, stream


def feed(renderer, text, chunk_size=7):
    # Simulate streaming: arbitrary chunk boundaries, final chunk without
    # a trailing newline if the text does not end with one
    for i in range(0, len(text), chunk_size):
        renderer.ingest(text[i:i + chunk_size])


def block_height(text, width):
    # Independent wrap model: newline-terminated lines, deferred wrap at the
    # right margin, wide glyphs never split across lines
    total = 0
    for line in text.split("\n"):
        col, lines = 0, 1
        for ch in line:
            w = display_width(ch)
            if col + w > width:
                lines += 1
                col = 0
            col += w
        total += lines
    return total


class TinyTerminal:
    # Minimal terminal emulator: character grid with deferred wrap, CUU,
    # EL/ED handling. Enough to assert on visible screen contents.
    def __init__(self, width=85):
        self.width = width
        self.cells = {}
        self.row = 0
        self.col = 0
        self.pending = False
        self.transcript = []

    def output(self):
        return "".join(self.transcript)

    def _put(self, ch):
        w = max(0, display_width(ch))
        if self.pending or (self.col > 0 and self.col + w > self.width):
            self.row += 1
            self.col = 0
            self.pending = False
        for i in range(w):
            self.cells[(self.row, self.col)] = ch if i == 0 else ""
            self.col += 1
        if self.col >= self.width:
            self.pending = True

    def _clear_to_end(self):
        self.pending = False
        for (r, c) in list(self.cells.keys()):
            if r > self.row or (r == self.row and c >= self.col):
                del self.cells[(r, c)]

    def write(self, text):
        self.transcript.append(text)
        i = 0
        while i < len(text):
            ch = text[i]
            if ch == '\x1b':
                m = re.match(r"\x1b\[(\d*)A", text[i:])
                if m:
                    self.row = max(0, self.row - int(m.group(1) or 1))
                    self.pending = False
                    i += m.end()
                    continue
                m = re.match(r"\x1b\[2K", text[i:])
                if m:
                    i += m.end()
                    continue
                m = re.match(r"\x1b\[J", text[i:])
                if m:
                    self._clear_to_end()
                    i += m.end()
                    continue
                m = re.match(r"\x1b\[[0-9;]*m", text[i:])
                if m:
                    i += m.end()
                    continue
                i += 1
                continue
            elif ch == '\r':
                self.col = 0
                self.pending = False
            elif ch == '\n':
                self.pending = False
                self.row += 1
                self.col = 0
            else:
                self._put(ch)
            i += 1

    def flush(self):
        pass

    def screen(self):
        if not self.cells:
            return ""
        rows = range(max(r for r, c in self.cells) + 1)
        lines = []
        for r in rows:
            cols = [c for rr, c in self.cells if rr == r]
            if not cols:
                lines.append("")
                continue
            lines.append("".join(self.cells.get((r, c), " ") for c in range(max(cols) + 1)).rstrip())
        return "\n".join(lines)


##############################
# display_width              #
##############################

def test_display_width_basics():
    assert display_width("abc") == 3
    assert display_width("") == 0
    assert display_width("✅") == 2          # Wide emoji
    assert display_width("⚠️") == 2          # Emoji presentation sequence (VS16)
    assert display_width("🧑‍💻") == 2        # ZWJ sequence composes to one glyph
    assert display_width("\n\r\t\x1b") == 0  # Control characters are zero-width
    assert display_width("a\nb") == 2        # Newline is not a column


##############################
# _provisional_cursor_offset #
##############################

def test_offset_empty_state():
    r, _ = make_renderer()
    assert r._provisional_cursor_offset() == 0


def test_offset_short_rows():
    r, _ = make_renderer(85)
    r.in_table = True
    r.table_buffer = ["| a | b |", "|" + "-" * 20 + "|"]
    assert r._provisional_cursor_offset() == 2


def test_offset_wrapped_rows():
    r, _ = make_renderer(20)
    r.in_table = True
    r.table_buffer = ["|" + "x" * 45 + "|"]  # 47 columns -> 3 physical lines
    assert r._provisional_cursor_offset() == 3


def test_offset_unterminated_echo():
    r, _ = make_renderer(20)
    r.line_buffer = "y" * 45                 # Unterminated: cursor on 3rd line
    assert r._provisional_cursor_offset() == 2


def test_offset_exact_multiple_of_width():
    r, _ = make_renderer(20)
    r.in_table = True
    r.table_buffer = ["|" + "x" * 18 + "|"]  # Exactly 20 columns, terminated
    assert r._provisional_cursor_offset() == 1

    r2, _ = make_renderer(20)
    r2.line_buffer = "z" * 20                # Exactly 20 columns, unterminated
    assert r2._provisional_cursor_offset() == 0


def test_offset_rows_plus_echo():
    r, _ = make_renderer(20)
    r.in_table = True
    r.table_buffer = ["|" + "x" * 45 + "|"]  # 3 lines
    r.line_buffer = "y" * 45                 # Cursor on 3rd line of echo
    assert r._provisional_cursor_offset() == 3 + 2


###############################################
# End-of-output table (unterminated last row) #
###############################################

def test_finalize_renders_unterminated_last_row():
    r, stream = make_renderer()
    feed(r, LONG_TABLE)                      # No trailing newline
    r.finalize()
    out = stream.getvalue()
    # The technologist row must appear twice: raw echo (cleared) + rendered
    assert out.count("technologist") == 2
    assert "┌" in out and "└" in out


def test_final_flush_cursor_offset_matches_block_height():
    r, stream = make_renderer()
    feed(r, LONG_TABLE)
    r.finalize()
    out = stream.getvalue()
    ups = re.findall(r"\x1b\[(\d+)A\r\x1b\[J", out)
    assert ups, "no provisional clear was emitted"
    # The last clear is the table flush; after the finalize reorder, every
    # row is newline-terminated, so the offset equals the full block height
    assert int(ups[-1]) == block_height(LONG_TABLE, 85)


def test_screen_clean_after_finalized_table():
    tt = TinyTerminal(85)
    r, _ = make_renderer(85, stream=tt)
    feed(r, LONG_TABLE)
    r.finalize()
    screen = tt.screen()
    # No raw markdown may survive on screen
    assert "| Symbol | Name | Category | Notes |" not in screen
    assert "|--------" not in screen
    assert "| ✅ |" not in screen
    # The rendered table must be complete
    assert "┌" in screen and "└" in screen
    assert "technologist" in screen
    assert "check mark" in screen


#############################################
# Table followed by content (mid-stream)    #
#############################################

def test_line_after_table_is_rendered():
    r, stream = make_renderer()
    feed(r, LONG_TABLE + "\n\nTest line\n")
    r.finalize()
    out = stream.getvalue()
    assert out.count("Test line") == 2       # Raw echo + rendered


def test_table_followed_by_content():
    r, stream = make_renderer()
    feed(r, LONG_TABLE + "\n\nAfter the table.\n")
    r.finalize()
    out = stream.getvalue()
    assert out.count("technologist") == 2
    assert "└" in out
    assert out.count("After the table.") == 2


def test_screen_table_then_content():
    tt = TinyTerminal(85)
    r, _ = make_renderer(85, stream=tt)
    feed(r, LONG_TABLE + "\n\nTest line\n")
    screen = tt.screen()
    assert "| Symbol | Name | Category | Notes |" not in screen
    assert "Test line" in screen
    assert "└" in screen


###########################################################
# Full experiment: table, section, table at end of output #
###########################################################

def test_experiment_table_testline_table():
    tt = TinyTerminal(85)
    r, _ = make_renderer(85, stream=tt)
    feed(r, LONG_TABLE + "\n\nTest line\n\n" + LONG_TABLE)
    r.finalize()
    screen = tt.screen()
    assert screen.count("technologist") == 2  # One per rendered table
    assert screen.count("└") == 2             # Both tables closed
    assert screen.count("┌") == 2             # Both tables opened
    assert "| Symbol | Name | Category | Notes |" not in screen
    assert "Test line" in screen


##############################
# Plain wrapped lines        #
##############################

def test_screen_wrapped_plain_line_cleared():
    tt = TinyTerminal(85)
    r, _ = make_renderer(85, stream=tt)
    feed(r, "x" * 200 + "\nplain\n")
    lines = tt.screen().split("\n")
    # The formatted 200-column line legitimately wraps to 3 screen rows in
    # the emulator; a leftover raw echo would add rows on top of it
    assert len(lines) == 4
    assert lines[0] == "x" * 85 and lines[1] == "x" * 85 and lines[2] == "x" * 30
    assert lines[3] == "plain"


##############################
# Code blocks                #
##############################

def test_code_block_after_table():
    tt = TinyTerminal(85)
    r, _ = make_renderer(85, stream=tt)
    feed(r, LONG_TABLE + "\n\n```python\nprint('hi')\n```\n")
    screen = tt.screen()
    assert "| Symbol | Name | Category | Notes |" not in screen
    assert "print('hi')" in screen
    assert "└" in screen


##############################
#####################################################
# Provisional pause when tables exceed the screen   #
#####################################################

def test_tall_table_pauses_and_renders_completely():
    tt = TinyTerminal(85)
    r, _ = make_renderer(85, stream=tt, term_height=12)
    feed(r, LONG_TABLE)   # No trailing newline
    r.finalize()
    out = tt.output()
    assert "Receiving..." in out              # The pause spinner was shown
    screen = tt.screen()
    assert "Receiving" not in screen          # Spinner cleared by the flush
    assert "| Symbol | Name | Category | Notes |" not in screen
    assert "┌" in screen and "└" in screen
    assert "technologist" in screen


def test_pause_flush_offset_stays_within_screen():
    height = 12
    r, stream = make_renderer(85, term_height=height)
    feed(r, LONG_TABLE)
    r.finalize()
    ups = re.findall(r"\x1b\[(\d+)A\r\x1b\[J", stream.getvalue())
    assert ups
    # The flush cursor-up must never exceed the screen: this is the
    # invariant that keeps the block top reachable while streaming
    assert int(ups[-1]) <= height - 1


def test_short_table_does_not_pause():
    r, stream = make_renderer(85, term_height=12)
    feed(r, "| a | b |\n|---|---|\n| 1 | 2 |\n")
    r.finalize()
    assert "Receiving..." not in stream.getvalue()
    assert "└" in tt_screen_of(stream)


def tt_screen_of(stream):
    # Re-render a captured byte stream through the emulator
    tt = TinyTerminal(85)
    tt.write(stream.getvalue())
    return tt.screen()


def test_non_table_echo_never_pauses():
    r, stream = make_renderer(85, term_height=4)
    feed(r, "x" * 300 + "\nplain\n")   # Echo wraps past the screen height
    r.finalize()
    # Only tables accumulate provisional output, so no pause may occur
    assert "Receiving..." not in stream.getvalue()
    assert "plain" in tt_screen_of(stream)


def test_pause_then_table_break_mid_stream():
    tt = TinyTerminal(85)
    r, _ = make_renderer(85, stream=tt, term_height=12)
    feed(r, LONG_TABLE + "\n\nAfter the table.\n")
    r.finalize()
    screen = tt.screen()
    assert "After the table." in screen
    assert "Receiving" not in screen
    assert "└" in screen
    assert "| Symbol | Name | Category | Notes |" not in screen


##############################
# Non-table pipe lines       #
##############################

def test_non_table_pipe_lines_not_duplicated():
    tt = TinyTerminal(85)
    r, _ = make_renderer(85, stream=tt)
    feed(r, "a | b\n")
    r.finalize()
    screen = tt.screen()
    # The raw echo must be cleared before the formatted line is written
    assert screen.count("a | b") == 1


def test_non_table_pipe_line_at_end_of_output():
    tt = TinyTerminal(85)
    r, _ = make_renderer(85, stream=tt)
    feed(r, "a | b")
    r.finalize()
    screen = tt.screen()
    assert screen.count("a | b") == 1


##############################
# Image blocks (KGP output)  #
##############################

class ImageTerminal(TinyTerminal):
    # TinyTerminal plus zero-width consumption of graphics APC sequences,
    # as an emulator with graphics support would render them
    def write(self, text):
        super().write(re.sub(r"\x1b_G[^\x1b]*\x1b\\", "", text))


class StubEmitter:
    # Deterministic emitter stand-in: a graphics marker plus the exact
    # cursor advance a real placement would be followed by
    BLOB = "\x1b_Ga=T,f=100,c=6,r=2,C=1,q=2;U1RVQg==\x1b\\"

    def __init__(self, rows=2, left_pad=3):
        self.rows = rows
        self.left_pad = left_pad
        self.calls = []

    def emission(self, ref, alt, term_cols):
        self.calls.append((ref, alt, term_cols))
        return " " * self.left_pad + self.BLOB + "\r" + "\n" * self.rows


def make_image_renderer(rows=2, width=85, term_height=10**6, with_emitter=True):
    formatter = MarkdownFormatter()
    emitter = StubEmitter(rows=rows) if with_emitter else None
    formatter.image_emitter = emitter
    stream = ImageTerminal(width)
    renderer = StreamingMarkdownRenderer(formatter, stream)
    renderer._term_width = width
    renderer._term_height = term_height
    renderer._update_term_size = lambda: None
    return renderer, stream, emitter


def test_image_line_replaced_by_placement():
    r, tt, emitter = make_image_renderer(rows=2)
    feed(r, "Before\n\n![tag label](x.png)\n\nAfter\n")
    r.finalize()
    screen = tt.screen()
    lines = screen.split("\n")
    assert "![" not in screen and "tag label" not in screen
    assert lines[0] == "Before" and lines[-1] == "After"
    # Before, blank, two placement rows, two blank rows (one from the
    # terminating newline the renderer adds after the block, one from
    # the blank source line), After. Batch mode produces the same
    # layout, so batch and streamed screens stay in parity
    assert len(lines) == 7, lines
    assert emitter.calls == [("x.png", "tag label", 85)]


def test_image_emission_not_followed_by_extra_newline():
    # The emission is self-contained: the renderer must add no line
    # terminator of its own, or the cursor advance would overshoot
    r, stream, emitter = make_image_renderer(rows=3)
    sink = []
    original = r._write_formatted
    def spy(text):
        sink.append(text)
        original(text)
    r._write_formatted = spy
    feed(r, "![x](p.png)\n")
    r.finalize()
    image_writes = [s for s in sink if StubEmitter.BLOB in s]
    assert len(image_writes) == 1
    assert image_writes[0].endswith("\r\n\n\n")


def test_image_line_breaks_pending_table():
    r, tt, _ = make_image_renderer()
    feed(r, "| a | b |\n|---|---|\n| 1 | 2 |\n![img](p.png)\ntail\n")
    r.finalize()
    screen = tt.screen()
    assert "┌" in screen and "tail" in screen and "![" not in screen


def test_image_line_breaks_fake_table():
    # A pending non-table pipe line must be dumped formatted exactly once
    # before the image renders
    r, tt, _ = make_image_renderer()
    feed(r, "a | b\n![x](p.png)\n")
    r.finalize()
    screen = tt.screen()
    assert screen.count("a | b") == 1
    assert "![" not in screen


def test_image_inside_code_fence_not_rendered():
    r, tt, emitter = make_image_renderer()
    feed(r, "```\n![no](p.png)\n```\n")
    r.finalize()
    screen = tt.screen()
    assert "![no](p.png)" in screen        # stays visible code content
    assert emitter.calls == []


def test_inline_image_tag_degrades_to_glyph():
    r, tt, emitter = make_image_renderer()
    feed(r, "Text with ![inline art](p.png) inside\n")
    r.finalize()
    screen = tt.screen()
    assert "⧉ inline art" in screen and "Text with" in screen and "inside" in screen
    assert "![" not in screen
    assert emitter.calls == []


def test_image_line_without_emitter_renders_placeholder():
    r, tt, _ = make_image_renderer(with_emitter=False)
    feed(r, "![gone](p.png)\n")
    r.finalize()
    screen = tt.screen()
    assert "⧉" in screen and "gone" in screen and "![" not in screen


def test_unterminated_image_line_rendered_on_finalize():
    # The image line arrives without a trailing newline at end of stream
    r, tt, emitter = make_image_renderer()
    feed(r, "lead\n![last](p.png)")
    r.finalize()
    screen = tt.screen()
    assert "![" not in screen and "lead" in screen
    assert emitter.calls == [("p.png", "last", 85)]


def test_multiple_images_on_one_line():
    r, tt, emitter = make_image_renderer(rows=1)
    feed(r, "![a](one.png) ![b](two.png)\n")
    r.finalize()
    assert "![" not in tt.screen()
    assert emitter.calls == [("one.png", "a", 85), ("two.png", "b", 85)]


def test_image_then_table_renders_both():
    r, tt, _ = make_image_renderer()
    feed(r, "![img](p.png)\n\n| a | b |\n|---|---|\n| 1 | 2 |\n")
    r.finalize()
    screen = tt.screen()
    assert "┌" in screen and "└" in screen and "![" not in screen
