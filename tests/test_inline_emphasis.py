# Regression tests for inline emphasis boundaries and code/emphasis
# adjacency in MarkdownFormatter._format_inline. Covers:
#
#   - intra-word underscores stay literal: snake_case mentions and
#     numbered field lists (var_1 ... var_2) must never become italic runs
#   - properly delimited underscore emphasis (_i_, __b__) still styles,
#     including punctuation and placeholder (code span) delimiters
#   - asterisk intra-word emphasis (a*b*c) remains legal
#   - code spans adjacent to emphasis with no separating space render both
#     styles correctly in every permutation (code, bold, italic, strike,
#     nested, back-to-back)
#   - content inside code spans (**, _, ~~) stays literal
#   - trailing-underscore labels (label_: value) stay literal

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lc.rendering.markdown import MarkdownFormatter

ANSI_RE = re.compile(r'\x1b\[[0-9;]*m')

ITALIC = "\x1b[3m"
BOLD   = "\x1b[1m"
CODE   = "\x1b[48;5;238m"


def clean(text: str) -> str:
    return ANSI_RE.sub('', text)


def fmt(text: str) -> str:
    return MarkdownFormatter(wrap=False).format_line(text)


##############################
# Underscore boundaries      #
##############################

def test_numbered_fields_not_italicised():
    out = fmt("Set variable var_1 and then var_2 to zero.")
    assert ITALIC not in out
    assert clean(out) == "Set variable var_1 and then var_2 to zero."


def test_snake_case_not_italicised():
    out = fmt("Use config_file_name and script_file_name together.")
    assert ITALIC not in out
    assert clean(out) == "Use config_file_name and script_file_name together."


def test_intra_word_underscores_stay_literal():
    out = fmt("The some_word_here_text pattern.")
    assert ITALIC not in out
    assert clean(out) == "The some_word_here_text pattern."


def test_trailing_underscore_label_literal():
    out = fmt("label_: value with trail_ underscores")
    assert ITALIC not in out
    assert clean(out) == "label_: value with trail_ underscores"


def test_delimited_underscore_emphasis_still_styles():
    assert ITALIC in fmt("A _real italic_ runs here.")
    assert BOLD   in fmt("A __real bold__ runs here.")


def test_punctuation_delimited_underscore_emphasis():
    out = fmt("Paren delimiters (__b__) and (_i_) work")
    assert BOLD in out and ITALIC in out
    assert clean(out) == "Paren delimiters (b) and (i) work"


def test_underscore_emphasis_adjacent_to_code():
    # Code spans are extracted to non-word placeholders before emphasis
    # processing, so they act as valid underscore delimiters
    for src, expected in (
        ("`code`_italic_ tail",  "codeitalic tail"),
        ("_italic_`code` tail",  "italiccode tail"),
    ):
        out = fmt(src)
        assert ITALIC in out and CODE in out, src
        assert clean(out) == expected, src


def test_asterisk_intra_word_emphasis_stays_legal():
    out = fmt("Intra-word asterisk a*b*c stays legal")
    assert ITALIC in out
    assert clean(out) == "Intra-word asterisk abc stays legal"


##############################
# Code/emphasis adjacency    #
##############################

def test_code_then_bold_adjacent():
    out = fmt("A `code`**bold** tail")
    assert CODE in out and BOLD in out
    assert clean(out) == "A codebold tail"
    assert "**" not in clean(out)


def test_bold_then_code_adjacent():
    out = fmt("A **bold**`code` tail")
    assert CODE in out and BOLD in out
    assert clean(out) == "A boldcode tail"


def test_code_then_strike_adjacent():
    out = fmt("A `code`~~strike~~ tail")
    assert CODE in out and "\x1b[9m" in out
    assert clean(out) == "A codestrike tail"


def test_bold_wrapping_code():
    out = fmt("A **`code`** tail")
    assert CODE in out and BOLD in out
    assert clean(out) == "A code tail"


def test_code_inside_bold():
    out = fmt("A **bold `code` bold** tail")
    assert CODE in out and BOLD in out
    assert clean(out) == "A bold code bold tail"


def test_back_to_back_code_spans():
    out = fmt("A `a``b` tail")
    assert clean(out) == "A ab tail"


def test_code_content_stays_literal():
    out = fmt("A `**not bold**` tail")
    # the stars survive verbatim inside the code span...
    assert "**not bold**" in clean(out)
    # ...and no bold style was opened around them
    assert BOLD not in out


def test_code_protects_underscores_and_strikes():
    out = fmt("A `a_b ~~c~~` tail")
    assert clean(out) == "A a_b ~~c~~ tail"
    assert ITALIC not in out


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
