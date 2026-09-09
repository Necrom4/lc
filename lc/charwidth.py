# Copyright (c) 2026 Mark Qvist - See LICENSE.md and README.md

import os
import re
import time
import select
import termios
import unicodedata

try: from lc.vendor import wcwidth as _wcwidth
except ImportError: import wcwidth as _wcwidth


############################
# Grapheme cluster scanner #
############################

# Deliberately scoped to the width-relevant subset of UAX #29: full grapheme
# clustering (Hangul jamo, Indic conjuncts et cetera) has no bearing on
# terminal cell widths, and the emoji-relevant joiners below cover the
# sequences that terminals actually render as single glyphs.

def _is_regional_indicator(char): return 0x1F1E6 <= ord(char) <= 0x1F1FF
def _is_emoji_modifier(char):     return 0x1F3FB <= ord(char) <= 0x1F3FF
def _is_zwj(char):                return char == "\u200D"
def _is_zwnj(char):               return char == "\u200C"
def _is_variation_selector(char):
    # Variation selectors proper (VS1-16 and VS17-256), plus the Tags block,
    # which is used to construct subdivision flag sequences
    return (0xFE00  <= ord(char) <= 0xFE0F  or
            0xE0100 <= ord(char) <= 0xE01EF or
            0xE0000 <= ord(char) <= 0xE007F)

def _is_grapheme_extender(char):
    # Note: emoji modifiers are category Sk, and variation selectors are Mn,
    # so the explicit checks below are not redundant with the category check.
    if unicodedata.category(char) in ("Mc", "Me", "Mn"):         return True
    if _is_emoji_modifier(char) or _is_variation_selector(char): return True
    if _is_zwj(char) or _is_zwnj(char): return True
    return False

def grapheme_clusters(text):
    # Yield the text as a sequence of grapheme clusters.
    # 
    # A cluster is a base character followed by any number of grapheme
    # extenders (combining marks, variation selectors, emoji modifiers, zero
    # width joiners and non-joiners). A ZWJ unconditionally pulls the following
    # character into its cluster, which composes emoji ZWJ chains. This is
    # deliberately looser than UAX #29 GB11 (which only joins ZWJ to
    # Extended_Pictographic), but over-glued clusters still sum to the correct
    # width, and emoji chains are the case that matters.

    i = 0; n = len(text)
    while i < n:
        cluster = text[i]; i += 1
        force_include_next = False
        while i < n:
            char = text[i]
            if force_include_next:
                cluster += char; i += 1
                force_include_next = False
                continue
            if _is_grapheme_extender(char):
                cluster += char; i += 1
                if _is_zwj(char): force_include_next = True
            else: break

        # Two consecutive regional indicators form one cluster (a flag
        # glyph). Longer runs pair up greedily from the start, leaving any
        # odd trailing indicator as a single unpaired cluster.
        if len(cluster) == 1 and _is_regional_indicator(cluster) and i < n and _is_regional_indicator(text[i]):
            cluster += text[i]; i += 1

        yield cluster


#######################
# Static width policy #
#######################

def _codepoint_width(char, ambiguous_width):
    # The East Asian Width "Ambiguous" property is resolved by configuration,
    # since terminals disagree on it per user setting (CJK vs latin context)

    if unicodedata.east_asian_width(char) == "A":
        return 2 if ambiguous_width == "wide" else 1

    w = _wcwidth.wcwidth(char)
    if w is None or w < 0: return 0
    return w

def cluster_width(cluster, ambiguous_width="narrow"):
    # Static printed width of a single grapheme cluster.
    # 
    # Emoji presentation sequences (a base character followed by VS16) are
    # width 2, per UAX #11 / UTS #51 emoji presentation rules, which modern
    # terminals implement. ZWJ chains are assumed to compose to a single glyph
    # of width 2; terminals without a composition font render the components
    # separately, which is what ground-truth calibration is for. Text
    # presentation selectors (VS15) simply fall through to the base width.

    if len(cluster) == 2 and _is_regional_indicator(cluster[0]) and _is_regional_indicator(cluster[1]):
        return 2

    contains_vs16 = False
    contains_zwj  = False
    base          = None

    for char in cluster:
        if char == "\uFE0F":      contains_vs16 = True
        elif _is_zwj(char):       contains_zwj  = True
        elif _is_grapheme_extender(char) or _is_variation_selector(char): pass
        else:                     base = char

    if base is None:  return 0 # Cluster consisting only of extenders
    if contains_vs16: return 2
    if contains_zwj:  return 2

    return _codepoint_width(base, ambiguous_width)


##################
# Width provider #
##################

# Cluster-keyed memoization. Calibrated widths are kept separately from
# statically computed ones, so configuration changes do not discard
# ground-truth measurements.
_static_cache = {}
_calibration  = {}
_ambiguous_width = "narrow"

def configure(ambiguous_width=None):
    # Set module-wide width policy configuration.
    global _ambiguous_width
    if ambiguous_width is not None:
        _ambiguous_width = ambiguous_width
        _static_cache.clear()

def apply_calibration(results):
    # Inject measured widths, overriding the static policy per cluster.
    for cluster, width in results.items():
        _calibration[cluster] = width

def clear_calibration():
    _calibration.clear()

def display_width(text):
    # Printed display width of a string, in terminal cells.
    if text.isascii() and text.isprintable(): return len(text)

    total = 0
    for cluster in grapheme_clusters(text):
        w = _calibration.get(cluster)
        if w is None:
            w = _static_cache.get(cluster)
            if w is None:
                w = cluster_width(cluster, _ambiguous_width)
                _static_cache[cluster] = w
        total += w
    return total


############################
# Ground-truth calibration #
############################

CPR_QUERY = "\x1b[6n"
CPR_RESPONSE_RE = re.compile(rb"\x1b\[(\d+);(\d+)R")

# A curated seed set covering the commonly encountered discrepancy classes.
# The calibrator accepts any sequence list, so this can be extended freely.
DEFAULT_CALIBRATION_SEEDS = (
    ["a", "\u2705"] +
    [c + "\uFE0F" for c in "⚠☺☹❤✳✴❄☀☁☂☃☄☎☘☝⚡⚙⚛⚜✈✏✂✒⌨▶◀↗‼⁉©®™"] +
    [
        "\U0001F1E9\U0001F1F0",         # Regional indicator pair (flag)
        "\U0001F9D1\u200D\U0001F4BB",   # ZWJ emoji chain
        "1\uFE0F\u20E3",                # Keycap sequence
        "\U0001F44D\U0001F3FD",         # Skin tone modifier
    ]
)

def calibrate(sequences, tty_in, tty_out=None, timeout=0.25):
    # Measure the actual printed width of each sequence on the connected
    # terminal, by printing each sequence and requesting a cursor position
    # report. Returns a dict of measured widths for the sequences that were
    # answered, and any unconsumed input bytes read while waiting, so callers
    # can push typed-ahead input back to their input handling.
    # 
    # All probes are issued in a single write and share a single terminal
    # line, so the entire calibration costs one round-trip and leaves no
    # trace on screen. Terminals answer cursor position reports in order,
    # which preserves sequence alignment. Sequences that were not answered
    # within the timeout keep their statically computed width.

    tty_out = tty_out if tty_out is not None else tty_in
    if not sequences: return {}, b""

    fd = tty_in.fileno() if hasattr(tty_in, "fileno") else tty_in
    payload = "".join("\r" + seq + CPR_QUERY for seq in sequences) + "\r\x1b[J"

    saved = None
    results = {}
    unconsumed = b""
    buffer = b""

    try:
        saved = termios.tcgetattr(fd)
        modified = list(saved)
        modified[6] = list(saved[6])   # The cc array must be copied separately
        # Disable canonical mode and echo; echoing would print the incoming
        # cursor position reports, and canonical mode would buffer them
        modified[3] &= ~(termios.ICANON | termios.ECHO)
        modified[6][termios.VMIN]  = 1
        modified[6][termios.VTIME] = 0
        termios.tcsetattr(fd, termios.TCSANOW, modified)

        if hasattr(tty_out, "write"):
            tty_out.write(payload)
            tty_out.flush()
        else:
            os.write(tty_out, payload.encode())

        deadline = time.monotonic() + timeout
        while len(results) < len(sequences):
            remaining = deadline - time.monotonic()
            if remaining <= 0: break

            ready, _, _ = select.select([fd], [], [], remaining)
            if not ready: break

            try: chunk = os.read(fd, 4096)
            except OSError: break
            if not chunk: break
            buffer += chunk

            pos = 0
            for match in CPR_RESPONSE_RE.finditer(buffer):
                unconsumed += buffer[pos:match.start()]
                col = int(match.group(2))
                # Sequences print at column zero, so the reported (1-based)
                # column minus one is the printed width
                results[sequences[len(results)]] = max(0, col - 1)
                pos = match.end()

            buffer = buffer[pos:]
            if len(results) >= len(sequences): break

        # Anything left over is typed-ahead input or non-CPR noise
        unconsumed += buffer

    finally:
        if saved is not None:
            try: termios.tcsetattr(fd, termios.TCSADRAIN, saved)
            except termios.error: pass

    return results, unconsumed
