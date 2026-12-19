# Tests for lc.charwidth: grapheme cluster scanning, the static cluster
# width policy, the memoized width provider, and ground-truth calibration
# via cursor position reports (exercised against a pseudo-terminal).

import os
import pty
import select
import threading
import time

import pytest

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lc import charwidth
from lc.rendering.markdown import MarkdownFormatter


@pytest.fixture(autouse=True)
def _reset_width_state():
    # The width provider carries module-global state; reset it around every
    # test so ordering cannot leak configuration or calibration between tests
    yield
    charwidth.clear_calibration()
    charwidth.configure(ambiguous_width="narrow")


######################################
# Grapheme cluster scanner           #
######################################

def test_clusters_ascii():
    assert list(charwidth.grapheme_clusters("abc")) == ["a", "b", "c"]
    assert list(charwidth.grapheme_clusters("")) == []


def test_clusters_vs16_sequence():
    assert list(charwidth.grapheme_clusters("⚠️")) == ["⚠️"]


def test_clusters_zwj_chain():
    assert list(charwidth.grapheme_clusters("🧑‍💻")) == ["🧑‍💻"]
    assert list(charwidth.grapheme_clusters("👨‍👩‍👧")) == ["👨‍👩‍👧"]


def test_clusters_ri_pair_and_triple():
    assert list(charwidth.grapheme_clusters("🇩🇰")) == ["🇩🇰"]
    # Odd runs pair greedily from the start
    assert list(charwidth.grapheme_clusters("🇦🇧🇨")) == ["🇦🇧", "🇨"]


def test_clusters_tag_sequence():
    # Subdivision flag (Scottish flag): base + tag spec + terminator
    assert len(list(charwidth.grapheme_clusters("🏴󠁧󠁢󠁳󠁣󠁴󠁿"))) == 1


def test_clusters_keycap():
    assert list(charwidth.grapheme_clusters("1️⃣")) == ["1️⃣"]


def test_clusters_skin_tone():
    assert list(charwidth.grapheme_clusters("👍🏽")) == ["👍🏽"]


def test_clusters_zwnj_absorbed():
    # ZWNJ joins into the cluster but does not compose an emoji chain
    assert list(charwidth.grapheme_clusters("ن\u200Cص")) == ["ن\u200C", "ص"]


def test_clusters_trailing_zwj():
    assert list(charwidth.grapheme_clusters("a\u200D")) == ["a\u200D"]


def test_clusters_leading_extender():
    # A string that starts with an extender forms its own cluster
    assert list(charwidth.grapheme_clusters("\u0301a")) == ["\u0301", "a"]


def test_clusters_combining_mark():
    assert list(charwidth.grapheme_clusters("e\u0301")) == ["e\u0301"]


##################################
# Static cluster width policy    #
##################################

def test_cluster_width_vs16_is_wide():
    # Emoji presentation sequences are width 2 per UAX #11 / UTS #51
    assert charwidth.cluster_width("⚠️") == 2
    assert charwidth.cluster_width("☺️") == 2


def test_cluster_width_vs15_text_presentation():
    # VS15 requests text presentation: the base width applies
    assert charwidth.cluster_width("⚠\uFE0E") == 1


def test_cluster_width_ri_pair():
    assert charwidth.cluster_width("🇩🇰") == 2


def test_cluster_width_zwj_chain():
    # Static prior: composition to a single wide glyph
    assert charwidth.cluster_width("🧑‍💻") == 2


def test_cluster_width_zwnj_not_widened():
    # ZWNJ must not trigger the emoji composition width
    clusters = list(charwidth.grapheme_clusters("ن\u200Cص"))
    assert charwidth.cluster_width(clusters[0]) == 1


def test_cluster_width_skin_tone():
    assert charwidth.cluster_width("👍🏽") == 2


def test_cluster_width_keycap():
    assert charwidth.cluster_width("1️⃣") == 2


def test_cluster_width_extender_only():
    assert charwidth.cluster_width("\u0301") == 0
    assert charwidth.cluster_width("\u200D") == 0


def test_cluster_width_base():
    assert charwidth.cluster_width("a") == 1
    assert charwidth.cluster_width("✅") == 2
    assert charwidth.cluster_width("e\u0301") == 1


def test_cluster_width_ambiguous_configurable():
    assert charwidth.cluster_width("±", "narrow") == 1
    assert charwidth.cluster_width("±", "wide") == 2


##########################
# Width provider         #
##########################

def test_display_width_mixed():
    assert charwidth.display_width("a⚠️b") == 4
    assert charwidth.display_width("🇩🇰 flag") == 7
    assert charwidth.display_width("") == 0
    assert charwidth.display_width("hello") == 5


def test_display_width_control_characters_are_zero():
    assert charwidth.display_width("\n\r\t") == 0
    assert charwidth.display_width("a\nb") == 2


def test_calibration_overrides_static_policy():
    assert charwidth.display_width("🧑‍💻") == 2
    # A terminal without a composition font truthfully reports 4
    charwidth.apply_calibration({"🧑‍💻": 4})
    assert charwidth.display_width("🧑‍💻") == 4
    charwidth.clear_calibration()
    assert charwidth.display_width("🧑‍💻") == 2


def test_ambiguous_width_configuration():
    charwidth.configure(ambiguous_width="narrow")
    assert charwidth.display_width("±") == 1
    charwidth.configure(ambiguous_width="wide")
    assert charwidth.display_width("±") == 2
    charwidth.configure(ambiguous_width="narrow")
    assert charwidth.display_width("±") == 1


def test_seed_widths_are_sane():
    for seq in charwidth.DEFAULT_CALIBRATION_SEEDS:
        assert 0 <= charwidth.display_width(seq) <= 4


###########################
# Cluster-safe truncation #
###########################

def test_truncate_ascii():
    fmt = MarkdownFormatter()
    assert fmt._truncate_cell("hello world", 6) == "hello…"


def test_truncate_no_truncation_when_fits():
    fmt = MarkdownFormatter()
    assert fmt._truncate_cell("hello", 10) == "hello"


def test_truncate_keeps_clusters_intact():
    fmt = MarkdownFormatter()
    # Per-codepoint truncation would bisect the ZWJ sequence after 🧑
    out = fmt._truncate_cell("ab🧑‍💻cd", 5)
    assert out == "ab🧑‍💻…"
    assert charwidth.display_width(out) == 5


def test_truncate_never_exceeds_width():
    fmt = MarkdownFormatter()
    out = fmt._truncate_cell("🧑‍💻🧑‍💻🧑‍💻", 4)
    assert out == "🧑‍💻…"
    assert charwidth.display_width(out) <= 4


#############################################
# Ground-truth calibration via CPR          #
#############################################

def _spawn_responder(master, seqs, widths, prefix=b"", suffix=b"", bytewise=False):
    def responder():
        buf = b""
        seen = 0
        while seen < len(seqs):
            ready, _, _ = select.select([master], [], [], 2.0)
            if not ready: return
            try: chunk = os.read(master, 4096)
            except OSError: return
            if not chunk: return
            buf += chunk
            seen = buf.count(b"\x1b[6n")

        reply = b"".join(f"\x1b[1;{w + 1}R".encode() for w in widths)
        if bytewise:
            for i in range(len(reply)):
                os.write(master, reply[i:i + 1])
                time.sleep(0.001)
        else:
            os.write(master, prefix + reply + suffix)

    thread = threading.Thread(target=responder, daemon=True)
    thread.start()
    return thread


def test_calibrate_with_responder():
    master, slave = pty.openpty()
    seqs = ["a", "⚠️", "🧑‍💻", "🇩🇰"]
    widths = [1, 2, 2, 2]

    thread = _spawn_responder(master, seqs, widths)
    results, unconsumed = charwidth.calibrate(seqs, slave, slave, timeout=2.0)
    thread.join(2)
    os.close(master); os.close(slave)

    assert results == dict(zip(seqs, widths))
    assert unconsumed == b""


def test_calibrate_reassembles_split_responses():
    master, slave = pty.openpty()
    seqs = ["⚠️", "🇩🇰"]
    widths = [2, 2]

    thread = _spawn_responder(master, seqs, widths, bytewise=True)
    results, unconsumed = charwidth.calibrate(seqs, slave, slave, timeout=2.0)
    thread.join(2)
    os.close(master); os.close(slave)

    assert results == dict(zip(seqs, widths))
    assert unconsumed == b""


def test_calibrate_unconsumed_input():
    master, slave = pty.openpty()
    seqs = ["a", "⚠️"]
    widths = [1, 2]

    # Junk before the responses and after the last response must be
    # returned to the caller rather than swallowed
    thread = _spawn_responder(master, seqs, widths, prefix=b"XYZ", suffix=b"TAIL")
    results, unconsumed = charwidth.calibrate(seqs, slave, slave, timeout=2.0)
    thread.join(2)
    os.close(master); os.close(slave)

    assert results == dict(zip(seqs, widths))
    assert b"XYZ" in unconsumed
    assert b"TAIL" in unconsumed


def test_calibrate_timeout_keeps_prior():
    master, slave = pty.openpty()
    start = time.monotonic()
    results, unconsumed = charwidth.calibrate(["a", "⚠️"], slave, slave, timeout=0.2)
    elapsed = time.monotonic() - start
    os.close(master); os.close(slave)

    assert results == {}
    assert unconsumed == b""
    assert 0.15 <= elapsed < 1.0


def test_calibrate_empty_sequence_list():
    master, slave = pty.openpty()
    results, unconsumed = charwidth.calibrate([], slave, slave, timeout=0.1)
    os.close(master); os.close(slave)
    assert results == {} and unconsumed == b""


def test_calibrate_integrates_with_provider():
    master, slave = pty.openpty()
    seqs = ["🧑‍💻"]
    widths = [4]   # A terminal without a composition font

    thread = _spawn_responder(master, seqs, widths)
    results, _ = charwidth.calibrate(seqs, slave, slave, timeout=2.0)
    thread.join(2)
    os.close(master); os.close(slave)

    charwidth.apply_calibration(results)
    assert charwidth.display_width("🧑‍💻") == 4
