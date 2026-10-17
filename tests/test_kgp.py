# Tests for the Kitty graphics protocol primitives: control sequence
# emission, base64 chunking and response parsing. No terminal required.

import base64
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lc.rendering import kgp


APC_SEQ_RE = re.compile(r"\x1b_G([^;]*);([^\x1b]*)\x1b\\")


def test_place_single_chunk_control_data():
    seq = kgp.place(b"abcd", 10, 4)
    assert seq == "\x1b_Ga=T,f=100,c=10,r=4,C=1,q=2;YWJjZA==\x1b\\"


def test_place_control_keys():
    # Quiet mode on both response classes, no cursor movement, PNG format,
    # explicit cell rectangle
    control = kgp.place(b"", 1, 1).split(";")[0]
    keys = dict(kv.split("=") for kv in control[len("\x1b_G"):].split(","))
    assert keys["a"] == "T" and keys["f"] == "100"
    assert keys["C"] == "1" and keys["q"] == "2"
    assert keys["c"] == "1" and keys["r"] == "1"


def test_empty_payload_single_sequence():
    seq = kgp.transmission(b"", b"a=T,f=100")
    assert seq.count("\x1b_G") == 1 and "m=" not in seq
    assert seq == "\x1b_Ga=T,f=100;\x1b\\"


def test_chunk_boundaries():
    # A payload whose base64 form spans several 4096-byte chunks: the
    # first chunk carries the control data plus m=1, middle chunks are
    # bare m=1 continuations, and only the final chunk closes with m=0
    payload = b"\xa5" * 15000
    seq = kgp.transmission(payload, b"a=T,f=100")
    encoded = base64.b64encode(payload)
    expected_chunks = math.ceil(len(encoded) / kgp.CHUNK_SIZE)

    assert seq.count("\x1b_G") == expected_chunks
    parts = APC_SEQ_RE.findall(seq)
    assert len(parts) == expected_chunks

    control, first_chunk = parts[0]
    assert control == "a=T,f=100,m=1"
    for middle_control, _ in parts[1:-1]:
        assert middle_control == "m=1"
    assert parts[-1][0] == "m=0"

    # Payloads must reassemble losslessly across chunk boundaries
    reassembled = base64.b64decode("".join(chunk for _, chunk in parts))
    assert reassembled == payload


def test_exact_chunk_boundary():
    # Base64 length exactly a multiple of the chunk size: the last chunk
    # is full and no empty trailing chunk is emitted
    payload = b"x" * 6144             # encodes to exactly 8192 characters
    seq = kgp.transmission(payload, b"a=T")
    parts = APC_SEQ_RE.findall(seq)
    assert len(parts) == 2
    assert parts[0][0] == "a=T,m=1" and parts[1][0] == "m=0"
    assert all(len(chunk) == 4096 for _, chunk in parts)


def test_all_output_is_ascii_text():
    # Emission flows through the text-mode output stream
    seq = kgp.place(bytes(range(256)), 4, 4)
    seq.encode("ascii")


def test_query_response_parsing():
    assert kgp.KITTY_QUERY_RESPONSE_RE.search(b"\x1b_Gi=31;OK\x1b\\")
    assert not kgp.KITTY_QUERY_RESPONSE_RE.search(b"\x1b_Gi=32;OK\x1b\\")
    assert not kgp.KITTY_QUERY_RESPONSE_RE.search(b"\x1b[?61;2c")


def test_cell_size_response_parsing():
    match = kgp.CELL_SIZE_RESPONSE_RE.search(b"junk\x1b[4;34;12t\x1b[?61;2c")
    assert match and match.group("w") == b"12" and match.group("h") == b"34"


def test_winsize_cell_derivation():
    assert kgp._cell_size_from_winsize((50, 200, 1000, 2000)) == (5, 40)
    assert kgp._cell_size_from_winsize((50, 200, 0, 0)) is None      # no pixel info
    assert kgp._cell_size_from_winsize((0, 0, 0, 0)) is None
    assert kgp._cell_size_from_winsize((10, 10, 4000, 100)) is None  # implausible aspect


def test_capability_cache_hooks():
    kgp.reset_caches()
    kgp.force_support(status=True, cell_size=(9, 18))
    assert kgp.is_supported() is True
    assert kgp.get_cell_size() == (9, 18)
    kgp.reset_caches()
    kgp.force_support(status=False)
    assert kgp.is_supported() is False
    kgp.reset_caches()


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"\nAll {len(tests)} tests passed")


##############################
# Response framing           #
##############################

def test_framing_empty_incomplete():
    assert kgp._responses_complete(b"") is False


def test_framing_kitty_apc():
    assert kgp._responses_complete(b"\x1b_Gi=31;OK\x1b\\") is True
    assert kgp._responses_complete(b"\x1b_Gi=31;OK") is False        # no ST
    assert kgp._responses_complete(b"\x1b_Gi=31;OK\x1b") is False    # ST split
    assert kgp._responses_complete(b"\x1b_Gi=31;FOO\x07") is True    # BEL


def test_framing_csi():
    assert kgp._responses_complete(b"\x1b[4;31;14t") is True         # cell size
    assert kgp._responses_complete(b"\x1b[?62;52;c") is True         # DA1
    assert kgp._responses_complete(b"\x1b[23;1R") is True            # CPR
    assert kgp._responses_complete(b"\x1b[4;31;14") is False         # no final
    assert kgp._responses_complete(b"\x1b[4;31;14t\x1b") is False    # dangling


def test_framing_concatenated():
    # The exact burst from the leak bug: cell-size reply followed by DA1
    assert kgp._responses_complete(b"\x1b[4;31;14t\x1b[?62;52;c") is True
    assert kgp._responses_complete(b"\x1b[4;31;14t\x1b[?62;52;") is False
    # Kitty reply followed by more
    burst = b"\x1b_Gi=31;OK\x1b\\" + b"\x1b[4;31;14t" + b"\x1b[?62;52;c"
    assert kgp._responses_complete(burst) is True
    assert kgp._responses_complete(burst[:-1]) is False


def test_framing_rejects_non_response_bytes():
    assert kgp._responses_complete(b"abc") is False
    assert kgp._responses_complete(b"Gi=31;OK") is False             # stripped body
    assert kgp._responses_complete(b"a\x1b[23;1R") is False          # typed-ahead
    assert kgp._responses_complete(b"\x1b") is False                 # bare ESC
