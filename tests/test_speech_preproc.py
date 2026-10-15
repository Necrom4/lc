import os
import sys

# Import from the source tree, not a potentially stale installation
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from lc.planes import TTYRenderer
from lc.rendering.speech import StreamingSpeechPreprocessor


def test_speech_standalone_image_line():
    p = StreamingSpeechPreprocessor()
    out = p.feed("![Sales chart](plots/q3.png)\n")
    out += p.finalize()
    assert "![" not in out and "(" not in out
    assert "Sales chart" in out and "Image" in out


def test_speech_inline_image_tag_reduces_to_alt():
    p = StreamingSpeechPreprocessor()
    out = p.feed("See the ![pipeline diagram](docs/p.png) above.\n")
    out += p.finalize()
    assert "![" not in out and "docs/p.png" not in out
    assert "pipeline diagram" in out


def test_speech_image_without_alt():
    p = StreamingSpeechPreprocessor()
    out = p.feed("![](assets/logo.png)\n")
    out += p.finalize()
    assert "![" not in out and "assets" not in out
    assert "(see image)" in out


def test_speech_image_in_code_block_skipped():
    p = StreamingSpeechPreprocessor()
    out = p.feed("```\n![example](inline.png)\n```\n")
    out += p.finalize()
    assert "example" not in out and "inline.png" not in out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        exit(1)
    if not os.path.isfile(os.path.expanduser(sys.argv[1])):
        exit(2)

    t = TTYRenderer
    pre = StreamingSpeechPreprocessor()

    with open(os.path.expanduser(sys.argv[1]), "r") as f:
        d = f.read()

    clean = pre.feed(d)
    final = pre.finalize()
    if final:
        clean = (clean + "\n\n" + final) if clean else final

    blocks = t._split_speech_into_blocks(clean, t.SPEECH_BLOCK_MAX_CHARS)
    for b in blocks:
        print("--- BLOCK ---")
        print(b)
