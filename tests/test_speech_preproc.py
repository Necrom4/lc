import os
import sys

# Import from the source tree, not a potentially stale installation
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from lc.planes import TTYRenderer
from lc.rendering.speech import StreamingSpeechPreprocessor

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
