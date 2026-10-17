# Copyright (c) 2026 Mark Qvist - See LICENSE.md and README.md

# Kitty Graphics Protocol primitives: control sequences, chunked base64
# transmission, and one-time terminal capability & cell-metrics probing.
#
# Support detection and cell size are resolved once, before any output, in
# the same startup phase as the character-width calibration - at a point
# where nothing else reads stdin, so query responses can never race with the
# editor. All runtime emission runs in quiet mode (q=2), suppressing both
# OK and error responses, so no terminal reply bytes can leak into the
# input stream mid-session.

import os
import re
import select
import sys
import time

from base64 import standard_b64encode

try: import termios
except Exception: termios = None

APC = b"\x1b_"
ST  = b"\x1b\\"

# Graphics command introducer: an APC code carrying the "G" command
GRAPHICS = APC + b"G"

# Maximum payload (base64) per transmission chunk, per the protocol spec
CHUNK_SIZE = 4096

# Support query (payload is base64 of one RGBA pixel; expects "i=31;OK")
KITTY_QUERY = b"\x1b_Ga=q,t=d,i=31,f=24,s=1,v=1,C=1,c=1,r=1;AAAA\x1b\\"
KITTY_QUERY_RESPONSE_RE = re.compile(b"\x1b_Gi=31;(?P<message>[^\x1b]*)\x1b\\\\")

# Cell size in pixels (XTWINOPS 16), with primary DA appended to force a
# reply from terminals that answer device queries in FIFO order
CELL_SIZE_PX = b"\x1b[16t"
DA1 = b"\x1b[c"
CELL_SIZE_RESPONSE_RE = re.compile(b"\x1b\\[4;(?P<h>\\d+);(?P<w>\\d+)t")

QUERY_TIMEOUT = 0.3

# Once the buffer holds one or more complete responses, wait out this quiet
# period before returning, so concatenated replies (16t followed by DA1)
# are all collected
RESPONSE_GAP = 0.05

# Window used to discard input already queued before a query is written
PREDRAIN_WINDOW = 0.01

# Last-resort cell metrics when neither TIOCGWINSZ nor XTWINOPS report
# pixel dimensions. Only the 1:2 aspect matters: the emulator performs
# the actual image scaling, our numbers only pick the cell rectangle.
DEFAULT_CELL_SIZE = (1, 2)

# Process-level capability caches
_kitty_supported = None
_cell_size = None
_cell_size_queried = False
_query_failed = False

# Last raw terminal query responses, for diagnostics
last_query_response = bytearray()
last_kitty_response = bytearray()


def _open_tty():
    # Opens the active terminal for reading and writing
    for stream in ("out", "in", "err"):
        try: return os.open(os.ttyname(getattr(sys, "__std%s__" % stream).fileno()), os.O_RDWR)
        except (OSError, AttributeError, ValueError): continue
    try: return os.open("/dev/tty", os.O_RDWR | os.O_NOCTTY)
    except OSError: return -1


def _responses_complete(data: bytes) -> bool:
    # True when the buffer is non-empty and consists entirely of complete
    # terminal responses: CSI sequences terminated by a final byte
    # (0x40-0x7E), and OSC/APC/DCS/PM/SOS string sequences terminated by
    # BEL or ST (ESC \). Concatenated responses are all parsed, so a buffer
    # holding a cell-size reply followed by a DA1 reply is complete only
    # once both have terminated. A partial trailing sequence, or a
    # non-response byte (typed input), makes the buffer incomplete.
    #
    # Replacing the old "ends with ESC \ or c" heuristic, this prevents a
    # late reply to a previous query from being misattributed to the next
    # one, which used to cut the second read short and orphan its own
    # replies into the input stream.
    if not data: return False

    i, n = 0, len(data)
    while i < n:
        if data[i] != 0x1b: return False
        if i + 1 >= n: return False

        c = data[i + 1]
        if c == 0x5b:  # CSI
            j = i + 2
            while j < n and not (0x40 <= data[j] <= 0x7e):
                if data[j] == 0x1b: return False   # unterminated, new sequence
                j += 1
            if j >= n: return False
            i = j + 1

        elif c in (0x5d, 0x5f, 0x50, 0x58, 0x5e):  # OSC APC DCS PM SOS
            j = i + 2
            while j < n:
                if data[j] == 0x07: j += 1; break
                if data[j] == 0x1b and j + 1 < n and data[j + 1] == 0x5c: j += 2; break
                j += 1
            else:
                return False
            i = j

        else:
            return False

    return True


def query_tty(request: bytes, timeout: float = QUERY_TIMEOUT) -> bytes:
    # Sends a query to the terminal and returns the raw response, or b""
    # on any failure or timeout. Reads until the buffer holds one or more
    # complete responses followed by a short quiet period, so multi-part
    # replies are collected promptly and partial replies are never treated
    # as settled. Never blocks longer than the deadline.
    global _query_failed
    if _query_failed or not termios: return b""

    fd = _open_tty()
    if fd == -1:
        _query_failed = True
        return b""

    try: os.set_blocking(fd, False)
    except OSError: pass

    old_attr = termios.tcgetattr(fd)
    new_attr = termios.tcgetattr(fd)
    # Raw-ish mode: canonical mode would buffer the query responses until
    # a newline, which they never contain, and echo would print them
    new_attr[3] &= ~(termios.ECHO | termios.ICANON)
    new_attr[6][termios.VMIN] = 0
    new_attr[6][termios.VTIME] = 0
    try:
        # TCSANOW, not TCSAFLUSH: the latter drains the output queue and
        # can block indefinitely on some pseudo-terminals
        termios.tcsetattr(fd, termios.TCSANOW, new_attr)

        # Discard input that has already arrived - typically a reply to an
        # earlier query that missed its window. Without this, the reply
        # would be misattributed to this query, this query's own replies
        # would then be orphaned, and both would leak into the editor.
        # Only already-queued bytes are dropped, so this costs no time.
        try:
            while True:
                ready, _, _ = select.select([fd], [], [], PREDRAIN_WINDOW)
                if not ready: break
                chunk = os.read(fd, 65536)
                if not chunk: break
        except (OSError, BlockingIOError): pass

        try: os.write(fd, request)
        except (BlockingIOError, OSError): return b""

        response = bytearray()
        deadline = time.monotonic() + timeout
        settled_at = None
        while True:
            now = time.monotonic()
            if response and _responses_complete(response):
                if settled_at is None: settled_at = now + RESPONSE_GAP
                if now >= settled_at: break
                wait = min(settled_at - now, deadline - now)
            else:
                settled_at = None
                wait = deadline - now
            if wait <= 0: break
            try: ready, _, _ = select.select([fd], [], [], wait)
            except (OSError, ValueError): break
            if not ready: continue
            try: chunk = os.read(fd, 4096)
            except (BlockingIOError, OSError): continue
            if not chunk: break
            response += chunk

        last_query_response[:] = response
        return bytes(response)

    finally:
        try: termios.tcsetattr(fd, termios.TCSANOW, old_attr)
        except (termios.error, OSError): pass
        os.close(fd)


def _cell_size_from_winsize(buf) -> tuple:
    # Interprets a TIOCGWINSZ buffer (rows, cols, xpixel, ypixel) as a
    # cell size in pixels. Returns None when unavailable or implausible
    rows, cols, xpix, ypix = buf
    if not (cols and rows and xpix and ypix): return None
    cell_w, cell_h = max(1, xpix // cols), max(1, ypix // rows)
    if not (0.1 <= cell_w / cell_h <= 1.5):
        # Terminal cells should be as wide as, or narrower than, tall;
        # anything far outside that range is bogus winsize reporting
        return None
    return (cell_w, cell_h)


def _query_cell_size() -> tuple:
    # Determines the current cell size in pixels, or None if unknown
    fd = _open_tty()
    if fd != -1:
        try:
            import array
            import fcntl
            buf = array.array("H", [0, 0, 0, 0])
            fcntl.ioctl(fd, termios.TIOCGWINSZ, buf)
            cell = _cell_size_from_winsize(buf)
            if cell is not None: return cell
        except (OSError, ImportError): pass
        finally: os.close(fd)

    # Fall back to XTWINOPS 16, with DA1 appended to hasten the reply
    response = query_tty(CELL_SIZE_PX + DA1)
    if response:
        match = CELL_SIZE_RESPONSE_RE.search(response)
        if match: return (int(match.group("w")), int(match.group("h")))
    return None


def is_supported() -> bool:
    # Whether the connected terminal understands the graphics protocol.
    # Resolved once and cached; False when no terminal is attached.
    global _kitty_supported
    if _kitty_supported is None:
        response = query_tty(KITTY_QUERY)
        last_kitty_response[:] = response
        _kitty_supported = bool(response and KITTY_QUERY_RESPONSE_RE.search(response))
    return _kitty_supported


def get_cell_size() -> tuple:
    # Cell size in pixels as (width, height), or None if unknown. A failed
    # query is remembered too: emissions must never re-pay the round trip
    global _cell_size, _cell_size_queried
    if _cell_size is None and not _cell_size_queried:
        _cell_size = _query_cell_size()
        _cell_size_queried = True
    return _cell_size


def probe() -> bool:
    # Performs the one-time capability and metrics probes, ahead of any
    # output. Returns the graphics-support status
    is_supported()
    get_cell_size()
    return is_supported()


def transmission(payload: bytes, control: bytes) -> str:
    # Encodes a graphics transmission as terminal-ready text, chunking the
    # base64 payload into spec-conforming pieces (m=1 continues, m=0 ends).
    # Only the first chunk carries the full control data.
    encoded = standard_b64encode(payload)
    chunks = [encoded[i:i + CHUNK_SIZE] for i in range(0, len(encoded), CHUNK_SIZE)]
    if not chunks: chunks = [b""]

    out = []
    for index in range(len(chunks)):
        if len(chunks) == 1:                    chunk_control = control
        elif index == 0:                        chunk_control = control + b",m=1"
        elif index == len(chunks) - 1:          chunk_control = b"m=0"
        else:                                   chunk_control = b"m=1"
        out.append((GRAPHICS + chunk_control + b";" + chunks[index] + ST).decode("ascii"))

    return "".join(out)


def place(png: bytes, cols: int, rows: int) -> str:
    # Transmit-and-display in a single action, anchored at the current
    # cursor cell and scaled to cols x rows cells by the emulator. C=1
    # leaves the cursor in place; q=2 suppresses all terminal responses.
    # The caller advances the cursor past the placement rectangle.
    return transmission(png, b"a=T,f=100,c=%d,r=%d,C=1,q=2" % (cols, rows))


#############
# Test hook #
#############

def reset_caches() -> None:
    global _kitty_supported, _cell_size, _cell_size_queried, _query_failed
    _kitty_supported = None
    _cell_size = None
    _cell_size_queried = False
    _query_failed = False
    last_query_response[:] = b""
    last_kitty_response[:] = b""


def force_support(status: bool = None, cell_size: tuple = None) -> None:
    # Forces cached capability values, bypassing the probes
    global _kitty_supported, _cell_size, _cell_size_queried
    if status is not None: _kitty_supported = bool(status)
    if cell_size is not None:
        _cell_size = cell_size
        _cell_size_queried = True
