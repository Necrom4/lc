# Copyright (c) 2026 Mark Qvist - See LICENSE.md and README.md

import os
import sys
from typing import Tuple


def terminal_size() -> Tuple[int, int]:
    # Single source of truth for terminal dimensions, shared by the markdown
    # renderer, the inline editor and anything else that measures the window.
    # An ioctl on stdout wins over COLUMNS/LINES, so a stale environment
    # cannot override the true window size of a tty. When the ioctl does not
    # answer (pipes, pagers, scripts), or answers with a zero dimension
    # (unset winsize on a fresh pty), the environment fills the gap per
    # dimension. Invalid, zero and negative environment values are ignored,
    # leaving 80x24 as the last resort.
    columns = lines = 0
    try:
        size = os.get_terminal_size(sys.stdout.fileno())
        columns, lines = size.columns, size.lines
    except Exception:
        pass

    if columns <= 0: columns = _env_dimension("COLUMNS")
    if lines <= 0:   lines   = _env_dimension("LINES")

    if columns <= 0: columns = 80
    if lines <= 0:   lines   = 24

    return columns, lines


def _env_dimension(name: str) -> int:
    try: value = int(os.environ.get(name, ""))
    except (TypeError, ValueError): return 0
    return value if value > 0 else 0


GATE_DESCRIPTIONS = { 0: "read-only operations",
                      1: "file write operations",
                      2: "command execution (read-only)",
                      3: "destructive execution" }

SYSTEM_ICON        = "⚙"
THINKING_ICON      = "⧖"
DONE_THINKING_ICON = "⧗"
IMAGE_ICON         = "⧉"

SPINNER_FRAMES = ['□□□□□□□□', '■□□□□□□□', '□■□□□□□□', '□□■□□□□□', '□□□■□□□□', '□□□□■□□□', '□□□□□■□□', '□□□□□□■□',
                  '□□□□□□□■', '□□□□■■□□', '□□□□□■■□', '■□■□□□□□', '□■□■□□□□', '□□■□■□□□', '□□□■□■□□', '□□□□■□■□',
                  '□□□□□■□■', '■□□■□□■□', '□■□□■□□■', '□□□□■■□■', '□■□■□□□□', '□■■□■□□□', '□□■□■■□□', '□□□■■□■□',
                  '□□□□■□■■', '■□■□■□■□', '□■□■□■□■', '■■■□■□□□', '□□■□■□■□', '□□□■□■□■', '□■■□■□□□', '□■□■□■□□',
                  '□□■□□■■□', '□□□■□■□■', '■□■■□■□□', '□■□□□□■□', '□□■■□■□■', '■□■□■□■□', '□■□■■□□■']