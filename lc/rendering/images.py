# Copyright (c) 2026 Mark Qvist - See LICENSE.md and README.md

# Image output for the markdown renderers.
#
# The emitter turns a markdown image reference into a self-contained block of
# terminal output: a Kitty graphics placement that is anchored to the text
# grid, scrolls with the scrollback, and leaves the cursor at column zero of
# the first row below the image. Placements are one-shot fire-and-forget
# events: no image ids, no store, no explicit deletes. The emulator anchors
# them in the scrollback and self-manages its storage quota.
#
# Every emission - rendered image or degraded placeholder - is a complete,
# newline-terminated write, so callers can splice it into the streaming
# output flow without special-casing anything.
#
# Sizing policy: render as close to native pixel dimensions as the terminal
# allows, clamped to the full terminal width minus a two-column gutter, and
# centered within the remaining space. No vertical clamp: excessively tall
# images render in full and scroll natively. The terminal performs all image
# scaling; we only choose the cell rectangle.

import os

from pathlib import Path
from urllib.parse import unquote, urlparse

from lc.rendering import imgconv, kgp
from lc.rendering.util import IMAGE_ICON

DIM   = "\033[2m"
RESET = "\033[0m"


class ImageEmitter:
    GUTTER = 2                 # Columns reserved at the right terminal edge
    MIN_COLS = 4               # Layout floor for degenerate widths

    def __init__(self, working_dir=None, source_limit_mb: int = 8):
        self.working_dir = Path(working_dir) if working_dir else Path.cwd()
        self.source_limit = max(1, int(source_limit_mb)) * 1024 * 1024

    def emission(self, ref: str, alt: str, term_cols: int) -> str:
        # Renders one image reference as terminal output. Never raises:
        # every failure path degrades to a placeholder line.
        try:
            path = self._resolve(ref)
            image = imgconv.load_image(path, self.source_limit)
            cols, rows, left_pad = self._layout(image, term_cols)
        except imgconv.ConversionError as e:
            return self.placeholder(alt, ref, str(e))
        except (OSError, ValueError):
            return self.placeholder(alt, ref, "could not load image")

        # C=1 placement leaves the cursor on the pad; CR back to column zero,
        # then LF the full height so the block is newline-terminated content
        return (" " * left_pad + kgp.place(image.png, cols, rows) +
                "\r" + "\n" * max(rows-1,2) )

    def placeholder(self, alt: str, ref: str, reason: str = None) -> str:
        label = alt.strip() if alt else ""
        if not label:
            label = os.path.basename(urlparse(ref).path) or ref
        line = f"{DIM}{IMAGE_ICON}{RESET} {label}"
        if reason: line += f"{DIM} — {reason}{RESET}"
        return line + "\n"

    def _resolve(self, ref: str) -> str:
        # Resolves a markdown image reference to a local filesystem path.
        # Only local files (and file:// URLs) are loaded in v1; remote
        # references raise ConversionError. A future `image_fetch` option
        # can add http(s) resolution here without touching any other part
        # of the render path.
        ref = ref.strip()
        if ref.startswith("<") and ref.endswith(">"): ref = ref[1:-1].strip()

        if ":" in ref.split("/")[0]:
            parsed = urlparse(ref)
            scheme = parsed.scheme.lower()
            if scheme == "file":
                return unquote(parsed.path)
            raise imgconv.ConversionError("remote image reference")

        path = os.path.expanduser(ref)
        if not os.path.isabs(path): path = os.path.join(self.working_dir, path)
        return os.path.normpath(path)

    def _layout(self, image, term_cols: int) -> tuple:
        # Returns (cols, rows, left_pad) for the placement rectangle
        cell_w, cell_h = kgp.get_cell_size() or kgp.DEFAULT_CELL_SIZE
        term_cols = max(self.MIN_COLS + self.GUTTER, int(term_cols))
        max_cols = max(self.MIN_COLS, term_cols - self.GUTTER)

        cols = max(1, -(-image.width // cell_w))          # Native width in cells
        if cols > max_cols: cols = max_cols               # Clamp; keep aspect

        rows = max(1, round(image.height * cols * cell_w / (image.width * cell_h)))
        left_pad = max(0, (term_cols - cols) // 2)

        return cols, rows, left_pad
