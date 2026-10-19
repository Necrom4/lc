# Copyright (c) 2026 Mark Qvist - See LICENSE.md and README.md

import RNS
import re
import sys
import time
import random
from typing import Optional, TextIO, List, Tuple

from lc.charwidth import display_width, grapheme_clusters
from lc.rendering.util import SPINNER_FRAMES, SYSTEM_ICON, THINKING_ICON, IMAGE_ICON, terminal_size

class MarkdownFormatter:
    # ANSI escape sequences
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    ITALIC = "\033[3m"
    UNDERLINE = "\033[4m"
    STRIKETHROUGH = "\033[9m"
    
    # Subtle colors for code blocks
    CODE_FG = "\033[38;5;250m"      # Light gray for code text
    CODE_BG = "\033[48;5;238m"      # Dark gray background (inline only)
    
    # Box drawing elements
    BLOCK_TOP = "╭"
    BLOCK_MID = "│"
    BLOCK_BOT = "╰"
    RULE_CHAR = "─"
    
    # Table box drawing
    TABLE_H = "─"
    TABLE_V = "│"
    TABLE_TL = "┌"
    TABLE_TR = "┐"
    TABLE_BL = "└"
    TABLE_BR = "┘"
    TABLE_ML = "├"
    TABLE_MR = "┤"
    TABLE_TM = "┬"
    TABLE_BM = "┴"
    TABLE_MM = "┼"
    
    # Indent for code block content
    BLOCK_INDENT = "  "

    # Left margin (spaces) before the blockquote vertical bar
    QUOTE_MARGIN = 1

    # Regex patterns for markdown elements
    HEADER_RE = re.compile(r'^(#{1,6})\s+(.+)$')
    CODE_FENCE_RE = re.compile(r'^(\s*)```(.*)$')
    HORIZONTAL_RULE_RE = re.compile(r'^(\s*)(---+|===+|\*\*\*+|___+)\s*$')
    UNORDERED_LIST_RE = re.compile(r'^(\s*)([-*+])\s+(.+)$')
    ORDERED_LIST_RE = re.compile(r'^(\s*)(\d+)([.)])\s+(.+)$')
    BLOCKQUOTE_RE = re.compile(r'^(\s*)(>+)\s?(.*)$')

    # List rendering policy: source indentation is normalised to a fixed
    # indent per nesting level (two columns), item content is word-wrapped
    # to the render width, and continuation lines hang under the item text
    # rather than starting at column zero.
    LIST_BULLET = "•"
    LIST_INDENT = "  "
    LIST_LEVEL_MAX = 4
    
    # Table patterns
    TABLE_ROW_RE = re.compile(r'^\s*\|?(.+?)\|?\s*$')
    TABLE_SEP_RE = re.compile(r'^\s*\|?(?:\s*:?-+:?\s*\|)+\s*$')
    
    # Inline patterns (processed in order of specificity)
    INLINE_CODE_RE = re.compile(r'`([^`]+)`')
    BOLD_RE = re.compile(r'\*\*(.+?)\*\*|(?<!\w)__(.+?)__(?!\w)')
    ITALIC_RE = re.compile(r'\*(.+?)\*|(?<!\w)_(.+?)_(?!\w)')
    STRIKE_RE = re.compile(r'~~(.+?)~~')

    # Image tags, with optional title, plain or angle-bracketed refs. A
    # "block" line consists of one or more image tags and nothing but
    # whitespace between and around them.
    IMAGE_TAG_RE = re.compile(r'!\[([^\]]*)\]\(\s*(?:<([^>]+)>|([^\s)]+))(?:\s+"[^"]*")?\s*\)')
    IMAGE_BLOCK_RE = re.compile(r'^\s*(?:!\[[^\]]*\]\(\s*(?:<[^>]+>|[^\s)]+)(?:\s+"[^"]*")?\s*\)\s*)+$')

    # ANSI escape sequence pattern (for stripping when calculating width)
    ANSI_ESCAPE_RE = re.compile(r'\x1b\[[0-9;]*m')

    def __init__(self, table_mode: str = "full", wrap: Optional[bool] = None):
        self.table_mode = table_mode
        self.image_emitter = None   # ImageEmitter capability object, or None
        # Hard-wrap policy for text content: True forces wrapping, False
        # disables it, None (auto) wraps on a tty only. In auto mode, piped
        # output keeps source newlines so downstream consumers (glow, pagers,
        # files) can re-wrap freely at their own width.
        self.wrap = wrap

    # Width available for hard line wrapping, or None when wrapping is
    # disabled. A zero or negative terminal width is treated as absent and
    # falls back to the formatter minimum via callers, which clamp.
    def _wrap_width(self) -> Optional[int]:
        if self.wrap is False: return None
        if self.wrap is None:
            try:
                if not sys.stdout.isatty(): return None
            except Exception: return None
        return self._get_terminal_width()
    
    def strip_ansi(self, text: str) -> str: return self.ANSI_ESCAPE_RE.sub('', text)
    
    def visible_width(self, text: str) -> int: return display_width(self.strip_ansi(text))
    
    def format_line(self, line: str, mode: str = "normal", indent: str = "") -> str:
        if mode == "codeblock": return self._format_codeblock_line(line, indent)
        
        # Check for horizontal rule first
        if self.HORIZONTAL_RULE_RE.match(line): return self._format_horizontal_rule()
        
        # Check for header
        header_match = self.HEADER_RE.match(line)
        if header_match: return self._format_header(header_match)
        
        # Check for unordered list
        list_match = self.UNORDERED_LIST_RE.match(line)
        if list_match: return self._format_list_item(list_match)

        # Check for ordered list
        ordered_match = self.ORDERED_LIST_RE.match(line)
        if ordered_match: return self._format_ordered_item(ordered_match)
        
        # Check for blockquote
        if self.is_blockquote(line): return "\n".join(self._format_blockquote(line))
        
        # Apply inline formatting, then hard-wrap to the render width when
        # wrapping is enabled (auto mode: tty only). Headers, rules, list
        # items, blockquotes, images and tables were dispatched above and
        # keep their own width handling; code blocks are dispatched by the
        # callers and never wrap, preserving code integrity. Continuation
        # lines start at column zero, re-opening any styles that were open
        # at the break; piped output keeps source newlines so downstream
        # consumers can re-wrap freely.
        line = self._format_inline(line)

        width = self._wrap_width()
        if width is None: return line

        return "\n".join(self._wrap_cell(line, width))
    
    def _format_inline(self, text: str) -> str:
        # Extract inline code blocks and replace with placeholders
        # Placeholder uses null bytes and avoids markdown special chars (* _ ~)
        code_blocks = []
        def extract_code(match):
            code_blocks.append(match.group(1))
            return f"\x00{len(code_blocks)-1}\x00"
        
        text = self.INLINE_CODE_RE.sub(extract_code, text)
        
        # Extract image tags with placeholders, so that alt text is not
        # mangled by emphasis processing, then render them with a glyph
        images = []
        def extract_image(match):
            images.append((match.group(1), match.group(2) or match.group(3)))
            return f"\x01{len(images)-1}\x01"
        
        text = self.IMAGE_TAG_RE.sub(extract_image, text)
        
        # Apply other inline formatting
        text = self.BOLD_RE.sub(self._bold_sub, text)
        text = self.ITALIC_RE.sub(self._italic_sub, text)
        text = self.STRIKE_RE.sub(self._strike_sub, text)
        
        # Restore code blocks with styling applied
        def restore_code(match):
            idx = int(match.group(1))
            content = code_blocks[idx]
            return f"{self.CODE_BG}{self.CODE_FG}{content}{self.RESET}"
        
        text = re.sub(r'\x00(\d+)\x00', restore_code, text)
        
        # Restore image tags with their placeholder rendering
        text = re.sub(r'\x01(\d+)\x01',
                      lambda m: self.image_placeholder(*images[int(m.group(1))]),
                      text)
        return text
    
    def _inline_code_sub(self, match: re.Match) -> str:
        content = match.group(1)
        return f"{self.CODE_BG}{self.CODE_FG}{content}{self.RESET}"
    
    def _bold_sub(self, match: re.Match) -> str:
        content = match.group(1) or match.group(2)
        return f"{self.BOLD}{content}{self.RESET}"
    
    def _italic_sub(self, match: re.Match) -> str:
        content = match.group(1) or match.group(2)
        return f"{self.ITALIC}{content}{self.RESET}"
    
    def _strike_sub(self, match: re.Match) -> str:
        content = match.group(1)
        return f"{self.STRIKETHROUGH}{content}{self.RESET}"
    
    def _format_header(self, match: re.Match) -> str:
        hashes = match.group(1)
        content = match.group(2)
        level = len(hashes)
        
        if level == 1:   return f"{self.BOLD}{self.UNDERLINE}{content}{self.RESET}"
        elif level == 2: return f"{self.BOLD}{content}{self.RESET}"
        else:            return f"{self.BOLD}{self.DIM}{content}{self.RESET}"
    
    # Normalise the source indentation of a list item to a nesting level:
    # tabs count as four columns, each two columns of source indent is one
    # level, and deeper nesting is clamped so pathological indentation cannot
    # squeeze the render width away
    def _list_level(self, indent: str) -> int:
        return min(len(indent.expandtabs(4)) // 2, self.LIST_LEVEL_MAX)

    # Assemble one list item into one or more physical lines: a first line
    # carrying the marker, and continuation lines hung under the item text.
    # Content is word-wrapped to the render width minus the hanging indent
    # when wrapping is enabled, with styles re-opened across breaks by
    # _wrap_cell; the blockquote renderer is the model. marker_width is the
    # printed width of the marker, so the hanging indent aligns continuations
    # under the first content column regardless of marker shape or width.
    def _format_list_line(self, level: int, marker: str, marker_width: int, content: str) -> str:
        left = self.LIST_INDENT * level
        hanging = left + " " * (marker_width + 1)
        if not content: return f"{left}{marker}"

        width = self._wrap_width()
        if width is None: return f"{left}{marker} {content}"

        lines = self._wrap_cell(content, max(width - len(hanging), 4))
        return "\n".join([f"{left}{marker} {lines[0]}"] + [f"{hanging}{cl}" for cl in lines[1:]])

    def _format_list_item(self, match: re.Match) -> str:
        level = self._list_level(match.group(1))
        content = self._format_inline(match.group(3))
        marker = f"{self.DIM}{self.LIST_BULLET}{self.RESET}"
        return self._format_list_line(level, marker, display_width(self.LIST_BULLET), content)

    def _format_ordered_item(self, match: re.Match) -> str:
        level = self._list_level(match.group(1))
        marker_str = f"{match.group(2)}{match.group(3)}"
        content = self._format_inline(match.group(4))
        marker = f"{self.DIM}{marker_str}{self.RESET}"
        return self._format_list_line(level, marker, display_width(marker_str), content)
    
    def _format_horizontal_rule(self) -> str:
        full_width = self._get_terminal_width()
        margin = 10; padding = " " * (margin//2)
        rule = self.RULE_CHAR * (full_width-margin)
        return f"{self.DIM}{padding}{rule}{self.RESET}"

    # Blockquote methods

    # Check if a line is a blockquote (starts with one or more '>' markers)
    def is_blockquote(self, line: str) -> bool:
        return self.BLOCKQUOTE_RE.match(line) is not None

    # Render a blockquote line as a list of terminal lines: a left margin,
    # one dim vertical bar per nesting level, and italic content wrapped
    # to the render width so every physical line carries the bar prefix
    def _format_blockquote(self, line: str) -> List[str]:
        match = self.BLOCKQUOTE_RE.match(line)
        if match is None: return [line]

        depth = len(match.group(2))
        content = match.group(3)

        prefix = " " * self.QUOTE_MARGIN + (f"{self.DIM}{self.TABLE_V}{self.RESET} " * depth)
        prefix_width = self.QUOTE_MARGIN + 2*depth

        formatted = self._format_inline(content)
        if not content: return [prefix.rstrip()]

        # Sustain italic across any RESET emitted by inline emphasis;
        # _wrap_cell tracks open styles and carries them across breaks
        styled = self.ITALIC + formatted.replace(self.RESET, self.RESET + self.ITALIC)

        width = max(self._get_terminal_width() - prefix_width, 4)
        return [f"{prefix}{cl}{self.RESET}" for cl in self._wrap_cell(styled, width)]

    # Image methods

    # Check if a line consists solely of markdown image tags, and if so,
    # return the list of (alt, ref) tag pairs. Returns None otherwise.
    def parse_image_line(self, line: str) -> Optional[List[Tuple[str, str]]]:
        if "![" not in line: return None
        if not self.IMAGE_BLOCK_RE.match(line): return None
        return [(alt, angle or plain) for alt, angle, plain in self.IMAGE_TAG_RE.findall(line)]

    # Degraded inline rendering of an image tag: a dim glyph plus the alt
    # text or, failing that, the raw reference
    def image_placeholder(self, alt: str, ref: str = "") -> str:
        label = (alt or "").strip() or (ref or "")
        if label: return f"{self.DIM}{IMAGE_ICON}{self.RESET} {label}"
        else:     return f"{self.DIM}{IMAGE_ICON}{self.RESET}"

    # Render a parsed image line as terminal output: one self-contained,
    # newline-terminated emission per tag. With no image emitter attached,
    # degrades to placeholder lines. Never raises.
    def render_image_block(self, tags: List[Tuple[str, str]], term_cols: Optional[int] = None) -> str:
        if term_cols is None: term_cols = self._get_terminal_width()
        out = []
        for alt, ref in tags:
            if self.image_emitter is not None: out.append(self.image_emitter.emission(ref, alt, term_cols))
            else:                              out.append(self.image_placeholder(alt, ref) + "\n")
        return "".join(out)
    
    def _format_codeblock_line(self, line: str, fence_indent: str, simple: bool = True) -> str:
        if simple: return f"{self.DIM}{self.CODE_FG}{line}{self.RESET}"
        else:
            # Remove the fence indent from the line content if present
            if line.startswith(fence_indent): content = line[len(fence_indent):]
            else:                             content = line
            
            # Apply code styling: dim + left margin indicator
            return f"{self.BLOCK_INDENT}{self.DIM}{self.BLOCK_MID}{self.RESET} {self.DIM}{self.CODE_FG}{content}{self.RESET}"
    
    def _get_terminal_width(self) -> int:
        return max(terminal_size()[0], 4)

    def format_codeblock_start(self, simple: bool = True) -> str:
        if simple:
            border = self.RULE_CHAR * self._get_terminal_width()
            return f"{self.DIM}{border}{self.RESET}"
        else:
            # Fixed width for the border
            border = self.RULE_CHAR * 58
            return f"{self.BLOCK_INDENT}{self.DIM}{self.BLOCK_TOP}{border}{self.RESET}"
        
    def format_codeblock_end(self, simple: bool = True) -> str:
        if simple:
            border = self.RULE_CHAR * self._get_terminal_width()
            return f"{self.DIM}{border}{self.RESET}"
        else:
            border = self.RULE_CHAR * 58
            return f"{self.BLOCK_INDENT}{self.DIM}{self.BLOCK_BOT}{border}{self.RESET}"
    
    def detect_code_fence(self, line: str) -> tuple[bool, str]:
        match = self.CODE_FENCE_RE.match(line)
        if match: return True, match.group(1)
        return False, ""
    
    # Table methods
    
    # Check if line looks like a table row (contains pipes)
    def is_table_row(self, line: str) -> bool:
        if '|' not in line: return False
        match = self.TABLE_ROW_RE.match(line)
        if match is None: return False
        # Either has internal pipes OR has outer pipes (single column)
        content = match.group(1)
        return '|' in content or line.strip().startswith('|')
    
    # Check if line is a table separator row (---, :---, :---:)
    def is_table_separator(self, line: str) -> bool:
        if '|' not in line: return False
        match = self.TABLE_SEP_RE.match(line)
        return match is not None
    
    # Parse a table row into cells. Handles outer pipes optionally
    def parse_table_row(self, line: str) -> List[str]:
        # Extract content between optional outer pipes
        line = line.strip()
        if line.startswith('|'): line = line[1:]
        if line.endswith('|'): line = line[:-1]
        
        # Split by pipe, handle escaped pipes
        cells = []
        current = ""
        escaped = False
        for char in line:
            if escaped:
                current += char
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == '|':
                cells.append(current.strip())
                current = ""
            else:
                current += char
        
        cells.append(current.strip())
        return cells
    
    # Parse separator row to extract column alignments
    def parse_table_alignments(self, line: str) -> List[str]:
        cells = self.parse_table_row(line)
        alignments = []
        for cell in cells:
            cell = cell.strip()
            if cell.startswith(':') and cell.endswith(':'): alignments.append('center')
            elif cell.endswith(':'): alignments.append('right')
            else: alignments.append('left')
        
        return alignments
    
    # Truncate text to fit within width, accounting for
    # ANSI codes, and keeping grapheme clusters intact
    def _truncate_cell(self, text: str, width: int) -> str:
        if self.visible_width(text) <= width: return text

        stripped = self.strip_ansi(text)
        target = width - 1  # Room for the ellipsis

        taken = 0
        result = []
        for cluster in grapheme_clusters(stripped):
            cluster_w = display_width(cluster)
            if taken + cluster_w > target: break
            result.append(cluster)
            taken += cluster_w

        return "".join(result) + "…"
    
    def _pad_cell(self, text: str, width: int, align: str) -> str:
        text = self._truncate_cell(text, width)
        text_width = self.visible_width(text)
        padding = width - text_width
        
        if align == 'right': return " " * padding + text  # Align right
        elif align == 'center':                           # Align center
            left = padding // 2
            right = padding - left
            return " " * left + text + " " * right
        else: return text + " " * padding                 # Align left
    
    def format_table(self, rows: List[str]) -> List[str]:
        if len(rows) < 2: return rows  # Not enough for a table
        
        # Parse header and separator
        header_cells = self.parse_table_row(rows[0])
        alignments = self.parse_table_alignments(rows[1])
        
        # Ensure alignment count matches header cells
        while len(alignments) < len(header_cells): alignments.append('left')
        alignments = alignments[:len(header_cells)]
        
        # Parse data rows
        data_rows = []
        for i in range(2, len(rows)):
            cells = self.parse_table_row(rows[i])
            # Ensure cell count matches header
            while len(cells) < len(header_cells): cells.append("")
            cells = cells[:len(header_cells)]
            data_rows.append(cells)
        
        # Determine the column layout for the available terminal width
        col_widths = self._table_layout(header_cells, data_rows)
        num_cols = len(header_cells)
        
        # Build formatted table
        result = []
        
        # Top border
        result.append(self._table_border(col_widths, self.TABLE_TL, self.TABLE_TM, self.TABLE_TR))
        
        # Header row
        header_line = f"{self.DIM}{self.TABLE_V}{self.RESET}"
        for i, cell in enumerate(header_cells):
            formatted = self._format_inline(cell)
            padded = self._pad_cell(formatted, col_widths[i], 'left')
            header_line += f" {padded} {self.DIM}{self.TABLE_V}{self.RESET}"
        
        result.append(header_line)
        
        # Separator row
        result.append(self._table_separator(col_widths, alignments))
        
        # Data rows
        for row in data_rows:
            row_line = f"{self.DIM}{self.TABLE_V}{self.RESET}"
            for i, cell in enumerate(row):
                formatted = self._format_inline(cell)
                padded = self._pad_cell(formatted, col_widths[i], alignments[i])
                row_line += f" {padded} {self.DIM}{self.TABLE_V}{self.RESET}"
            result.append(row_line)
        
        # Bottom border
        result.append(self._table_border(col_widths, self.TABLE_BL, self.TABLE_BM, self.TABLE_BR))
        
        return result

    def _waterfill_columns(self, natural: List[int], avail: int, min_col_width: int = 3) -> List[int]:
        num_cols = len(natural)
        if num_cols == 0: return []
        
        floors = [min(min_col_width, w) for w in natural]
        if avail >= sum(natural): return list(natural)        
        if avail < sum(floors):
            if avail < num_cols: return [1] * num_cols
            share, rem = divmod(avail, num_cols)
            col_widths = [share] * num_cols
            for i in sorted(range(num_cols), key=lambda i: (-natural[i], i))[:rem]:
                col_widths[i] += 1
            return col_widths
        
        low, high = min(floors), max(natural)
        while low < high:
            mid = (low + high) // 2
            poured = sum(min(max(mid, floors[i]), natural[i]) for i in range(num_cols))
            if poured < avail: low = mid + 1
            else:              high = mid
        
        col_widths = [min(max(low, floors[i]), natural[i]) for i in range(num_cols)]
        
        excess = sum(col_widths) - avail
        if excess > 0:
            donors = [i for i in range(num_cols) if col_widths[i] > floors[i]]
            donors.sort(key=lambda i: (-natural[i], i))
            for i in donors:
                if excess <= 0: break
                col_widths[i] -= 1
                excess -= 1
        
        return col_widths
    
    def _table_layout(self, header_cells: List[str], data_rows: List[List[str]]) -> List[int]:
        # Calculate each column's natural width: the widest single-line
        # rendering of any of its cells, which is the width it would claim
        # if the terminal were infinitely wide
        num_cols = len(header_cells)
        col_widths = [0] * num_cols
        
        all_rows = [header_cells] + data_rows
        for row in all_rows:
            for i, cell in enumerate(row):
                # Format cell content for width calculation (apply inline formatting)
                formatted = self._format_inline(cell)
                width = self.visible_width(formatted)
                col_widths[i] = max(col_widths[i], width)
        
        # Check terminal width constraint and distribute what is available
        # over the columns by water-filling
        term_width = self._get_terminal_width()
        # Total = sum of columns + 3 chars per column (space + 2 borders) + 1 for final border
        avail = term_width - (num_cols * 3) - 1
        
        return self._waterfill_columns(col_widths, avail)

    def _table_border(self, col_widths: List[int], left: str, mid: str, right: str) -> str:
        border = f"{self.DIM}{left}"
        for i, w in enumerate(col_widths):
            border += self.TABLE_H * (w + 2)
            if i < len(col_widths) - 1: border += mid
            else: border += right
        
        return border + self.RESET
    
    def _table_separator(self, col_widths: List[int], alignments: List[str]) -> str:
        sep_line = self.DIM + self.TABLE_ML
        for i, w in enumerate(col_widths):
            # w is the content width, we have 2 padding spaces (1 on each side)
            # so total cell width is w + 2
            cell_width = w + 2

            # :<cell_width-2 dashes>:
            if alignments[i] == 'center': sep_line += f":{self.TABLE_H * (cell_width - 2)}:"
            
            # <cell_width-1 dashes>:
            elif alignments[i] == 'right': sep_line += f"{self.TABLE_H * (cell_width - 1)}:"
            
            # left, <cell_width dashes>
            else: sep_line += self.TABLE_H * cell_width
            
            if i < len(col_widths) - 1: sep_line += self.TABLE_MM
            else: sep_line += self.TABLE_MR + self.RESET
        
        return sep_line
    
    def _pad_cell_full(self, line: str, width: int, align: str) -> str:
        line_width = self.visible_width(line)
        padding = width - line_width
        
        if align == 'right': return " " * padding + line    # Align right
        elif align == 'center':                             # Align center
            left = padding // 2
            right = padding - left
            return " " * left + line + " " * right
        else: return line + " " * padding                   # Align left
    
    def _wrap_cell(self, text: str, width: int) -> List[str]:
        if self.visible_width(text) <= width:
            return [text]
        
        # Tokenize the formatted content into grapheme clusters and ANSI
        # escape sequences. Escapes carry zero width but affect styling.
        tokens = []
        i, n = 0, len(text)
        while i < n:
            if text[i] == '\x1b':
                match = self.ANSI_ESCAPE_RE.match(text, i)
                if match:
                    tokens.append(("esc", match.group(0)))
                    i = match.end()
                    continue
                # Defensive: unrecognised escape, treat as a zero-width char
                tokens.append(("ch", "\x1b", 0))
                i += 1
            else:
                cluster = next(iter(grapheme_clusters(text[i:])))
                tokens.append(("ch", cluster, display_width(cluster)))
                i += len(cluster)
        
        lines = []
        cur = []                 # Tokens on the current physical line
        cur_w = 0                # Visible width of the current line
        last_space = None        # Index into cur of the last breakable space
        
        def flush(up_to: int) -> None:
            nonlocal cur, cur_w, last_space
            emit, rest = cur[:up_to], cur[up_to:]
            
            # Determine the styles that were open at the break point, so
            # the emitted line can be cleanly reset and the continuation
            # re-opened with the same styling.
            open_at_end = []
            for t in emit:
                if t[0] == "esc":
                    if t[1] == self.RESET: open_at_end = []
                    else:                  open_at_end.append(t[1])
            
            body = list(emit)
            if open_at_end:
                body.append(("esc", self.RESET))
            lines.append(body)
            
            # Continuation: drop the break space, re-open active styles.
            # The re-open must happen whenever styles are open, even if the
            # break consumed the remainder of cur (the overflowing word is
            # appended after this, so an empty rest still needs the styles)
            if rest and rest[0][0] == "ch" and rest[0][1].isspace():
                rest = rest[1:]
            if open_at_end:
                rest = [("esc", s) for s in open_at_end] + rest
            
            cur = rest
            cur_w = sum(t[2] for t in cur if t[0] == "ch")
            last_space = None
            for idx, t in enumerate(cur):
                if t[0] == "ch" and t[1].isspace():
                    last_space = idx
        
        for t in tokens:
            if t[0] == "esc":
                cur.append(t)
                continue
            
            if cur_w + t[2] > width and cur_w > 0:
                if last_space is not None: flush(last_space)   # drop the break space
                else:                      flush(len(cur))
            
            cur.append(t)
            cur_w += t[2]
            if t[1].isspace():
                last_space = len(cur) - 1
        
        if cur:
            # Drop trailing whitespace from the final line
            while cur and cur[-1][0] == "ch" and cur[-1][1].isspace():
                cur.pop()
            lines.append(cur)
        
        return ["".join(t[1] for t in line_tokens) for line_tokens in lines]

    def _format_table_full_row(self, wrapped_cells: List[List[str]], col_widths: List[int], alignments: List[str], space: bool) -> List[str]:
        height = max(len(cell_lines) for cell_lines in wrapped_cells)
        lines = []
        spacing = 1 if space else 0
        for line_idx in range(height+spacing):
            row_line = f"{self.DIM}{self.TABLE_V}{self.RESET}"
            for i, cell_lines in enumerate(wrapped_cells):
                segment = cell_lines[line_idx] if line_idx < len(cell_lines) else ""
                padded = self._pad_cell_full(segment, col_widths[i], alignments[i])
                row_line += f" {padded} {self.DIM}{self.TABLE_V}{self.RESET}"
            lines.append(row_line)
        
        return lines
    
    def format_table_full(self, rows: List[str]) -> List[str]:
        if len(rows) < 2: return rows  # Not enough for a table
        
        # Parse header and separator
        header_cells = self.parse_table_row(rows[0])
        alignments = self.parse_table_alignments(rows[1])
        
        # Ensure alignment count matches header cells
        while len(alignments) < len(header_cells): alignments.append('left')
        alignments = alignments[:len(header_cells)]
        
        # Parse data rows
        data_rows = []
        for i in range(2, len(rows)):
            cells = self.parse_table_row(rows[i])
            # Ensure cell count matches header
            while len(cells) < len(header_cells): cells.append("")
            cells = cells[:len(header_cells)]
            data_rows.append(cells)
        
        # Determine the column layout for the available terminal width
        col_widths = self._table_layout(header_cells, data_rows)
        num_cols = len(header_cells)
        
        # Wrap every cell to its column width up front, keeping the
        # formatted (ANSI-styled) content intact across wraps
        all_rows = [header_cells] + data_rows
        wrapped = []
        for row in all_rows:
            wrapped_row = []
            for i, cell in enumerate(row):
                formatted = self._format_inline(cell)
                wrapped_row.append(self._wrap_cell(formatted, col_widths[i]))
            wrapped.append(wrapped_row)
        
        # Build formatted table
        result = []
        
        # Top border
        result.append(self._table_border(col_widths, self.TABLE_TL, self.TABLE_TM, self.TABLE_TR))
        
        # Header row
        result.extend(self._format_table_full_row(wrapped[0], col_widths, ['left'] * num_cols, False))
        
        # Separator row
        result.append(self._table_separator(col_widths, alignments))

        any_wrapped = False
        for r in range(1, len(wrapped)):
            if any(len(col) > 1 for col in wrapped[r]): any_wrapped = True
        
        # Data rows
        for i in range(1, len(wrapped)):
            last = i == len(wrapped)-1
            space = not last and any_wrapped
            result.extend(self._format_table_full_row(wrapped[i], col_widths, alignments, space))
        
        # Bottom border
        result.append(self._table_border(col_widths, self.TABLE_BL, self.TABLE_BM, self.TABLE_BR))
        
        return result
    
    # Dispatch to the configured table renderer
    def render_table(self, rows: List[str]) -> List[str]:
        if self.table_mode == "full": return self.format_table_full(rows)
        else:                         return self.format_table(rows)

    def format_block(self, text: str) -> str:
        lines = text.split('\n')
        result_lines = []
        in_code_block = False
        code_indent = ""
        table_buffer = []
        in_table = False
        
        def flush_table_buffer():
            nonlocal result_lines, table_buffer, in_table
            if not table_buffer:
                in_table = False
                return
            
            # Check if we have a valid table (at least header + separator)
            if len(table_buffer) >= 2 and self.is_table_separator(table_buffer[1]):
                result_lines.extend(self.render_table(table_buffer))
            
            # Not a real table, just output buffered lines
            else:
                for bl in table_buffer: result_lines.append(self.format_line(bl))
            
            table_buffer = []
            in_table = False
        
        for line in lines:
            is_fence, fence_indent = self.detect_code_fence(line)
            
            if is_fence:
                # Flush any pending table
                flush_table_buffer()
                
                if not in_code_block:
                    in_code_block = True
                    code_indent = fence_indent
                    result_lines.append(self.format_codeblock_start())

                else:
                    result_lines.append(self.format_codeblock_end())
                    in_code_block = False
                    code_indent = ""

            else:
                if in_code_block:
                    formatted = self.format_line(line, mode="codeblock", indent=code_indent)
                    result_lines.append(formatted)

                else:
                    # Check for standalone image block
                    image_tags = self.parse_image_line(line)
                    if image_tags is not None:
                        # The image line breaks any pending table
                        if in_table: flush_table_buffer()
                        for image_tag in image_tags:
                            result_lines.append(self.render_image_block([image_tag]))

                    # Check for blockquote before table, so quoted pipes
                    # do not poison the table buffer
                    elif self.is_blockquote(line):
                        result_lines.append("\n".join(self._format_blockquote(line)))

                    # Check for table
                    elif self.is_table_row(line):
                        if not in_table:
                            in_table = True
                            table_buffer = [line]
                        
                        else: table_buffer.append(line)
                    
                    else:
                        # Line breaks table - flush buffer
                        if in_table: flush_table_buffer()
                        formatted = self.format_line(line)
                        result_lines.append(formatted)
        
        # Handle unclosed structures
        if in_table: flush_table_buffer()
        if in_code_block: result_lines.append(self.format_codeblock_end())
        
        return '\n'.join(result_lines)


class StreamingMarkdownRenderer:
    CLEAR_LINE = "\x1b[2K"          # Erase entire line
    CURSOR_UP = "\x1b[{}A"          # CUU - Cursor Up N lines
    CLEAR_TO_END = "\x1b[J"         # ED0 - Erase from cursor to end of screen
    FRAME_INTERVAL = 0.025          # Spinner frame interval
    
    def __init__(self, formatter: MarkdownFormatter, stream: TextIO):
        self.formatter = formatter
        self.stream = stream
        self.line_buffer = ""
        self.in_code_block = False
        self.code_fence_indent = ""
        self.consecutive_newlines = 0

        self.in_table = False
        self.table_buffer = []

        self._term_width = self._get_terminal_width()
        self._term_height = self._get_terminal_height()
        self._provisional_active = False  # Whether provisional output is on screen
        self._provisional_paused = False  # Whether provisional echoing is paused
        self._paused_offset = 0           # Frozen cursor offset while paused
        self._last_pause_frame = 0.0      # Time of the last pause spinner frame

    def _get_terminal_width(self) -> int:
        return max(terminal_size()[0], 4)

    def _get_terminal_height(self) -> int:
        return max(terminal_size()[1], 3)

    def _update_term_size(self) -> None:
        self._term_width = self._get_terminal_width()
        self._term_height = self._get_terminal_height()

    def ingest(self, chunk: str) -> None:
        if self._provisional_paused: self._update_pause_spinner()
        while chunk:
            if '\n' in chunk:
                # Split at first newline
                pre, _, post = chunk.partition('\n')
                self.line_buffer += pre
                self._flush_line(pre=pre)
                chunk = post

            else:
                if (not self._provisional_paused and self._echo_exceeds_rows(display_width(self.line_buffer + chunk))):
                    self._pause_provisional(self._provisional_cursor_offset() + 1)

                self.line_buffer += chunk
                if chunk: self._write_provisional(chunk)
                break

    def _write_provisional(self, text: str) -> None:
        if self._provisional_paused: return
        if not self._provisional_active: self._update_term_size()
        self.stream.write(text)
        self.stream.flush()
        self._provisional_active = True

    def _provisional_cursor_offset(self) -> int:
        if self._provisional_paused: return self._paused_offset
        W = self._term_width
        offset = self._rows_offset()
        if self.line_buffer:
            w = display_width(self.line_buffer)
            if w > 0: offset += (w - 1) // W

        return offset

    def _rows_offset(self) -> int:
        W = self._term_width
        return sum(max(1, (display_width(row) + W - 1) // W) for row in self.table_buffer)

    def _echo_exceeds_rows(self, echo_width: int) -> bool:
        offset = self._rows_offset()
        if echo_width > 0: offset += (echo_width - 1) // self._term_width
        return offset >= self._term_height - 1

    def _pause_provisional(self, paused_offset: int) -> None:
        self._paused_offset = paused_offset
        self._provisional_paused = True
        self.stream.write('\n')
        self.stream.flush()
        self._last_pause_frame = 0.0
        self._draw_pause_spinner()

    def _draw_pause_spinner(self) -> None:
        frame = random.choice(SPINNER_FRAMES)
        self.stream.write(f"\r{self.CLEAR_LINE}{SYSTEM_ICON} {THINKING_ICON} Receiving... {frame} ")
        self.stream.flush()

    def _update_pause_spinner(self) -> None:
        if time.time() > self._last_pause_frame + self.FRAME_INTERVAL:
            self._draw_pause_spinner()
            self._last_pause_frame = time.time()

    def clear_pause_spinner(self) -> None:
        if self._provisional_paused:
            self.stream.write("\r" + self.CLEAR_LINE)
            self.stream.flush()
    
    def _flush_line(self, pre: str = "", end="\n") -> None:
        line = self.line_buffer

        if line == "": self.consecutive_newlines += 1
        else:          self.consecutive_newlines  = 0

        # Complete the raw echo of this line before branching
        if pre: self._write_provisional(pre)

        # Check for code fence
        is_fence, fence_indent = self.formatter.detect_code_fence(line)

        if is_fence:
            # Flush any pending table before code fence
            if self.in_table: self._flush_table()

            if not self.in_code_block:
                self.in_code_block = True
                self.code_fence_indent = fence_indent
                self._clear_provisional()
                self._write_formatted(self.formatter.format_codeblock_start())

            else:
                self._clear_provisional()
                self._write_formatted(self.formatter.format_codeblock_end())
                self.in_code_block = False
                self.code_fence_indent = ""

            self.line_buffer = ""
            self.stream.write('\n')
            self.stream.flush()
            return

        if self.in_code_block:
            # Inside code block - format and output
            self._clear_provisional()
            formatted = self.formatter.format_line(line, mode="codeblock", indent=self.code_fence_indent)
            self._write_formatted(formatted)
            self.line_buffer = ""
            self.stream.write('\n')
            self.stream.flush()
            return

        # Check for standalone image block
        image_tags = self.formatter.parse_image_line(line)
        if image_tags is not None:
            # The image line breaks any pending table
            if self.in_table:
                if len(self.table_buffer) >= 2 and self.formatter.is_table_separator(self.table_buffer[1]):
                    self._flush_table()

                else:
                    # Not a real table - clear its raw echo and dump buffered lines
                    self._clear_provisional()
                    for bl in self.table_buffer:
                        formatted = self.formatter.format_line(bl)
                        self._write_formatted(formatted)
                        self.stream.write('\n')
                        self.stream.flush()

                    self.in_table = False
                    self.table_buffer = []

            # The image emission is self-contained and newline-terminated:
            # it leaves the cursor at column zero below the placement
            self._clear_provisional()
            self._write_formatted(self.formatter.render_image_block(image_tags, self._term_width))
            self.stream.write("\n")
            self.line_buffer = ""
            return

        # Check for table handling. Blockquotes take precedence, so quoted
        # pipes do not start a bogus table; they fall through to the regular
        # line path below, where format_line renders the wrapped block
        if (not self.formatter.is_blockquote(line)) and self.formatter.is_table_row(line):
            if not self.in_table:
                # Starting potential table
                self.in_table = True
                self.table_buffer = [line]
                self.line_buffer = ""

            else:
                # Continuing table
                self.table_buffer.append(line)
                self.line_buffer = ""

            # The row has been fully echoed raw at this point, so terminate it
            # with a newline to keep the block model (newline-terminated rows)
            # consistent. If that newline would land the cursor on the final
            # terminal row, pause instead: the newline becomes the pause
            # transition, and the spinner takes the final row
            if not self._provisional_paused and self._rows_offset() >= self._term_height - 1:
                self._pause_provisional(self._rows_offset())
            else:
                self._write_provisional('\n')

        else:
            # Not a table row
            if self.in_table:
                # Check if we have a valid table
                if len(self.table_buffer) >= 2 and self.formatter.is_table_separator(self.table_buffer[1]):
                    self._flush_table()

                    # Output the line that broke the table. For a blank line
                    # this restores the paragraph separator following the
                    # table, which the newline written by _flush_table does
                    # not provide on its own.
                    self._clear_provisional()
                    formatted = self.formatter.format_line(line)
                    self._write_formatted(formatted)
                    self.stream.write(end)
                    self.stream.flush()
                    self.line_buffer = ""

                else:
                    # Not a real table - just clear provisional and output buffered lines formatted
                    self._clear_provisional()
                    for bl in self.table_buffer:
                        formatted = self.formatter.format_line(bl)
                        self._write_formatted(formatted)
                        self.stream.write('\n')
                        self.stream.flush()

                    self.in_table = False
                    self.table_buffer = []

                    # Continue to format current line
                    self._clear_provisional()
                    formatted = self.formatter.format_line(line)
                    self._write_formatted(formatted)
                    self.stream.write(end)
                    self.stream.flush()
                    self.line_buffer = ""

            else:
                # Regular line
                self._clear_provisional()
                formatted = self.formatter.format_line(line)
                self._write_formatted(formatted)
                self.stream.write(end)
                self.stream.flush()
                self.line_buffer = ""

    
    def _flush_table(self) -> None:
        if not self.in_table or len(self.table_buffer) < 2: return

        # Move the cursor back to the start of the
        # provisional block, and clear it before
        # rendering the formatted table.
        lines_up = self._provisional_cursor_offset()
        if lines_up > 0: self.stream.write(self.CURSOR_UP.format(lines_up))

        # Carriage return and clear to end
        self.stream.write('\r' + self.CLEAR_TO_END)
        self.stream.flush()

        # Output formatted table
        formatted_lines = self.formatter.render_table(self.table_buffer)
        for fl in formatted_lines:
            self._write_formatted(fl)
            self.stream.write('\n')
            self.stream.flush()

        # Reset state
        self.in_table = False
        self.table_buffer = []
        self._provisional_paused = False
        self._paused_offset = 0
        self._provisional_active = False

    def _clear_provisional(self) -> None:
        if not self._provisional_active: return

        # Move cursor up to the start of provisional output
        lines_up = self._provisional_cursor_offset()
        if lines_up > 0: self.stream.write(self.CURSOR_UP.format(lines_up))

        # Carriage return to start of line, then clear to end. While the
        # echo was paused, this also removes the spinner line below the
        # block, since the cursor was parked on it
        self.stream.write('\r' + self.CLEAR_TO_END)
        self.stream.flush()

        self._provisional_paused = False
        self._paused_offset = 0
        self._provisional_active = False
    
    def _write_formatted(self, text: str) -> None:
        self.stream.write(text)
        self.stream.flush()
    
    def finalize(self) -> None:
        # Flush any pending partial line first
        if self.line_buffer: self._flush_line(end="")

        # Flush any pending table
        if self.in_table:
            if len(self.table_buffer) >= 2 and self.formatter.is_table_separator(self.table_buffer[1]): self._flush_table()
            else:
                # Not a real table, clear its raw
                # echo and output buffered lines
                self._clear_provisional()
                for bl in self.table_buffer:
                    formatted = self.formatter.format_line(bl)
                    self._write_formatted(formatted)
                    self.stream.write('\n')
                    self.stream.flush()

                self.in_table = False
                self.table_buffer = []

        # Close any unclosed code block
        if self.in_code_block:
            self._write_formatted(self.formatter.format_codeblock_end())
            self.stream.write('\n')
            self.stream.flush()
            self.in_code_block = False
    
    def reset(self) -> None:
        self.line_buffer = ""
        self.in_code_block = False
        self.code_fence_indent = ""
        self.in_table = False
        self.table_buffer = []
        self._provisional_paused = False
        self._paused_offset = 0
        self._provisional_active = False
