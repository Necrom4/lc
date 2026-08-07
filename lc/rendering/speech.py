# Copyright (c) 2026 Mark Qvist - See LICENSE.md and README.md

"""Text-to-speech preprocessing utilities for lc."""

import re


ABBREVS = {
    'mr', 'mrs', 'ms', 'dr', 'prof', 'sr', 'jr', 'vs', 'etc',
    'eg', 'ie', 'fig', 'no', 'inc', 'ltd', 'corp', 'co', 'llc',
    'jan', 'feb', 'mar', 'apr', 'jun', 'jul', 'aug', 'sep',
    'oct', 'nov', 'dec', 'st', 'nd', 'rd', 'th', 'vol', 'vols',
    'pp', 'et', 'al'
}


def preprocess_for_speech(text: str) -> str:
    """
    Normalize LLM output text for speech synthesis.
    Strips markdown structural elements and inline formatting to improve
    TTS clarity. Preserves paragraph breaks for boundary detection.
    """
    # 1. Inline Formatting (Links, Bold, Italic, Code)
    # Links: [text](url) or <url> -> (see this link)
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', '(see this link)', text)
    text = re.sub(r'<(https?://[^>]+)>', '(see this link)', text)
    
    # Bold: **text** or __text__ -> text
    text = re.sub(r'(\*\*|__)(.*?)\1', r'\2', text)
    
    # Italic: *text* or _text_ -> text (excluding bold markers)
    text = re.sub(r'(?<![*_])([*_])(.*?)\1(?![*_])', r'\2', text)
    
    # Inline Code: `text` -> text
    text = re.sub(r'`([^`]+)`', r'\1', text)

    # 2. Block Elements (Headers, Lists)
    # Headers: # Header -> Header
    text = re.sub(r'^#{1,6}\s+(.*)$', r'\1:', text, flags=re.MULTILINE)
    
    # Lists: - item or 1. item -> item. (add period if missing punctuation)
    def format_list_item(match):
        content = match.group(1).strip()
        if content and not re.search(r'[.!?]$', content):
            content += '.'
        return content
    
    text = re.sub(r'^\s*(?:[-*+]|\d+\.)\s+(.*)$', format_list_item, text, flags=re.MULTILINE)

    # 3. Punctuation & Whitespace Normalization
    text = text.replace("\t", " ")
    text = re.sub(r" +", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    
    # Dashes (Em-dash -> comma for pause, En-dash -> space)
    text = text.replace(" — ", ", ")
    text = text.replace("—", ", ")
    text = text.replace("–", " ")
    
    # Ellipsis
    text = text.replace("…", ", ")

    # 4. Final Cleanup
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return '\n'.join(lines)


class StreamingSpeechPreprocessor:
    """
    Streaming preprocessor for TTS-bound text.

    Buffers incoming raw chunks, detects markdown structures line-by-line,
    and emits clean text segments ready for speech synthesis.

    Supports:
    - Inline markdown stripping (bold, italic, links, code)
    - Header and list normalization
    - Code block suppression with placeholder
    - Table suppression with placeholder
    - Version number / domain dot-spelling for TTS
    """

    def __init__(self):
        self._raw = ""
        self._state = "TEXT"
        self._paragraph = []
        self._code_placeholder_emitted = False

    def reset(self):
        self._raw = ""
        self._state = "TEXT"
        self._paragraph = []
        self._code_placeholder_emitted = False

    def feed(self, chunk: str) -> str:
        """Process incoming chunk and return clean text (may be empty)."""
        self._raw += chunk
        emitted = []
        while True:
            line, self._raw = self._extract_line(self._raw)
            if line is None:
                break
            new_emitted = self._process_line(line)
            emitted.extend(new_emitted)
        return "\n\n".join(emitted)

    def finalize(self) -> str:
        """Flush remaining buffered content and reset state."""
        emitted = []
        if self._raw:
            new_emitted = self._process_line(self._raw)
            emitted.extend(new_emitted)
            self._raw = ""
        if self._paragraph:
            emitted.append(self._flush_paragraph())
        result = "\n\n".join(emitted)
        self.reset()
        return result

    def _extract_line(self, text: str):
        """Extract first complete line if newline present."""
        if '\n' in text:
            idx = text.index('\n')
            return text[:idx], text[idx + 1:]
        return None, text

    def _flush_paragraph(self) -> str:
        text = " ".join(self._paragraph)
        self._paragraph = []
        return text.strip()

    def _emit_paragraph(self) -> list[str]:
        if self._paragraph:
            return [self._flush_paragraph()]
        return []

    def _process_line(self, line: str) -> list[str]:
        emitted = []
        stripped = line.strip()

        # CODE_BLOCK state
        if self._state == "CODE_BLOCK":
            if self._is_code_fence(stripped):
                self._state = "TEXT"
                self._code_placeholder_emitted = False
            return emitted

        # TABLE state
        if self._state == "TABLE":
            if self._is_table_row(stripped):
                return emitted
            # End of table
            self._state = "TEXT"
            # Fall through to process this non-table line

        # Blank line → flush paragraph
        if not stripped:
            emitted.extend(self._emit_paragraph())
            return emitted

        # Code fence detection
        if self._is_code_fence(stripped):
            emitted.extend(self._emit_paragraph())
            self._state = "CODE_BLOCK"
            if not self._code_placeholder_emitted:
                emitted.append("(see this code block)")
                self._code_placeholder_emitted = True
            return emitted

        # Table detection
        if self._is_table_row(stripped):
            if self._state != "TABLE":
                self._state = "TABLE"
                emitted.extend(self._emit_paragraph())
                emitted.append("(see this table)")
            return emitted

        # Structural breaks: headers and list items
        if stripped.startswith('#') or re.match(r'^\s*(?:[-*+]|\d+\.)\s+', stripped):
            emitted.extend(self._emit_paragraph())
            emitted.append(self._process_text_line(stripped))
            return emitted

        # Normal paragraph line
        self._paragraph.append(self._process_text_line(stripped))
        return emitted

    @staticmethod
    def _is_code_fence(line: str) -> bool:
        return bool(re.match(r'^```', line) or re.match(r'^~~~', line))

    @staticmethod
    def _is_table_row(line: str) -> bool:
        return bool(re.match(r'^\|.*\|', line))

    @staticmethod
    def _process_text_line(line: str) -> str:
        text = line

        # Links
        text = re.sub(r'\[([^\]]+)\]\([^)]+\)', '(see this link)', text)
        text = re.sub(r'<(https?://[^>]+)>', '(see this link)', text)

        # Bold
        text = re.sub(r'(\*\*|__)(.*?)\1', r'\2', text)

        # Italic
        text = re.sub(r'(?<![*_])([*_])(.*?)\1(?![*_])', r'\2', text)

        # Inline code
        text = re.sub(r'`([^`]+)`', r'\1', text)

        # Headers
        text = re.sub(r'^#{1,6}\s+(.*)$', r'\1:', text)

        # Blockquotes
        text = re.sub(r'^>\s?(.*)$', r'\1', text)

        # Lists
        def list_item(m):
            content = m.group(1).strip()
            if content and not re.search(r'[.!?]$', content):
                content += '.'
            return content

        text = re.sub(r'^\s*(?:[-*+]|\d+\.)\s+(.*)$', list_item, text)

        # Bare URLs (after markdown links so we don't double-process)
        text = re.sub(r'https?://\S+', '(see this link)', text)

        # Dashes and ellipsis
        text = text.replace(" — ", ", ")
        text = text.replace("—", ", ")
        text = text.replace("–", " ")
        text = text.replace("…", ", ")
        text = re.sub(r'\.{3,}', ', ', text)

        # Whitespace
        text = text.replace("\t", " ")
        text = re.sub(r" +", " ", text)

        # Dot optimization
        text = StreamingSpeechPreprocessor._optimize_dots(text)

        return text.strip()

    @staticmethod
    def _optimize_dots(text: str) -> str:
        # Protect common abbreviations and initialisms from dot replacement
        protected = []
        def protect(m):
            protected.append(m.group(0))
            return f"__ABBR{len(protected)-1}__"

        abbrev_pattern = (
            r'\b(?:e\.g\.|i\.e\.|vs\.|etc\.|et\s+al\.|fig\.|no\.|dr\.|mr\.|mrs\.|ms\.|sr\.|jr\.|'
            r'pp\.|vol\.|vols\.|inc\.|ltd\.|corp\.|co\.|llc\.|d\.c\.|u\.s\.a\.|u\.s\.|u\.k\.|'
            r'a\.m\.|p\.m\.|ph\.d\.|b\.a\.|m\.a\.|m\.d\.|j\.d\.)(?!\w)'
        )
        text = re.sub(abbrev_pattern, protect, text, flags=re.IGNORECASE)

        # version X.Y.Z
        text = re.sub(
            r'(?i)\b(version\s+)(\d+(?:\.\d+)+)\b',
            lambda m: m.group(1) + m.group(2).replace('.', ' dot '),
            text
        )

        # vX.Y.Z
        text = re.sub(
            r'(?i)\b(v)(\d+(?:\.\d+)+)\b',
            lambda m: m.group(1) + ' ' + m.group(2).replace('.', ' dot '),
            text
        )

        # Mixed identifiers / domains (contain non-digit characters)
        def repl(m):
            tok = m.group(1)
            # Preserve simple decimals like 3.14
            if re.match(r'^\d+\.\d+$', tok):
                return tok
            return tok.replace('.', ' dot ')

        text = re.sub(
            r'\b([a-zA-Z0-9_-]+(?:\.[a-zA-Z0-9_-]+)+)\b',
            repl,
            text
        )

        # Restore abbreviations
        for i, val in enumerate(protected):
            text = text.replace(f"__ABBR{i}__", val)

        return text
