# Copyright (c) 2026 Mark Qvist - See LICENSE.md and README.md

"""Text-to-speech preprocessing utilities for lc."""

import re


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
    - Math block / inline math suppression with placeholder
    - Circled numeral normalization
    - Version number / domain dot-spelling for TTS
    """

    def __init__(self):
        self._raw = ""
        self._state = "TEXT"
        self._paragraph = []
        self._code_placeholder_emitted = False
        self._math_placeholder_emitted = False
        self._acronym_map = self._build_acronym_regex_map()

    def _build_acronym_regex_map(self):
        """Build compiled regex patterns for all acronyms, sorted by length descending."""
        patterns = []

        for acronym, phonetic in ACRONYM_PHONETICS.items():
            escaped = re.escape(acronym)
            if '/' in acronym:
                # Word boundaries don't work around /; use lookarounds
                pattern = rf'(?<!\w){escaped}(?!\w)'
            else:
                pattern = rf'\b{escaped}\b'

            patterns.append((re.compile(pattern), phonetic, acronym))

        # Sort by original acronym length (descending) to match longer patterns first
        # e.g., "CI/CD" before "CI", "TCP/IP" before "TCP" or "IP"
        patterns.sort(key=lambda x: len(x[2]), reverse=True)
        return patterns

    def reset(self):
        self._raw = ""
        self._state = "TEXT"
        self._paragraph = []
        self._code_placeholder_emitted = False
        self._math_placeholder_emitted = False

    def feed(self, chunk: str) -> str:
        """Process incoming chunk and return clean text (may be empty)."""
        self._raw += chunk
        emitted = []
        while True:
            line, self._raw = self._extract_line(self._raw)
            if line is None: break
            new_emitted = self._process_line(line)
            emitted.extend(new_emitted)
        emitted = [self._apply_phonetic_replacements(seg) for seg in emitted]
        return "\n\n".join(emitted)

    def _apply_phonetic_replacements(self, text: str) -> str:
        """Apply static phonetizations: Fig. → figure, acronyms → spoken forms."""
        if not text:
            return text

        for target in VARIOUS_PHONETICS:
            repl = VARIOUS_PHONETICS[target]
            text = text.replace(target, repl)

        for pattern, replacement, _original in self._acronym_map:
            def replace_func(match, repl=replacement):
                matched_text = match.group(0)
                if matched_text == matched_text.upper():   return repl
                elif matched_text == matched_text.lower(): return repl.lower()
                else:                                      return repl

            text = pattern.sub(replace_func, text)

        finalized = ""
        for line in text.splitlines():
            line = line.strip()
            if not line[-1] in ".,:;!?": finalized += f"{line}."
            else:                        finalized += f"{line}"

        return finalized

    def finalize(self) -> str:
        """Flush remaining buffered content and reset state."""
        emitted = []
        if self._raw:
            new_emitted = self._process_line(self._raw)
            emitted.extend(new_emitted)
            self._raw = ""
        if self._paragraph:
            emitted.append(self._flush_paragraph())
        emitted = [self._apply_phonetic_replacements(seg) for seg in emitted]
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

        # MATH_BLOCK state
        if self._state == "MATH_BLOCK":
            if self._is_math_block_end(stripped) or self._is_code_fence(stripped):
                self._state = "TEXT"
                self._math_placeholder_emitted = False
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
            if self._is_math_fence(stripped):
                self._state = "MATH_BLOCK"
                if not self._math_placeholder_emitted:
                    emitted.append("(see math in text)")
                    self._math_placeholder_emitted = True
            else:
                self._state = "CODE_BLOCK"
                if not self._code_placeholder_emitted:
                    emitted.append("(see code block)")
                    self._code_placeholder_emitted = True
            return emitted

        # Math block detection
        if self._is_math_block_start(stripped):
            emitted.extend(self._emit_paragraph())
            self._state = "MATH_BLOCK"
            if not self._math_placeholder_emitted:
                emitted.append("(see math in text)")
                self._math_placeholder_emitted = True
            return emitted

        # Table detection
        if self._is_table_row(stripped):
            if self._state != "TABLE":
                self._state = "TABLE"
                emitted.extend(self._emit_paragraph())
                emitted.append("(see this table)")
            return emitted

        # Standalone image lines
        if re.fullmatch(r'(?:!\[[^\]]*\]\(\s*[^\s)]+(?:\s+"[^"]*")?\s*\)\s*)+', stripped):
            emitted.extend(self._emit_paragraph())
            alts = [a.strip() for a in re.findall(r'!\[([^\]]*)\]\([^)]+\)', stripped) if a.strip()]
            emitted.append("Image: " + ", ".join(alts) if alts else "(see image)")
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

    _MATH_BLOCK_START = re.compile(r'^\$\$\s*$|^\\\[\s*$|^\\begin\{[a-zA-Z*]+\}\s*$')
    _MATH_BLOCK_END = re.compile(r'^\$\$\s*$|^\\\]\s*$|^\\end\{[a-zA-Z*]+\}\s*$')
    _MATH_FENCE = re.compile(r'^(`{3,}|~{3,})\s*(?:math|latex|tex)\s*$')

    @staticmethod
    def _is_math_block_start(line: str) -> bool:
        return StreamingSpeechPreprocessor._MATH_BLOCK_START.match(line) is not None

    @staticmethod
    def _is_math_block_end(line: str) -> bool:
        return StreamingSpeechPreprocessor._MATH_BLOCK_END.match(line) is not None

    @staticmethod
    def _is_math_fence(line: str) -> bool:
        return StreamingSpeechPreprocessor._MATH_FENCE.match(line) is not None

    _CIRCLED_NUMERALS = str.maketrans({
        "⓪": "0", "①": "1", "②": "2", "③": "3", "④": "4",
        "⑤": "5", "⑥": "6", "⑦": "7", "⑧": "8", "⑨": "9",
        "⑩": "10", "⑪": "11", "⑫": "12", "⑬": "13", "⑭": "14",
        "⑮": "15", "⑯": "16", "⑰": "17", "⑱": "18", "⑲": "19",
        "⑳": "20",
    })

    @staticmethod
    def _normalize_circled_numbers(text: str) -> str:
        """Normalize circled numerals (⓪, ①, …, ⑳) to plain digits."""
        return text.translate(StreamingSpeechPreprocessor._CIRCLED_NUMERALS)

    @staticmethod
    def _suppress_inline_math(text: str) -> str:
        """Replace inline math spans with a spoken placeholder.

        Handles the unambiguous delimiters ($$...$$, \\(...\\), \\[...\\]) and
        single-dollar spans that are clearly not currency: the opening dollar
        must not be followed by a digit or dot (currency guard), and the
        content must either be compact or contain a math operator, so that
        prose and shell-style variables ("$foo, and $x^2$") are not swallowed.
        """
        text = re.sub(r'\$\$(.+?)\$\$', '(math in text)', text)
        text = re.sub(r'\\\((.+?)\\\)', '(math in text)', text)
        text = re.sub(r'\\\[(.+?)\\\]', '(math in text)', text)
        # Compact single-dollar spans with a math-indicating character
        text = re.sub(
            r'\$(?!\d|\.)([^$\s\n]*[a-zA-Z\\^_{}=<>][^$\s\n]*)\$',
            '(math in text)',
            text
        )
        # Spaced single-dollar spans must contain a math operator
        text = re.sub(
            r'\$(?!\d|\.)([^$\n]*[\\^_{}=<>+\-*/][^$\n]*)\$',
            '(math in text)',
            text
        )
        return text

    @staticmethod
    def _process_inline_code(code: str) -> str:
        code = code.replace("^=", " ex or equals ")
        code = code.replace("|=", " or equals ")
        code = code.replace("!=", " doesn't equal ")
        code = code.replace("+=", " plus equals ")
        code = code.replace("-=", " minus equals ")
        code = code.replace("==", " is equal to ")
        code = code.replace("=", " equals ")
        code = code.replace("_", " ")
        code = code.replace("|", " ")
        code = code.replace("+", " plus ")
        code = code.replace(" - ", " minus ")
        code = code.replace(" ~/", " home directory slash ")
        code = code.replace("/", " slash ")
        code = code.replace('\\', " backslash ")
        code = code.replace('"', "")
        code = code.replace("'", "")
        code = code.replace("(", '')
        code = code.replace(")", '')
        code = code.replace("[", '')
        code = code.replace("]", '')
        code = code.replace("{", '')
        code = code.replace("}", '')
        code = code.replace("@", ' at ')
        return code

    @staticmethod
    def _process_text_line(line: str) -> str:
        text = StreamingSpeechPreprocessor._normalize_circled_numbers(line)

        # Inline math suppression (must precede markdown stripping, so that
        # operators inside math expressions are not consumed by formatting)
        text = StreamingSpeechPreprocessor._suppress_inline_math(text)

        # Images (before links, so the leading ! is not orphaned)
        text = re.sub(r'!\[([^\]]*)\]\([^)]+\)',
                      lambda m: f"{m.group(1).strip()} image" if m.group(1).strip() else "(see image)",
                      text)

        # Links
        text = re.sub(r'\[([^\]]+)\]\([^)]+\)', '(link in text)', text)
        text = re.sub(r'<(https?://[^>]+)>', '(link in text)', text)

        # Bold
        text = re.sub(r'(\*\*|__)(.*?)\1', r'\2', text)

        # Italic
        text = re.sub(r'(?<![*_])([*_])(.*?)\1(?![*_])', r'\2', text)

        # Inline code
        # text = re.sub(r'`([^`]+)`', r'\1', text)
        text = re.sub(r'`([^`]+)`', lambda m: StreamingSpeechPreprocessor._process_inline_code(m.group(1)), text)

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
        text = re.sub(r'https?://\S+', '(link in text)', text)

        # Ellipsis (em/en dashes are normalized in the finalization step)
        text = text.replace("…", ", ")
        text = text.replace('->', ' to ')
        text = text.replace('<-', ' from ')
        text = re.sub(r'\.{3,}', ', ', text)

        # Whitespace
        text = text.replace("\t", " ")
        text = re.sub(r" +", " ", text)

        # Composite phonetization (order-critical: currency/dates/technical/units
        # before decimals/numbers/dots)
        text = StreamingSpeechPreprocessor._optimize_currency(text)
        text = StreamingSpeechPreprocessor._optimize_dates_times(text)
        text = StreamingSpeechPreprocessor._optimize_technical(text)
        text = StreamingSpeechPreprocessor._optimize_units(text)
        text = StreamingSpeechPreprocessor._optimize_decimals(text)
        text = StreamingSpeechPreprocessor._optimize_numbers(text)

        # Dot optimization last
        text = StreamingSpeechPreprocessor._optimize_dots(text)

        # Dash finalization: normalize any remaining em/en dashes into a
        # comma-pause, ensuring natural sentence rhythm in the spoken output
        text = re.sub(r'\s*[–—]\s*', ', ', text)

        return text.strip()

    _ONES = ["", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
             "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
             "seventeen", "eighteen", "nineteen"]
    _TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
    _SCALE = [("", ""), ("thousand", "thousand"), ("million", "million"), ("billion", "billion")]

    _MONTH_MAP = {
        "january": 1, "february": 2, "march": 3, "april": 4,
        "may": 5, "june": 6, "july": 7, "august": 8,
        "september": 9, "october": 10, "november": 11, "december": 12,
        "jan": 1, "feb": 2, "mar": 3, "apr": 4,
        "jun": 6, "jul": 7, "aug": 8,
        "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
    }
    _MONTH_NAMES = {
        1: "January", 2: "February", 3: "March", 4: "April",
        5: "May", 6: "June", 7: "July", 8: "August",
        9: "September", 10: "October", 11: "November", 12: "December",
    }
    _WEEKDAY_NAMES = {
        "monday": "Monday", "mon": "Monday",
        "tuesday": "Tuesday", "tue": "Tuesday", "tues": "Tuesday",
        "wednesday": "Wednesday", "wed": "Wednesday",
        "thursday": "Thursday", "thu": "Thursday", "thur": "Thursday", "thurs": "Thursday",
        "friday": "Friday", "fri": "Friday",
        "saturday": "Saturday", "sat": "Saturday",
        "sunday": "Sunday", "sun": "Sunday",
    }
    _MONTH_PATTERN = "|".join(_MONTH_MAP.keys())
    _WEEKDAY_PATTERN = "Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|Mon|Tue|Wed|Thu|Fri|Sat|Sun"
    _ORDINAL_MAP = {
        1: "first", 2: "second", 3: "third", 5: "fifth",
        8: "eighth", 9: "ninth", 12: "twelfth",
    }
    _SHORT_DECADE_NAMES = {
        0: "noughties", 1: "tens", 2: "twenties", 3: "thirties",
        4: "forties", 5: "fifties", 6: "sixties", 7: "seventies",
        8: "eighties", 9: "nineties",
    }

    @staticmethod
    def _phonetize_integer(number: int) -> str:
        if number == 0:
            return "zero"
        if number < 0:
            return "negative " + StreamingSpeechPreprocessor._phonetize_integer(-number)

        def _less_than_thousand(n: int) -> str:
            if n == 0:
                return ""
            if n < 20:
                return StreamingSpeechPreprocessor._ONES[n]
            if n < 100:
                tens_word = StreamingSpeechPreprocessor._TENS[n // 10]
                rem = n % 10
                if rem:
                    return f"{tens_word}-{StreamingSpeechPreprocessor._ONES[rem]}"
                return tens_word
            hundreds = n // 100
            rem = n % 100
            if rem:
                return f"{StreamingSpeechPreprocessor._ONES[hundreds]} hundred and {_less_than_thousand(rem)}"
            return f"{StreamingSpeechPreprocessor._ONES[hundreds]} hundred"

        chunks = []
        n = number
        while n > 0:
            chunks.append(n % 1000)
            n //= 1000

        parts = []
        for i in range(len(chunks) - 1, -1, -1):
            chunk = chunks[i]
            if chunk == 0:
                continue
            words = _less_than_thousand(chunk)
            if i > 0:
                words += f" {StreamingSpeechPreprocessor._SCALE[i][0]}"
            parts.append(words)

        # British-style "and" before the final <100 chunk when higher groups exist
        if len(parts) >= 2 and chunks[0] > 0 and chunks[0] < 100:
            parts[-1] = "and " + parts[-1]

        return " ".join(parts)

    @staticmethod
    def _phonetize_digits(text: str) -> str:
        _DIGIT_MAP = {
            "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
            "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine"
        }
        return " ".join(_DIGIT_MAP[ch] for ch in text if ch in _DIGIT_MAP)

    @staticmethod
    def _phonetize_decimal_str(s: str) -> str:
        if "." not in s:
            return StreamingSpeechPreprocessor._phonetize_integer(int(s))
        integer_part, frac_part = s.split(".")
        if integer_part and int(integer_part) != 0:
            integer_words = StreamingSpeechPreprocessor._phonetize_integer(int(integer_part))
        else:
            integer_words = "zero"
        digit_words = StreamingSpeechPreprocessor._phonetize_digits(frac_part)
        return f"{integer_words} point {digit_words}"

    @staticmethod
    def _phonetize_version(version_str: str) -> str:
        """Phonetize a dotted version string, e.g. '1.2.3' -> 'one dot two dot three'."""
        parts = version_str.replace('.', ' dot ').split(' dot ')
        phonetic_parts = [StreamingSpeechPreprocessor._phonetize_integer(int(p)) for p in parts]
        return ' dot '.join(phonetic_parts)

    @staticmethod
    def _phonetize_year(year: int) -> str:
        """Phonetize a year number with appropriate century handling."""
        if year < 1000 or year >= 10000:
            return StreamingSpeechPreprocessor._phonetize_integer(year)
        if year == 1000:
            return "one thousand"
        if year == 2000:
            return "two thousand"
        if 2001 <= year <= 2009:
            remainder = StreamingSpeechPreprocessor._phonetize_integer(year % 100)
            return f"two thousand and {remainder}"
        century = year // 100
        remainder = year % 100
        century_words = StreamingSpeechPreprocessor._phonetize_integer(century)
        if remainder == 0:
            return f"{century_words} hundred"
        if remainder < 10:
            rem_words = StreamingSpeechPreprocessor._phonetize_integer(remainder)
            return f"{century_words} oh-{rem_words}"
        rem_words = StreamingSpeechPreprocessor._phonetize_integer(remainder)
        return f"{century_words} {rem_words}"

    @staticmethod
    def _ordinal_to_words(n: int) -> str:
        """Convert an integer 1-99+ to its ordinal word form."""
        if n in StreamingSpeechPreprocessor._ORDINAL_MAP:
            return StreamingSpeechPreprocessor._ORDINAL_MAP[n]
        if n < 20:
            cardinal = StreamingSpeechPreprocessor._phonetize_integer(n)
            if cardinal.endswith("teen"):
                return cardinal[:-4] + "teenth"
            return cardinal + "th"
        if n < 100:
            tens = (n // 10) * 10
            rem = n % 10
            if rem == 0:
                tens_card = StreamingSpeechPreprocessor._phonetize_integer(tens)
                if tens_card.endswith("y"):
                    return tens_card[:-1] + "ieth"
                return tens_card + "th"
            return f"{StreamingSpeechPreprocessor._phonetize_integer(tens)}-{StreamingSpeechPreprocessor._ordinal_to_words(rem)}"
        # 100+ fallback: best-effort for larger ordinals (rare in dates)
        cardinal = StreamingSpeechPreprocessor._phonetize_integer(n)
        if "hundred and " in cardinal:
            prefix, _, last_word = cardinal.rpartition("hundred and ")
            last_word_clean = last_word.replace("-", "").replace(" ", "")
            try:
                last_num = int(last_word_clean)
                return f"{prefix}hundred and {StreamingSpeechPreprocessor._ordinal_to_words(last_num)}"
            except ValueError:
                pass
        if cardinal.endswith("hundred"):
            return cardinal + "th"
        return cardinal + "th"

    @staticmethod
    def _phonetize_time(hour: int, minute: int, second=None, formal: bool = True) -> str:
        """Phonetize a time value."""
        hour_words = StreamingSpeechPreprocessor._phonetize_integer(hour)
        if formal:
            minute_words = StreamingSpeechPreprocessor._phonetize_integer(minute)
            if second is not None:
                second_words = StreamingSpeechPreprocessor._phonetize_integer(second)
                if second == 0 and minute == 0:
                    return f"{hour_words} hours"
                if second == 0:
                    return f"{hour_words} hours and {minute_words} minutes"
                return f"{hour_words} hours, {minute_words} minutes and {second_words} seconds"
            if minute == 0:
                return f"{hour_words} hours"
            return f"{hour_words} hours and {minute_words} minutes"
        # Informal / paired format (used in datetimes)
        minute_words = StreamingSpeechPreprocessor._phonetize_integer(minute)
        if minute < 10:
            minute_words = f"oh-{minute_words}"
        if second is not None:
            second_words = StreamingSpeechPreprocessor._phonetize_integer(second)
            if second < 10:
                second_words = f"oh-{second_words}"
            return f"{hour_words} {minute_words} {second_words}"
        return f"{hour_words} {minute_words}"

    @staticmethod
    def _repl_iso_datetime(m) -> str:
        year = int(m.group(1)); month = int(m.group(2)); day = int(m.group(3))
        hour = int(m.group(4)); minute = int(m.group(5)); second = int(m.group(6))
        month_name = StreamingSpeechPreprocessor._MONTH_NAMES[month]
        day_ord = StreamingSpeechPreprocessor._ordinal_to_words(day)
        year_words = StreamingSpeechPreprocessor._phonetize_year(year)
        time_words = StreamingSpeechPreprocessor._phonetize_time(hour, minute, second, formal=False)
        return f"{month_name} {day_ord}, {year_words}, {time_words}"

    @staticmethod
    def _repl_weekday_datetime_tz(m) -> str:
        weekday = StreamingSpeechPreprocessor._WEEKDAY_NAMES[m.group(1).lower()]
        month_name = StreamingSpeechPreprocessor._MONTH_NAMES[
            StreamingSpeechPreprocessor._MONTH_MAP[m.group(2).lower()]
        ]
        day_ord = StreamingSpeechPreprocessor._ordinal_to_words(int(m.group(3)))
        hour = int(m.group(4))
        minute = int(m.group(5))
        second = m.group(6)
        timezone = m.group(7)
        year_words = StreamingSpeechPreprocessor._phonetize_year(int(m.group(8)))
        if second is not None:
            time_words = StreamingSpeechPreprocessor._phonetize_time(hour, minute, int(second), formal=False)
        else:
            time_words = StreamingSpeechPreprocessor._phonetize_time(hour, minute, formal=False)
        return f"{weekday}, {month_name} {day_ord}, {year_words}, {time_words} {timezone}"

    @staticmethod
    def _repl_iso_date(m) -> str:
        year = int(m.group(1)); month = int(m.group(2)); day = int(m.group(3))
        month_name = StreamingSpeechPreprocessor._MONTH_NAMES[month]
        day_ord = StreamingSpeechPreprocessor._ordinal_to_words(day)
        year_words = StreamingSpeechPreprocessor._phonetize_year(year)
        return f"{month_name} {day_ord}, {year_words}"

    @staticmethod
    def _repl_date_mdy(m) -> str:
        month = StreamingSpeechPreprocessor._MONTH_MAP[m.group(2).lower()]
        day = int(m.group(3))
        year = int(m.group(4))
        month_name = StreamingSpeechPreprocessor._MONTH_NAMES[month]
        day_ord = StreamingSpeechPreprocessor._ordinal_to_words(day)
        year_words = StreamingSpeechPreprocessor._phonetize_year(year)
        return f"{month_name} {day_ord}, {year_words}"

    @staticmethod
    def _repl_date_dmy(m) -> str:
        day = int(m.group(2))
        month = StreamingSpeechPreprocessor._MONTH_MAP[m.group(3).lower()]
        year = int(m.group(4))
        month_name = StreamingSpeechPreprocessor._MONTH_NAMES[month]
        day_ord = StreamingSpeechPreprocessor._ordinal_to_words(day)
        year_words = StreamingSpeechPreprocessor._phonetize_year(year)
        return f"{month_name} {day_ord}, {year_words}"

    @staticmethod
    def _repl_date_mdy_no_year(m) -> str:
        month = StreamingSpeechPreprocessor._MONTH_MAP[m.group(1).lower()]
        day = int(m.group(2))
        month_name = StreamingSpeechPreprocessor._MONTH_NAMES[month]
        day_ord = StreamingSpeechPreprocessor._ordinal_to_words(day)
        return f"{month_name} {day_ord}"

    @staticmethod
    def _repl_date_dmy_no_year(m) -> str:
        day = int(m.group(1))
        month = StreamingSpeechPreprocessor._MONTH_MAP[m.group(2).lower()]
        month_name = StreamingSpeechPreprocessor._MONTH_NAMES[month]
        day_ord = StreamingSpeechPreprocessor._ordinal_to_words(day)
        return f"{month_name} {day_ord}"

    @staticmethod
    def _repl_decade(year: int) -> str:
        century = year // 100
        tens = (year // 10) % 10
        century_words = StreamingSpeechPreprocessor._phonetize_integer(century)
        decade_names = {
            0: "zeros", 1: "tens", 2: "twenties", 3: "thirties",
            4: "forties", 5: "fifties", 6: "sixties", 7: "seventies",
            8: "eighties", 9: "nineties",
        }
        if tens == 0:
            if century == 20:
                return "two thousands"
            return f"{century_words} hundreds"
        return f"{century_words} {decade_names[tens]}"

    @staticmethod
    def _repl_short_decade(decade: int) -> str:
        word = StreamingSpeechPreprocessor._SHORT_DECADE_NAMES.get(decade, f"{decade}s")
        return f"the {word}"

    @staticmethod
    def _repl_era_year(era: str, year: int, era_first: bool = False) -> str:
        year_words = StreamingSpeechPreprocessor._phonetize_year(year)
        era_words = {"AD": "A D", "CE": "C E", "BC": "B C", "BCE": "B C E"}.get(era, era)
        if era_first:
            return f"{era_words} {year_words}"
        return f"{year_words} {era_words}"

    @staticmethod
    def _repl_time(m) -> str:
        hour = int(m.group(1)); minute = int(m.group(2))
        second = m.group(3)
        if second is not None:
            return StreamingSpeechPreprocessor._phonetize_time(hour, minute, int(second), formal=True)
        return StreamingSpeechPreprocessor._phonetize_time(hour, minute, formal=True)

    @staticmethod
    def _repl_time_12h(m) -> str:
        hour = int(m.group(1)); minute = int(m.group(2))
        period = m.group(3).upper().replace(".", "")
        hour_words = StreamingSpeechPreprocessor._phonetize_integer(hour)
        minute_words = StreamingSpeechPreprocessor._phonetize_integer(minute)
        period_words = "A M" if period == "AM" else "P M"
        if minute == 0:
            return f"{hour_words} {period_words}"
        return f"{hour_words} {minute_words} {period_words}"

    @staticmethod
    def _repl_quarter_or_half(m) -> str:
        prefix = m.group(1).upper()
        num = int(m.group(2))
        year = int(m.group(3))
        year_words = StreamingSpeechPreprocessor._phonetize_year(year)
        ord_word = StreamingSpeechPreprocessor._ordinal_to_words(num)
        if prefix == "Q":
            return f"{ord_word} quarter {year_words}"
        elif prefix == "H":
            return f"{ord_word} half {year_words}"
        return m.group(0)

    @staticmethod
    def _optimize_dates_times(text: str) -> str:
        """Pre-process dates, times, decades, ordinals and era-marked years for TTS."""
        # ISO datetime (must precede ISO date); hyphen or true minus accepted
        text = re.sub(
            r'\b(\d{4})[-−](\d{2})[-−](\d{2})[T ](\d{2}):(\d{2}):(\d{2})\b',
            lambda m: StreamingSpeechPreprocessor._repl_iso_datetime(m),
            text
        )
        # ISO date
        text = re.sub(
            r'\b(\d{4})[-−](\d{2})[-−](\d{2})\b',
            lambda m: StreamingSpeechPreprocessor._repl_iso_date(m),
            text
        )
        # Weekday timestamps with timezone: Thu Aug 13 22:00 CEST 2026 (unix
        # "date" output). Must precede the individual full-date, month-day and
        # time rules so the timestamp is consumed as a single unit (otherwise
        # the month-day rule swallows "Aug 13" and the year is misread as a
        # plain number).
        text = re.sub(
            rf'\b({StreamingSpeechPreprocessor._WEEKDAY_PATTERN})[,]?\s+({StreamingSpeechPreprocessor._MONTH_PATTERN})\s+(\d{{1,2}})(?:st|nd|rd|th)?\s+(\d{{1,2}}):(\d{{2}})(?::(\d{{2}}))?\s+([A-Z]{{2,5}})\s+(\d{{3,4}})\b',
            lambda m: StreamingSpeechPreprocessor._repl_weekday_datetime_tz(m),
            text,
            flags=re.IGNORECASE
        )
        # Time ranges: 10:00–10:30, 9:00 AM–10:00 AM (must precede the
        # individual time rules so each side is phonetized separately)
        text = re.sub(
            r'\b(\d{1,2}):(\d{2})\s*([AP]\.?M\.?)?\s*[-–—−]\s*(\d{1,2}):(\d{2})\s*([AP]\.?M\.?)?\b',
            lambda m: (
                f"{m.group(1)}:{m.group(2)}"
                f"{' ' + m.group(3).upper().replace('.', '') if m.group(3) else ''}"
                f" to {m.group(4)}:{m.group(5)}"
                f"{' ' + m.group(6).upper().replace('.', '') if m.group(6) else ''}"
            ),
            text,
            flags=re.IGNORECASE
        )
        # 12-hour time with AM/PM
        text = re.sub(
            r'\b(\d{1,2}):(\d{2})\s*(AM|PM|a\.m\.|p\.m\.)',
            lambda m: StreamingSpeechPreprocessor._repl_time_12h(m),
            text,
            flags=re.IGNORECASE
        )
        # Year ranges
        text = re.sub(
            r'\b(\d{4})\s*[-–—−]\s*(\d{4})\b',
            lambda m: f"{StreamingSpeechPreprocessor._phonetize_year(int(m.group(1)))} to {StreamingSpeechPreprocessor._phonetize_year(int(m.group(2)))}",
            text
        )
        # Prefixed decades (mid-, early-, late-)
        text = re.sub(
            r'\b(mid-|early-|late-)(\d{4})s\b',
            lambda m: f"{m.group(1)}{StreamingSpeechPreprocessor._repl_decade(int(m.group(2)))}",
            text
        )
        # Short decades (the '50s, the 50s)
        text = re.sub(
            r"\bthe\s+['\"]?(\d)0s\b",
            lambda m: StreamingSpeechPreprocessor._repl_short_decade(int(m.group(1))),
            text
        )
        # Bare decades (1980s)
        text = re.sub(
            r'\b(\d{4})s\b',
            lambda m: StreamingSpeechPreprocessor._repl_decade(int(m.group(1))),
            text
        )
        # Era-marked years (number first)
        text = re.sub(
            r'\b(\d{1,4})\s*(AD|CE|BCE|BC)\b',
            lambda m: StreamingSpeechPreprocessor._repl_era_year(m.group(2).upper(), int(m.group(1))),
            text,
            flags=re.IGNORECASE
        )
        # Era-marked years (era first)
        text = re.sub(
            r'\b(AD|CE|BCE|BC)\s*(\d{1,4})\b(?!\s*[,.:]\d)',
            lambda m: StreamingSpeechPreprocessor._repl_era_year(m.group(1).upper(), int(m.group(2)), era_first=True),
            text,
            flags=re.IGNORECASE
        )
        # Fiscal years
        text = re.sub(
            r'\b(FY|fy)(\d{4})\b',
            lambda m: f"fiscal year {StreamingSpeechPreprocessor._phonetize_year(int(m.group(2)))}",
            text
        )
        # Quarter / Half years
        text = re.sub(
            r'\b([QHqh])([1-4])\s+(\d{4})\b',
            lambda m: StreamingSpeechPreprocessor._repl_quarter_or_half(m),
            text
        )
        # Circa years
        text = re.sub(
            r'\b(ca\.?|c\.)\s+(\d{1,4})\b(?!\s*[,.:]\d)',
            lambda m: f"circa {StreamingSpeechPreprocessor._phonetize_year(int(m.group(2)))}",
            text,
            flags=re.IGNORECASE
        )

        # Day range in Month Year: 16–25 December 1989
        text = re.sub(
            rf'\b(\d{{1,2}})(?:st|nd|rd|th)?\s*[-–—−]\s*(\d{{1,2}})(?:st|nd|rd|th)?\s+({StreamingSpeechPreprocessor._MONTH_PATTERN})\s+(\d{{3,4}})\b',
            lambda m: (
                f"{StreamingSpeechPreprocessor._ordinal_to_words(int(m.group(1)))} to "
                f"{StreamingSpeechPreprocessor._ordinal_to_words(int(m.group(2)))} of "
                f"{m.group(3).title()}, {StreamingSpeechPreprocessor._phonetize_year(int(m.group(4)))}"
            ),
            text,
            flags=re.IGNORECASE
        )

        # Day Month to Month Year: 10 November–December 1989
        text = re.sub(
            rf'\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({StreamingSpeechPreprocessor._MONTH_PATTERN})\s*[-–—−]\s*({StreamingSpeechPreprocessor._MONTH_PATTERN})\s+(\d{{3,4}})\b',
            lambda m: (
                f"{m.group(2).title()} {StreamingSpeechPreprocessor._ordinal_to_words(int(m.group(1)))} to "
                f"{m.group(3).title()}, {StreamingSpeechPreprocessor._phonetize_year(int(m.group(4)))}"
            ),
            text,
            flags=re.IGNORECASE
        )

        # Month to Month Year: September–October 1989
        text = re.sub(
            rf'\b({StreamingSpeechPreprocessor._MONTH_PATTERN})\s*[-–—−]\s*({StreamingSpeechPreprocessor._MONTH_PATTERN})\s+(\d{{3,4}})\b',
            lambda m: (
                f"{m.group(1).title()} to {m.group(2).title()}, "
                f"{StreamingSpeechPreprocessor._phonetize_year(int(m.group(3)))}"
            ),
            text,
            flags=re.IGNORECASE
        )

        # Full dates: Month Day, Year (with optional weekday)
        text = re.sub(
            rf'\b(?:({StreamingSpeechPreprocessor._WEEKDAY_PATTERN})[,]?\s+)?({StreamingSpeechPreprocessor._MONTH_PATTERN})\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{3,4}})\b',
            lambda m: StreamingSpeechPreprocessor._repl_date_mdy(m),
            text,
            flags=re.IGNORECASE
        )
        # Full dates: Day Month Year (with optional weekday)
        text = re.sub(
            rf'\b(?:({StreamingSpeechPreprocessor._WEEKDAY_PATTERN})[,]?\s+)?(\d{{1,2}})(?:st|nd|rd|th)?\s+({StreamingSpeechPreprocessor._MONTH_PATTERN})\s+(\d{{3,4}})\b',
            lambda m: StreamingSpeechPreprocessor._repl_date_dmy(m),
            text,
            flags=re.IGNORECASE
        )
        # Month Day (no year)
        text = re.sub(
            rf'\b({StreamingSpeechPreprocessor._MONTH_PATTERN})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?!\s*,?\s*\d{{3,4}})',
            lambda m: StreamingSpeechPreprocessor._repl_date_mdy_no_year(m),
            text,
            flags=re.IGNORECASE
        )
        # Day Month (no year)
        text = re.sub(
            rf'\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({StreamingSpeechPreprocessor._MONTH_PATTERN})\b(?!\s*,?\s*\d{{3,4}})',
            lambda m: StreamingSpeechPreprocessor._repl_date_dmy_no_year(m),
            text,
            flags=re.IGNORECASE
        )

        # Abbreviated ranges like 1982-83
        text = re.sub(
            r'(?<!\d)(\d{4})\s*[-–—−/]\s*(\d{2})\b(?!\d)(?!\s*[,.:]\d)',
            lambda m: (
                f"{StreamingSpeechPreprocessor._phonetize_year(int(m.group(1)))} "
                f"to {StreamingSpeechPreprocessor._phonetize_year(int(str(m.group(1))[:2] + m.group(2)))}"
            ),
            text
        )

        # Standalone year ranges (e.g., 1982-2012, 1982–2012)
        text = re.sub(
            r'\b(\d{4})\s*[-–—−]\s*(\d{4})\b',
            lambda m: f"{StreamingSpeechPreprocessor._phonetize_year(int(m.group(1)))} to {StreamingSpeechPreprocessor._phonetize_year(int(m.group(2)))}",
            text
        )

        # Contextual years (prepositions that strongly imply year meaning)
        text = re.sub(
            r'\b(in|from|to|during|until|since|around|about|circa|by|before|after|across|of|the)\s+(\d{1,4})\b(?!\s*[,.:]\d)',
            lambda m: f"{m.group(1)} {StreamingSpeechPreprocessor._phonetize_year(int(m.group(2)))}",
            text,
            flags=re.IGNORECASE
        )
        text = re.sub(
            r'\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|january|february|march|april|may|june|july|august|september|october|november|december)\s+(\d{1,4})\b(?!\s*[,.:]\d)',
            lambda m: f"{m.group(1)} {StreamingSpeechPreprocessor._phonetize_year(int(m.group(2)))}",
            text,
            flags=re.IGNORECASE
        )
        
        # Standalone 24-hour times
        text = re.sub(
            r'\b(\d{1,2}):(\d{2})(?::(\d{2}))?\b',
            lambda m: StreamingSpeechPreprocessor._repl_time(m),
            text
        )
        # Standalone ordinals
        text = re.sub(
            r'\b(\d{1,2})(?:st|nd|rd|th)\b',
            lambda m: StreamingSpeechPreprocessor._ordinal_to_words(int(m.group(1))),
            text
        )
        return text

    _TECH_NUMBER = r'\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?'

    _TECHNICAL_RATE_UNITS = {
        "h": "hour", "hr": "hour", "hrs": "hours",
        "min": "minute", "mins": "minutes", "minute": "minute", "minutes": "minutes",
        "s": "second", "sec": "second", "secs": "seconds", "second": "second", "seconds": "seconds",
        "ms": "millisecond", "millisecond": "millisecond", "milliseconds": "milliseconds",
        "d": "day", "day": "day", "days": "days",
        "wk": "week", "week": "week", "weeks": "weeks",
        "mo": "month", "month": "month", "months": "months",
        "yr": "year", "year": "year", "years": "years",
    }

    _TECHNICAL_SPEED_UNITS = {
        "km/h": ("kilometer per hour", "kilometers per hour"),
        "km/s": ("kilometer per second", "kilometers per second"),
        "m/s": ("meter per second", "meters per second"),
        "mi/h": ("mile per hour", "miles per hour"),
        "mph": ("mile per hour", "miles per hour"),
    }

    _TECH_RATE_PATTERN = re.compile(
        r'\b(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*/\s*(' +
        '|'.join(re.escape(u) for u in sorted(_TECHNICAL_RATE_UNITS, key=len, reverse=True)) +
        r')\b'
    )

    _TECH_SPEED_PATTERN = re.compile(
        r'\b(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(' +
        '|'.join(re.escape(u) for u in sorted(_TECHNICAL_SPEED_UNITS, key=len, reverse=True)) +
        r')(²)?\b'
    )

    @staticmethod
    def _repl_rate(m) -> str:
        unit = StreamingSpeechPreprocessor._TECHNICAL_RATE_UNITS[m.group(2)]
        return f"{m.group(1)} per {unit}"

    @staticmethod
    def _repl_speed(m) -> str:
        singular, plural = StreamingSpeechPreprocessor._TECHNICAL_SPEED_UNITS[m.group(2)]
        value = float(m.group(1).replace(",", ""))
        unit = singular if value == 1 and '.' not in m.group(1) else plural
        if m.group(3):
            unit += " squared"
        return f"{m.group(1)} {unit}"

    _TECH_SQUARE_CUBE_UNITS = {
        "mm": "millimeter", "cm": "centimeter", "m": "meter", "km": "kilometer",
        "nm": "nanometer", "μm": "micrometer", "µm": "micrometer",
        "in": "inch", "ft": "foot", "yd": "yard", "mi": "mile",
        "l": "liter", "L": "liter", "ml": "milliliter", "mL": "milliliter",
    }

    _TECH_SQUARE_PATTERN = re.compile(
        r'\b(\d+(?:\.\d+)?)?\s*(' +
        '|'.join(re.escape(u) for u in sorted(_TECH_SQUARE_CUBE_UNITS, key=len, reverse=True)) +
        r')([²³])\b'
    )

    _TECH_FRACTION_DENOMINATORS = (2, 3, 4, 5, 6, 8, 10, 16)

    @staticmethod
    def _exponent_words(sign: str, exponent: str) -> str:
        if not sign and exponent == "2":
            return "squared"
        if not sign and exponent == "3":
            return "cubed"
        if sign:
            return f"to the power of negative {exponent}"
        return f"to the power of {exponent}"

    @staticmethod
    def _phonetize_fraction(numerator: int, denominator: int) -> str:
        if denominator == 2 and numerator == 1:
            return "one half"
        if denominator == 4:
            word = "quarter" if numerator == 1 else "quarters"
            return f"{StreamingSpeechPreprocessor._phonetize_integer(numerator)} {word}"
        ordinal = StreamingSpeechPreprocessor._ordinal_to_words(denominator)
        plural = "" if numerator == 1 else "s"
        num_word = StreamingSpeechPreprocessor._phonetize_integer(numerator)
        return f"{num_word} {ordinal}{plural}"

    @staticmethod
    def _repl_square_cube(m) -> str:
        num = m.group(1)
        unit = StreamingSpeechPreprocessor._TECH_SQUARE_CUBE_UNITS[m.group(2)]
        shape = "square" if m.group(3) == "²" else "cubic"
        if num:
            value = float(num.replace(",", ""))
            unit_word = unit if value == 1 else unit + "s"
            return f"{num} {shape} {unit_word}"
        return f"{shape} {unit}s"

    @staticmethod
    def _optimize_technical(text: str) -> str:
        """Pre-process technical number notation for TTS.

        Normalizes signs, countdowns, apertures, ratios, dimensions, numeric
        ranges, slash-rates, speed compounds and percentages into plain
        notation that the later phonetization stages speak correctly. Only
        notation is rewritten here; all numbers are left raw for the
        decimals/numbers/units stages to phonetize.
        """
        # Scientific notation: 5×10^3 → "5 times 10 cubed"
        text = re.sub(
            rf'\b({StreamingSpeechPreprocessor._TECH_NUMBER})\s*×\s*({StreamingSpeechPreprocessor._TECH_NUMBER})\s*\^\s*(−)?({StreamingSpeechPreprocessor._TECH_NUMBER})\b',
            lambda m: f"{m.group(1)} times {m.group(2)} {StreamingSpeechPreprocessor._exponent_words(m.group(3), m.group(4))}",
            text
        )
        # Exponents: 10^3 → "10 cubed", 2^32 → "2 to the power of 32"
        # (runs before the minus-sign rule so negative exponents survive)
        text = re.sub(
            rf'\b({StreamingSpeechPreprocessor._TECH_NUMBER})\s*\^\s*(−)?({StreamingSpeechPreprocessor._TECH_NUMBER})\b',
            lambda m: f"{m.group(1)} {StreamingSpeechPreprocessor._exponent_words(m.group(2), m.group(3))}",
            text
        )
        # True minus sign (U+2212) and plus-or-minus
        text = re.sub(r'\s*−\s*', ' minus ', text)
        text = re.sub(r'\s*±\s*', ' plus or minus ', text)

        # Countdown notation: T-10 min → "T minus 10 min" (requires a time
        # unit ahead, so model names like "T-1000" are not mangled)
        text = re.sub(
            r'\b[Tt]\s*[-–]\s*(\d+(?:\.\d+)?)(?=\s*(?:min|mins?|minutes?|s|secs?|seconds?|h|hrs?|hours?|d|days?)\b)',
            lambda m: f"T minus {m.group(1)}",
            text
        )

        # Aperture notation: f/2.8 → "F 2.8" (digit lookahead keeps file
        # paths like f/foo untouched)
        text = re.sub(r'\bf/(?=\d)', 'F ', text)

        # Aspect ratios: 16:9 → "16 to 9" (single-digit right side never
        # collides with hh:mm times)
        text = re.sub(
            r'\b(\d{1,3}):(\d)\b',
            lambda m: f"{m.group(1)} to {m.group(2)}",
            text
        )

        # Dimensions and products: 24×36 mm → "24 by 36 mm"
        text = re.sub(
            rf'\b({StreamingSpeechPreprocessor._TECH_NUMBER})\s*×\s*({StreamingSpeechPreprocessor._TECH_NUMBER})\b',
            lambda m: f"{m.group(1)} by {m.group(2)}",
            text
        )
        # Multiples: 2× faster → "2 times faster"
        text = re.sub(
            rf'\b({StreamingSpeechPreprocessor._TECH_NUMBER})\s*×(?!\s*\d)',
            lambda m: f"{m.group(1)} times",
            text
        )

        # Full-unit ranges: 14 mm–24 mm → "14 to 24 mm", 3 GHz–5 GHz → ...
        text = re.sub(
            rf'\b({StreamingSpeechPreprocessor._TECH_NUMBER})\s*([a-zA-Zµ°%]+)\s*[-–—]\s*({StreamingSpeechPreprocessor._TECH_NUMBER})\s*\2\b',
            lambda m: f"{m.group(1)} to {m.group(3)} {m.group(2)}",
            text
        )

        # Numeric ranges: 14–24, 15-25, 1.5–2.8 → "N to M"
        # Guardrails: no digit/dot/dash before the first number (identifiers,
        # version chains), no leading-zero second endpoint (date-like), no
        # dash-digit continuation (1-2-3 chains)
        text = re.sub(
            rf'(?<![\d.\-–—])\b({StreamingSpeechPreprocessor._TECH_NUMBER})\s*[-–—]\s*((?:0(?:\.\d+)?|[1-9]\d{{0,2}}(?:,\d{{3}})+(?:\.\d+)?|[1-9]\d*(?:\.\d+)?))\b(?!\s*[-–—]\s*\d)',
            lambda m: f"{m.group(1)} to {m.group(2)}",
            text
        )

        # Slash-rates: 100/hr → "100 per hour", 50/s → "50 per second"
        text = StreamingSpeechPreprocessor._TECH_RATE_PATTERN.sub(
            lambda m: StreamingSpeechPreprocessor._repl_rate(m), text
        )

        # Speed compounds: 60 km/h → "60 kilometers per hour", 45 mph → ...
        text = StreamingSpeechPreprocessor._TECH_SPEED_PATTERN.sub(
            lambda m: StreamingSpeechPreprocessor._repl_speed(m), text
        )

        # Squares and cubes: 25 m² → "25 square meters", 8 m³ → "8 cubic
        # meters" (runs before the units stage, so superscripted units are
        # never misread by the ambiguous-m or unit handling)
        text = StreamingSpeechPreprocessor._TECH_SQUARE_PATTERN.sub(
            lambda m: StreamingSpeechPreprocessor._repl_square_cube(m), text
        )
        # Superscript digits: 10³ → "10 cubed", 2² → "2 squared"
        text = re.sub(
            r'\b(\d+(?:\.\d+)?)([²³])\b',
            lambda m: f"{m.group(1)} {'squared' if m.group(2) == '²' else 'cubed'}",
            text
        )
        # Residual superscripts on words: second² → "second squared"
        text = re.sub(
            r'([a-zA-Zµ]+)([²³])\b',
            lambda m: f"{m.group(1)} {'squared' if m.group(2) == '²' else 'cubed'}",
            text
        )

        # Common fractions: 1/2 → "one half", 3/4 → "three quarters"
        # (whitelisted small denominators only, so dates and paths like
        # 3/4/2026 or 1/2/3 are never misread)
        text = re.sub(
            r'(?<![\d./])\b([1-9])\s*/\s*(2|3|4|5|6|8|10|16)\b(?!\s*/\s*\d)',
            lambda m: StreamingSpeechPreprocessor._phonetize_fraction(int(m.group(1)), int(m.group(2))),
            text
        )

        # Percentage (also covers sentence-final %, which the legacy
        # "% " replacement could not)
        text = re.sub(
            rf'\b({StreamingSpeechPreprocessor._TECH_NUMBER})\s*%',
            lambda m: f"{m.group(1)} percent",
            text
        )

        return text

    @staticmethod
    def _optimize_decimals(text: str) -> str:
        # Match decimal numbers but exclude version-like sequences (multiple dots).
        # Negative lookbehind avoids digits preceded by dot in a chain;
        # negative lookahead avoids digits followed by dot+digit.
        pattern = re.compile(r'(?<!\d\.)\b(\d+\.\d+)\b(?!\.\d)')

        def repl(m):
            match_str = m.group(1)
            # Protect common standard identifiers (IEEE 802.x, etc.)
            if re.match(r'^80[0-9]\.\d+$', match_str):
                return match_str
            return StreamingSpeechPreprocessor._phonetize_decimal_str(match_str)

        return pattern.sub(repl, text)

    _CODE_CONTEXT = re.compile(r'(?i)(?:serial|code|id|pin|model|part|version)[\s:]*$')

    @staticmethod
    def _optimize_numbers(text: str) -> str:
        # Match integers with optional comma separators, excluding version chains
        # and numbers preceded by hyphens (hostnames/identifiers).
        pattern = re.compile(r'(?<!\d\.)(?<!-)\b(\d{1,3}(?:,\d{3})+|\d+)\b(?!\.\d)')

        def repl(m):
            num_str = m.group(1).replace(',', '')

            # Leading zeros indicate a code/serial -> read digit-by-digit
            if len(num_str) > 1 and num_str.startswith('0'):
                return StreamingSpeechPreprocessor._phonetize_digits(num_str)

            # Short numbers in code-context -> read digit-by-digit
            if len(num_str) <= 3:
                start = max(0, m.start() - 40)
                window = text[start:m.start()]
                if StreamingSpeechPreprocessor._CODE_CONTEXT.search(window):
                    return StreamingSpeechPreprocessor._phonetize_digits(num_str)

            return StreamingSpeechPreprocessor._phonetize_integer(int(num_str))

        return pattern.sub(repl, text)

    _UNIT_FORMS = {
        # Data storage
        "B": ("byte", "bytes"),
        "KB": ("kilobyte", "kilobytes"), "kb": ("kilobyte", "kilobytes"), "Kb": ("kilobyte", "kilobytes"), "K": ("kay", "kays"),
        "MB": ("megabyte", "megabytes"), "mb": ("megabyte", "megabytes"), "Mb": ("megabyte", "megabytes"), "M": ("meg", "megs"),
        "GB": ("gigabyte", "gigabytes"), "gb": ("gigabyte", "gigabytes"), "Gb": ("gigabyte", "gigabytes"), "G": ("gig", "gigs"),
        "TB": ("terabyte", "terabytes"), "tb": ("terabyte", "terabytes"), "Tb": ("terabyte", "terabytes"), "T": ("terra", "terras"),
        "PB": ("petabyte", "petabytes"), "pb": ("petabyte", "petabytes"), "Pb": ("petabyte", "petabytes"), "P": ("peta", "petas"),
        "KiB": ("kibibyte", "kibibytes"),
        "MiB": ("mebibyte", "mebibytes"),
        "GiB": ("gibibyte", "gibibytes"),
        "TiB": ("tebibyte", "tebibytes"),
        "PiB": ("pebibyte", "pebibytes"),
        "b": ("bit", "bits"),
        "Kb": ("kilobit", "kilobits"), "kb": ("kilobit", "kilobits"),
        "Mb": ("megabit", "megabits"), "mb": ("megabit", "megabits"),
        "Gb": ("gigabit", "gigabits"), "gb": ("gigabit", "gigabits"),
        "Tb": ("terabit", "terabits"), "tb": ("terabit", "terabits"),
        "Pb": ("petabit", "petabits"), "pb": ("petabit", "petabits"),
        "Kbps": ("kilobits per second", "kilobits per second"), "kbps": ("kilobits per second", "kilobits per second"),
        "Mbps": ("megabits per second", "megabits per second"), "mbps": ("megabits per second", "megabits per second"),
        "Gbps": ("gigabits per second", "gigabits per second"), "gbps": ("gigabits per second", "gigabits per second"),
        "Tbps": ("terabits per second", "terabits per second"), "tbps": ("terabits per second", "terabits per second"),
        "Kb/s": ("kilobits per second", "kilobits per second"), "kb/s": ("kilobits per second", "kilobits per second"),
        "Mb/s": ("megabits per second", "megabits per second"), "mb/s": ("megabits per second", "megabits per second"),
        "Gb/s": ("gigabits per second", "gigabits per second"), "gb/s": ("gigabits per second", "gigabits per second"),
        "Tb/s": ("terabits per second", "terabits per second"), "tb/s": ("terabits per second", "terabits per second"),
        "KBps": ("kilobyte per second", "kilobytes per second"), "kBps": ("kilobyte per second", "kilobytes per second"),
        "MBps": ("megabyte per second", "megabytes per second"), "mBps": ("megabyte per second", "megabytes per second"),
        "GBps": ("gigabyte per second", "gigabytes per second"), "gBps": ("gigabyte per second", "gigabytes per second"),
        "TBps": ("terabyte per second", "terabytes per second"), "tBps": ("terabyte per second", "terabytes per second"),
        "KB/s": ("kilobyte per second", "kilobytes per second"), "kB/s": ("kilobyte per second", "kilobytes per second"),
        "MB/s": ("megabyte per second", "megabytes per second"), "mB/s": ("megabyte per second", "megabytes per second"),
        "GB/s": ("gigabyte per second", "gigabytes per second"), "gB/s": ("gigabyte per second", "gigabytes per second"),
        "TB/s": ("terabyte per second", "terabytes per second"), "tB/s": ("terabyte per second", "terabytes per second"),
        # Time
        "ms": ("millisecond", "milliseconds"),
        "s": ("second", "seconds"),
        "sec": ("second", "seconds"),
        "min": ("minute", "minutes"),
        "h": ("hour", "hours"), "hr": ("hour", "hours"), "hrs": ("hours", "hours"),
        "d": ("day", "days"),
        # Frequency
        "Hz": ("hertz", "hertz"),
        "kHz": ("kilohertz", "kilohertz"), "KHz": ("kilohertz", "kilohertz"),
        "MHz": ("megahertz", "megahertz"), "MHZ": ("megahertz", "megahertz"), "Mhz": ("megahertz", "megahertz"),
        "GHz": ("gigahertz", "gigahertz"), "GHZ": ("gigahertz", "gigahertz"), "Ghz": ("gigahertz", "gigahertz"),
        "THz": ("terahertz", "terahertz"),
        # Distance
        "nm": ("nanometer", "nanometers"),
        "μm": ("micrometer", "micrometers"),
        "mm": ("millimeter", "millimeters"),
        "cm": ("centimeter", "centimeters"),
        "km": ("kilometer", "kilometers"), "Km": ("kilometer", "kilometers"), "KM": ("kilometer", "kilometers"),
        # Weight
        "mg": ("milligram", "milligrams"),
        "g": ("gram", "grams"),
        "kg": ("kilogram", "kilograms"),
        # Power
        "mW": ("milliwatt", "milliwatts"),
        "W": ("watt", "watts"),
        "kW": ("kilowatt", "kilowatts"), "KW": ("kilowatt", "kilowatts"),
        "MW": ("megawatt", "megawatts"),
        # Electrical
        "mV": ("millivolt", "millivolts"),
        "V": ("volt", "volts"),
        "kV": ("kilovolt", "kilovolts"), "KV": ("kilovolt", "kilovolts"),
        "mA": ("milliampere", "milliamperes"),
        "mAh": ("milliampere-hour", "milliampere-hours"),
        "A": ("ampere", "amperes"),
        # Temperature
        "°C": ("degree Celsius", "degrees Celsius"),
        "°F": ("degree Fahrenheit", "degrees Fahrenheit"),
        "°K": ("kelvin", "kelvin"),
        # Sound / Signal
        "dB": ("decibel", "decibels"),
        "dBm": ("decibel-milliwatt", "decibel-milliwatts"),
        "dBi": ("decibel isotropic", "decibels isotropic"),
        # Speed
        "kt": ("knot", "knots"),
        # Energy / Power
        "Wh": ("watt-hour", "watt-hours"),
        "kWh": ("kilowatt-hour", "kilowatt-hours"),
        "MWh": ("megawatt-hour", "megawatt-hours"),
        "GWh": ("gigawatt-hour", "gigawatt-hours"),
        "Ah": ("ampere-hour", "ampere-hours"),
        "kVA": ("kilovolt-ampere", "kilovolt-amperes"),
        # Pressure
        "Pa": ("pascal", "pascals"),
        "kPa": ("kilopascal", "kilopascals"),
        "hPa": ("hectopascal", "hectopascals"),
        "mbar": ("millibar", "millibars"),
        "psi": ("pound per square inch", "pounds per square inch"),
        # Rotation
        "rpm": ("revolutions per minute", "revolutions per minute"),
        "RPM": ("revolutions per minute", "revolutions per minute"),
        # Area
        "ha": ("hectare", "hectares"),
    }

    _UNIT_KEYS_SORTED = sorted(_UNIT_FORMS.keys(), key=len, reverse=True)
    _UNIT_PATTERN = re.compile(r'\b(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(' + '|'.join(re.escape(k) for k in _UNIT_KEYS_SORTED) + r')\b')

    @staticmethod
    def _optimize_units(text: str) -> str:
        def repl(m):
            num_str = m.group(1).replace(',', '')
            unit_key = m.group(2)
            singular, plural = StreamingSpeechPreprocessor._UNIT_FORMS[unit_key]
            num_val = float(num_str)
            # Decimal notation signals a measured quantity, so "1.0 kg" reads
            # plural while the exact integer "1 kg" stays singular
            unit_word = singular if num_val == 1 and '.' not in num_str else plural

            if '.' in num_str:
                num_words = StreamingSpeechPreprocessor._phonetize_decimal_str(num_str)
            else:
                num_words = StreamingSpeechPreprocessor._phonetize_integer(int(num_str))

            return f"{num_words} {unit_word}"

        # Disambiguate 'm' first while surrounding time units are still in raw form
        text = StreamingSpeechPreprocessor._optimize_ambiguous_m(text)
        text = StreamingSpeechPreprocessor._UNIT_PATTERN.sub(repl, text)
        return text

    _TIME_UNIT_NEARBY = re.compile(r'\b\d+(?:\.\d+)?\s*(?:h|hr|hrs|min|s|sec|ms|d)\b')
    _TIME_PREP_M = re.compile(r'\b(?:in|after)\s+\d+m\b')
    _TIME_POST_M = re.compile(r'\b\d+m\s+ago\b')
    # Match loadavg interval notation: small integer minute values separated by slashes
    _LOADAVG_M = re.compile(r'\b(?:[1-9]|[1-5]\d)m\s*/\s*(?:[1-9]|[1-5]\d)m(?:\s*/\s*(?:[1-9]|[1-5]\d)m)?\b')

    @staticmethod
    def _optimize_ambiguous_m(text: str) -> str:
        """Disambiguate 'm' as meters vs minutes using contextual heuristics."""
        def repl(m):
            num_str = m.group(1).replace(',', '')

            # Look for time-context clues in a window around the match
            pos = m.start()
            window_start = max(0, pos - 25)
            window_end = min(len(text), pos + len(m.group(0)) + 25)
            window = text[window_start:window_end]

            is_minutes = (
                StreamingSpeechPreprocessor._TIME_UNIT_NEARBY.search(window) is not None
                or StreamingSpeechPreprocessor._TIME_PREP_M.search(text) is not None
                or StreamingSpeechPreprocessor._TIME_POST_M.search(text) is not None
                or StreamingSpeechPreprocessor._LOADAVG_M.search(text) is not None
            )

            if is_minutes:
                unit_word = "minute" if float(num_str) == 1 and '.' not in num_str else "minutes"
                if '.' in num_str:
                    return f"{StreamingSpeechPreprocessor._phonetize_decimal_str(num_str)} {unit_word}"
                return f"{StreamingSpeechPreprocessor._phonetize_integer(int(num_str))} {unit_word}"

            # Decimal + m defaults to meters (minutes are rarely written with
            # decimals); decimal notation reads plural ("1.0 m" → one point
            # zero meters)
            if '.' in num_str:
                return f"{StreamingSpeechPreprocessor._phonetize_decimal_str(num_str)} meters"

            unit_word = "meter" if int(num_str) == 1 else "meters"
            return f"{StreamingSpeechPreprocessor._phonetize_integer(int(num_str))} {unit_word}"

        # Match standalone 'm' not preceded by k/K/c/C (protecting km, cm, mm)
        return re.sub(r'(?<![kKcC])\b(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*m\b', repl, text)

    CURRENCY_PHONETICS = {"$": "dollar", "€": "euro", "¥": "yen"}

    @staticmethod
    def _currency_repl(symbol: str, amount_str: str) -> str:
        currency = StreamingSpeechPreprocessor.CURRENCY_PHONETICS.get(symbol, "unit")
        subunit = "cent"

        if amount_str.startswith('.'):
            amount_str = '0' + amount_str

        amount_str = amount_str.replace(',', '')

        if '.' in amount_str:
            integer_str, frac_str = amount_str.split('.')
            integer_val = int(integer_str)
            # Normalize fractional to 2 digits for cents
            frac_str = (frac_str + '00')[:2]
            cent_val = int(frac_str)
        else:
            integer_val = int(amount_str)
            cent_val = 0

        if currency == "yen":
            if cent_val > 0:
                num_words = StreamingSpeechPreprocessor._phonetize_decimal_str(amount_str)
                return f"{num_words} yen"
            num_words = StreamingSpeechPreprocessor._phonetize_integer(integer_val)
            return f"{num_words} yen"

        parts = []
        if integer_val > 0:
            curr_word = currency if integer_val == 1 else f"{currency}s"
            parts.append(f"{StreamingSpeechPreprocessor._phonetize_integer(integer_val)} {curr_word}")

        if cent_val > 0:
            cent_word = subunit if cent_val == 1 else f"{subunit}s"
            parts.append(f"{StreamingSpeechPreprocessor._phonetize_integer(cent_val)} {cent_word}")

        if not parts:
            return f"zero {currency}s"

        if len(parts) == 2:
            return f"{parts[0]} and {parts[1]}"
        return parts[0]

    @staticmethod
    def _optimize_currency(text: str) -> str:
        # Symbol before amount: $5, $ 5.10, $.50, $1,234.56
        text = re.sub(
            r'([$€¥])\s*(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)',
            lambda m: StreamingSpeechPreprocessor._currency_repl(m.group(1), m.group(2)),
            text
        )
        # Symbol after amount: 5$, 5.10 €, 1,234.56 €
        text = re.sub(
            r'(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*([$€¥])',
            lambda m: StreamingSpeechPreprocessor._currency_repl(m.group(2), m.group(1)),
            text
        )
        return text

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
            r'a\.m\.|p\.m\.|ph\.d\.|b\.a\.|m\.a\.|m\.d\.|j\.d\.|p\.s\.|ps\.|p\.p\.s\.|pps\.)(?!\w)'
        )
        text = re.sub(abbrev_pattern, protect, text, flags=re.IGNORECASE)

        # version X.Y.Z
        text = re.sub(
            r'(?i)\b(version\s+)(\d+(?:\.\d+)+)\b',
            lambda m: m.group(1) + StreamingSpeechPreprocessor._phonetize_version(m.group(2)),
            text
        )

        # vX.Y.Z
        text = re.sub(
            r'(?i)\b(v)(\d+(?:\.\d+)+)\b',
            lambda m: m.group(1) + ' ' + StreamingSpeechPreprocessor._phonetize_version(m.group(2)),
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


ABBREVS = {
    'mr', 'mrs', 'ms', 'dr', 'prof', 'sr', 'jr', 'vs', 'etc',
    'eg', 'ie', 'fig', 'no', 'inc', 'ltd', 'corp', 'co', 'llc',
    'jan', 'feb', 'mar', 'apr', 'jun', 'jul', 'aug', 'sep',
    'oct', 'nov', 'dec', 'st', 'nd', 'rd', 'th', 'vol', 'vols',
    'pp', 'et', 'al', 'ps', 'pps'
}

VARIOUS_PHONETICS = {
    " etc.": " et cetera",
    " eg.": " for example",
    " Eg.": " for example",
    " e.g.": " for example",
    " E.g.": " for example",
    "e.g., ": "for example, ",
    " i.e.": " that is",
    " I.e.": " that is",
    " vs ": " versus ",
    " vs. ": " versus ",
    "Fig. ": "figure ",
    " et al.": " and others",
    " Et al.": " and others",
    " ./": " ",
    " / ": " slash ",
    " tbsp ": " tablespoon ",
    " tsp ": " teaspoon ",
    " ~": " approximately ",
    "% ": " percent ",
    " → ": " to ",
    " ← ": " from ",
    ":": ".",
    "loadavg": "load average",
    "load-avg": "load average",
    " dot py": " dot pee-why",
    " dot md": " dot em dee",
}

ACRONYM_PHONETICS = {
    # === INITIALISMS (pronounced letter by letter) ===
    "TV": "T V",
    "US": "U S",
    "UK": "U K",
    "EU": "E U",
    "BBC": "B B C",
    "CNN": "C N N",
    "DW": "D W",
    "MBDA": "M B D A",
    "DSEI": "D S E I",
    "APC": "A P C",
    "WH": "W H",
    
    # Computing
    # "AI": "A I",
    "ALU": "A L U",
    # "API": "A P I",
    "ASIC": "a-sic",
    "ACID": "acid",
    "ACL": "A C L",
    "ADB": "A D B",
    "ADC": "A D C",
    "ADO": "A D O",
    "ADSL": "A D S L",
    "AES": "A E S",
    "AGP": "A G P",
    "AMD": "A M D",
    "APT": "A P T",
    "AR": "A R",
    "ASLR": "A S L R",
    "ASP": "A S P",
    "ATM": "A T M",
    "ATX": "A T X",
    "AV": "A V",
    "AVI": "A V I",
    "AWS": "A W S",
    "BMP": "bitmap",
    "BPS": "B P S",
    # "CAD": "CAD",
    "CDMA": "C D M A",
    "CDN": "C D N",
    "CEO": "C E O",
    "CFO": "C F O",
    "CI": "C I",
    "CIA": "C I A",
    "CIO": "C I O",
    "CI/CD": "CI slash CD",
    "CMS": "C M S",
    # "CPU": "C P U",
    "CRM": "C R M",
    "CRT": "C R T",
    "CSS": "C S S",
    # "CSV": "C S V",
    "CTO": "C T O",
    "CVE": "C V E",
    "CVS": "C V S",
    "DAO": "D A O",
    "DARPA": "darpa",
    "DB": "D B",
    "DBA": "D B A",
    "DBMS": "D B M S",
    "DC": "D C",
    "DDoS": "dee-dos",
    "DDR": "D D R",
    "DE": "D E",
    "DFS": "D F S",
    "DHCP": "D H C P",
    "DHTML": "D H T M L",
    "DIP": "dip",
    "DIS": "D I S",
    "DMA": "D M A",
    "DNS": "D N S",
    "DOS": "doss",
    "DPI": "D P I",
    "DRAM": "dee-ram",
    "DSL": "D S L",
    "DSP": "D S P",
    "DVD": "D V D",
    "EAST": "E A S T",
    "EC2": "E C two",
    "ECC": "E C C",
    "ECDH": "E C D H",
    "ECDSA": "E C D S A",
    "EDID": "E D I D",
    "EEPROM": "eep-rom",
    "EIDE": "E I D E",
    "EISA": "E I S A",
    "ELF": "E L F",
    "EMI": "E M I",
    "EOF": "E O F",
    "EPROM": "E P rom",
    "ERP": "E R P",
    "ESD": "E S D",
    "ESXi": "E S ex-eye",
    "ETA": "E T A",
    "FAT": "fat",
    "FBI": "F B I",
    "FCC": "F C C",
    "FDDI": "F D D I",
    "FIFO": "fyefoh",
    "FM": "F M",
    "FPGA": "F P G A",
    "FTP": "F T P",
    "GB": "G B",
    "GDP": "G D P",
    "GIS": "G I S",
    "GLHF": "G L H F",
    # "GPU": "G P U",
    "GSM": "G S M",
    "GUI": "goo-ee",
    "HDMI": "H D M I",
    # "HTTP": "H T T P",
    "HTTPS": "aij tee-tee pee ess",
    "HTML": "H T M L",
    "Hz": "hertz",
    "IA": "I A",
    "IAAS": "I A A S",
    "IC": "I C",
    "ICANN": "eye-can",
    "ICMP": "I C M P",
    "IDE": "I D E",
    "IEEE": "eye triple-ee",
    "IIS": "I I S",
    "I/O": "I O",
    # "IP": "I P",
    "IPsec": "I P sec",
    "IR": "I R",
    "ISA": "I S A",
    "ISO": "eye-soh",
    "ISP": "I S P",
    "IT": "I T",
    "JIT": "J I T",
    "JVM": "J V M",
    "KB": "K B",
    "KDE": "K D E",
    "LAN": "lan",
    "LCD": "L C D",
    "LED": "L E D",
    "LLM": "L L M",
    "LOL": "L O L",
    "LPT": "L P T",
    # "MFA": "M F A",
    "MB": "M B",
    "MBR": "M B R",
    "MIDI": "midi",
    "MIME": "mime",
    "MIPS": "mips",
    "MITM": "man in the middle",
    "ML": "M L",
    "MMU": "M M U",
    "MPEG": "em-peg",
    "MS": "M S",
    "MSI": "M S I",
    "NAS": "nas",
    "NATO": "nato",
    "NAT": "nat",
    "NDA": "N D A",
    "NFC": "N F C",
    # "NFS": "N F S",
    "NIC": "nic",
    "NLP": "N L P",
    "NORAD": "norad",
    "npm": "N P M",
    "NSA": "N S A",
    "NTFS": "N T F S",
    "OAS": "O A S",
    "OEM": "O E M",
    "OK": "okay",
    "OS": "oh-ess",
    "OTA": "O T A",
    "OSS": "O S S",
    "P2P": "peer to peer",
    "PAN": "pan",
    "PAR": "P A R",
    "PCI": "PC I",
    "PCIe": "PC I express",
    "PCMCIA": "PC M C I A",
    "PDF": "PDF",
    "PDP": "P D P",
    "PERL": "perl",
    "PET": "P E T",
    "PGP": "P G P",
    "PHP": "P H P",
    "PII": "P I I",
    "PIN": "pin",
    "PIO": "P I O",
    "PnP": "plug and play",
    "POP": "P O P",
    "POS": "P O S",
    "POST": "post",
    "PPI": "P P I",
    "PPP": "P P P",
    "PPT": "P P T",
    "PS/2": "P S two",
    "PS/two": "P S two",
    "PSU": "P S U",
    "PTSD": "P T S D",
    "QLED": "Q-led",
    "QoS": "Q O S",
    "RADAR": "radar",
    "RAM": "ram",
    "RAID": "raid",
    "RAT": "rat",
    "RC": "R C",
    "RDBMS": "R D B M S",
    "RDS": "R D S",
    "ROM": "rom",
    "RPC": "R P C",
    "RR": "R R",
    "RTOS": "ar-tos",
    "RPM": "R P M",
    "RSA": "R S A",
    "RT": "R T",
    "RTE": "R T E",
    "SAN": "san",
    "SaaS": "sass",
    "SATA": "sata",
    "SCADA": "scada",
    "SDK": "S D K",
    "SDRAM": "ess dee-ram",
    "SEO": "seo",
    "SMB": "S M B",
    "SMPS": "S M P S",
    "SMTP": "S M T P",
    "SNAFU": "snafu",
    "SNMP": "S N M P",
    "SO": "S O",
    "SOAP": "soap",
    "SOC": "sock",
    "SOHO": "so-ho",
    "SOP": "S O P",
    "SQL": "sequel",
    "SRAM": "ess-ram",
    "sh": "S H",
    "SSID": "S S I D",
    "SSO": "S SO",
    "SSL": "S SL",
    "SSD": "solid state drive",
    "SST": "S S T",
    "STP": "ess tee pee",
    "SVG": "ess vee gee",
    "SWAT": "swat",
    # "TCP": "T C P",
    "TCP/IP": "T C P I P",
    "TDMA": "T D M A",
    "TFT": "T F T",
    "TLS": "T L S",
    "TNT": "T N T",
    "TPM": "T P M",
    "TTL": "T T L",
    "TTS": "T T S",
    "UDP": "U D P",
    "UI": "U I",
    "UART": "you-art",
    "UBS": "U B S",
    "UFO": "U F O",
    "UHD": "U H D",
    "UML": "U M L",
    "UNC": "U N C",
    "UNESCO": "unesco",
    "UNICEF": "unicef",
    "UPS": "U P S",
    "URL": "U R L",
    # "USB": "U S B",
    "USDA": "U S D A",
    "USMC": "U S M C",
    "USSR": "U S S R",
    "UTF": "U T F",
    "USS": "U S S",
    "VA": "V A",
    "VAT": "vat",
    "VGA": "V G A",
    "VHS": "V H S",
    "VLAN": "vee-lan",
    "VLANs": "vee-lans",
    "VPN": "V P N",
    "VR": "V R",
    "VRAM": "vee-ram",
    "WAN": "W A N",
    "WAP": "W A P",
    "WAV": "wave",
    "WDM": "W D M",
    "WEP": "W E P",
    "WHO": "W H O",
    "Wi-Fi": "wi-fi",
    "WIMP": "wimp",
    "WINE": "wine",
    "WLAN": "vee-lan",
    "WMI": "W M I",
    "WPA": "W P A",
    "XSS": "X S S",
    "XMPP": "ex em pee pee",
    "XOR": "exor",
    "Y2K": "year two K",
    "ZIP": "zip",
    "ZOMG": "zomg",
    "PostgreSQL": "Postgres Q L",
    "MongoDB": "Mongo D B",
    "REST": "rest",
    "OOM": "out of memory",
    "LLaVA": "lava",
    "base64": "base sixty four",
    "FLAC": "flac",
    "stderr": "standard error",
    "stdin": "standard in",
    "stdout": "standard out",
    "ffmpeg": "eff eff empeg",
    "IOPS": "eye ops",
    "x86_64": "ex eighty-six sixty-four",
    "IPv6": "eye pee vee six",
    "802.11": "eight oh two dot eleven",
    "CEST": "central european standard time",
    "DST": "daylight savings time",
    "USSR": "you-ess S R",
}