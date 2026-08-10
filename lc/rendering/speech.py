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
    - Version number / domain dot-spelling for TTS
    """

    def __init__(self):
        self._raw = ""
        self._state = "TEXT"
        self._paragraph = []
        self._code_placeholder_emitted = False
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
                if matched_text == matched_text.upper():
                    return repl
                elif matched_text == matched_text.lower():
                    return repl.lower()
                else:
                    return repl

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
                emitted.append("(see code block)")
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
        code = code.replace("-", " minus ")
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
        code = code.replace("", '')
        code = code.replace("", '')
        return code

    @staticmethod
    def _process_text_line(line: str) -> str:
        text = line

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

        # Dashes and ellipsis
        text = text.replace(" — ", ", ")
        text = text.replace("—", ", ")
        text = text.replace("–", " ")
        text = text.replace("…", ", ")
        text = text.replace('->', ' to ')
        text = text.replace('<-', ' from ')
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
    " tbsp ": " tablespoon ",
    " tsp ": " teaspoon "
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
    
    # Computing/AI acronyms - mostly initialisms
    "AI": "A I",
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
    "SSD": "S SD",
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
    # "WWW": "dubble-you, dubble-you dubble-you",
    "XSS": "X S S",
    # "XML": "ex em el",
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
    # "JSON": "jay-son",
}