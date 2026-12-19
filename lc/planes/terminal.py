# Copyright (c) 2026 Mark Qvist - See LICENSE.md and README.md

import RNS

import re
import os
import sys
import time
import random
import queue
import tempfile
import threading
import subprocess

from typing import Optional, Dict, Any, List
from lc import charwidth
from lc.rendering import kgp
from lc.rendering.images import ImageEmitter
from lc.rendering.markdown import MarkdownFormatter, StreamingMarkdownRenderer
from lc.rendering.speech import StreamingSpeechPreprocessor, ABBREVS
from lc.rendering.util import GATE_DESCRIPTIONS, SPINNER_FRAMES, SYSTEM_ICON, THINKING_ICON, DONE_THINKING_ICON


class TTYRenderer:
    RESET      = "\033[0m"
    BOLD       = "\033[1m"
    DIM        = "\033[2m"
    ITALIC     = "\033[3m"
    UNDERLINE  = "\033[4m"

    RED        = "\033[31m"
    GREEN      = "\033[32m"
    YELLOW     = "\033[33m"
    BLUE       = "\033[34m"
    MAGENTA    = "\033[35m"
    CYAN       = "\033[36m"

    CLEAR_LINE = "\x1b[2K"
    MOVE_UP    = "\033[A"

    THINKING_ICON      = THINKING_ICON
    DONE_THINKING_ICON = DONE_THINKING_ICON
    SYSTEM_ICON        = SYSTEM_ICON

    FRAME_INTERVAL = 0.025

    def __init__(self, session, stream=None, show_reasoning: bool = True, stream_response: bool = False, render_markdown: bool = True):

        self.stream = stream or sys.stdout
        self.session = session
        self.mode = "tty" if sys.stdout.isatty() else "pipe"
        self.can_prompt = sys.stdin.isatty() and sys.stdout.isatty()
        self.show_reasoning   = session.config.display.get("show_reasoning", True)   and self.mode == "tty"
        self.stream_response  = session.config.display.get("stream_output", False)   and self.mode == "tty"
        self._render_markdown = session.config.display.get("render_markdown", False) and self.mode == "tty" and render_markdown
        self._tts             = session.config.display.get("tts", False)             and self.mode == "tty"
        self._stt             = session.config.display.get("stt", False)             and self.mode == "tty"
        self._autospeak       = False
        self._voice_gain      = 0.0

        # Printed character width policy for terminal rendering
        self._width_calibration = session.config.display.get("width_calibration", "auto")
        charwidth.configure(ambiguous_width=session.config.display.get("ambiguous_width", "narrow"))

        # Image output policy for the markdown renderers. Actual emission
        # is enabled by probe_display(), once per invocation, if the
        # terminal speaks the Kitty graphics protocol.
        self._image_mode = session.config.display.get("images", "auto")
        self._image_size_limit = session.config.display.get("image_size_limit", 8)

        if self._tts: self._init_speech()

        self._buffer = ""
        self._in_reasoning = False
        self._reasoning_content = ""
        self._spinner_shown = False
        self._last_response = None
        self._last_streamed = None
        self._last_frame = 0
        self._final = ""
        self._force_play = False
        self._speech_silenced = False
        self._audio_playing = False
        self._active_player = None
        self._speech_turn_cache = []
        self._speech_error = False

        self._md_formatter: Optional[MarkdownFormatter] = None
        self._md_streamer: Optional[StreamingMarkdownRenderer] = None

        self.output_trail = "" if self.session._is_interactive else "\n"
        
        if self._render_markdown:
            self._md_formatter = MarkdownFormatter(table_mode=session.config.display.get("table_mode", "full"))
            self._md_streamer = StreamingMarkdownRenderer(self._md_formatter, self.stream)
    
    def _is_tty(self) -> bool: return self.mode == "tty"
    
    def write_line(self, text: str = "") -> None: self.write(text, end="\n")
    
    def write(self, text: str, end: str = "") -> None:
        self.stream.write(text + end)
        self.stream.flush()
        
    def start_reasoning(self) -> None:
        if self.show_reasoning and not self._in_reasoning:
            self._in_reasoning = True
            self.clear_thinking()
            self.write(f"{self.DIM}{self.ITALIC}", end="")
    
    def end_reasoning(self) -> None:
        if self.show_reasoning and self._in_reasoning:
            self._in_reasoning = False
            self.write(f"{self.RESET}\n", end="")
            if not self.stream_response: self.write("\n", end="")
    
    # Display reasoning content if enabled.
    # Called after receiving a complete response with reasoning_content.
    # For streaming, use stream_reasoning_chunk() instead.
    def display_reasoning_content(self, content: str) -> None:
        if self.show_reasoning and not self.stream_response and content:
            self.start_reasoning()
            self.write(f"{content.lstrip().rstrip()}", end="")
            self.end_reasoning()
            self._reasoning_content = content
    
    # Stream a chunk of reasoning content.
    # Called repeatedly as reasoning chunks arrive.
    def stream_reasoning_chunk(self, chunk: str) -> None:
        if self.show_reasoning:
            if not self._in_reasoning: self.start_reasoning()
            self.write(chunk, end="")
            self._last_reasoning_char = chunk[-1] if chunk else None
            self._last_streamed = "reasoning"

    def cleanup(self) -> None:
        if self._tts:
            defer = True if self._audio_playing else False
            self._tts = False
            if defer: time.sleep(1.0)

    ####################
    # Command Handling #
    ####################

    def handle_command(self, command: str):
        RNS.log(f"Got command: {command}", RNS.LOG_DEBUG)
        if command.lower() == "help": self._print_help()

        elif command.lower().startswith("speech on"):
            self.enable_speech()
            if self._tts: print("Speech enabled\n")

        elif command.lower().startswith("speech off"):
            self.disable_speech()
            if not self._tts: print("Speech disabled\n")

        elif command.lower().startswith("speech"):
            if self._tts: print("Speech is enabled\n")
            else:         print("Speech is disabled\n")

        elif command.lower().startswith("autospeak on"):
            self._autospeak = True
            self._speech_silenced = False
            print("Autospeak enabled\n")

        elif command.lower().startswith("autospeak off"):
            self._autospeak = False
            print("Autospeak disabled\n")

        elif command.lower().startswith("autospeak"):
            if self._autospeak: print("Autospeak is enabled\n")
            else:               print("Autospeak is disabled\n")

        elif command.lower().startswith("gain"):
            comps = command.split(" ")
            if len(comps) < 2: print(f"Current gain: {round(self._voice_gain, 1)} dB")
            else:
                try: self._voice_gain = float(comps[1])
                except: print(f"Invalid gain \"{comps[1]}\" provided")
                print(f"Voice gain set to {round(self._voice_gain, 1)} dB")

        elif command.lower().startswith("silence"):
            if self._audio_playing and self._active_player:
                with self._speech_audio_queue.mutex: self._speech_audio_queue.queue.clear()
                # with self._speech_queue.mutex: self._speech_queue.queue.clear()
                self._speech_silenced = True
                self._active_player.stop()
                print("Stopped\n")

        elif command.lower().startswith("speak"):
            if not self._tts: print("Speech is not enabled\n")
            else:
                self._speech_silenced = False
                if self._speech_turn_cache:
                    for result in self._speech_turn_cache:
                        fmt = result.get("format", "opus")
                        seq = self._speech_seq
                        self._speech_seq += 1
                        path = os.path.join(self._speech_tempdir.name, f"{seq}.{fmt}")
                        with open(path, "wb") as f: f.write(result["audio"])
                        self._speech_audio_queue.put(path)

                elif self._last_response or self.session.conversation:
                    if not self._last_response:
                        last = self.session.conversation[-1]
                        if last.get("role", None) == "assistant" and last.get("content", None):
                            self._last_response = last["content"]

                    self.speech_enqueue(self._last_response.rstrip().lstrip())
                    self.speech_finalize()
                    self._force_play = True
                    print("Synthesizing speech\n")

                else: print("Nothing to speak\n")

        elif command.lower().startswith("drop"):
            self.handle_drop(command)

    def _print_help(self) -> None:
        self.write_line(f"{self.BOLD}Interactive Commands{self.RESET}")

        self.write_line(f"  {self.BOLD}/help{self.RESET}")
        self.write_line(f"    You're reading it")

        self.write_line(f"  {self.BOLD}drop [N]{self.RESET}")
        self.write_line(f"    Excise the last N messages from context")

        self.write_line(f"  {self.BOLD}speech on | off {self.RESET}")
        self.write_line(f"    Enable, disable, or query TTS output.")

        self.write_line(f"  {self.BOLD}speak{self.RESET}")
        self.write_line(f"    Speak the last response,")
        self.write_line(f"    replay if already synthesized")

        self.write_line(f"  {self.BOLD}silence{self.RESET}")
        self.write_line(f"    Stop the voices")

        self.write_line(f"  {self.BOLD}autospeak on | off {self.RESET}")
        self.write_line(f"    Auto-speak every response")

        self.write_line(f"  {self.BOLD}gain [dB]{self.RESET}")
        self.write_line(f"    Set or query voice gain in dB")

        self.write_line(f"")

    DROP_PREVIEW_BYTES = 64
    def handle_drop(self, command: str) -> None:
        if not self.can_prompt:
            print("Drop requires an interactive terminal for confirmation\n")
            return

        m = re.fullmatch(r"drop(?:\s+(\d+))?", command.strip().lower())
        if not m:
            print(f"Invalid drop command \"{command}\". Usage: /drop [N]\n")
            return

        n = int(m.group(1)) if m.group(1) else 1

        try: candidates = self.session.drop_messages(n, dry_run=True)
        except ValueError as e:
            print(f"{e}\n")
            return

        if not candidates:
            print("No messages to drop\n")
            return

        print(f"⚠ Drop {len(candidates)} message{'s' if len(candidates) != 1 else ''}?")
        for msg in candidates: print(f"  {self._drop_preview_line(msg)}")

        expanded = len(candidates) - n
        if expanded > 0:
            note = f"includes {expanded} coupled tool message{'s' if expanded != 1 else ''} to keep the conversation valid"
            print(f"  {self.DIM}└─ {note}{self.RESET}")

        try:
            response = input(f"Drop {len(candidates)} message{'s' if len(candidates) != 1 else ''}? [y/N] ").strip().lower()
            if response not in ('y', 'yes'):
                print("Aborted\n")
                return

        except (EOFError, KeyboardInterrupt):
            print()
            return

        dropped = self.session.drop_messages(n)
        total_size = sum(len(str(m.get("content", "")).encode("utf-8")) for m in dropped)
        print(f"✓ Dropped {len(dropped)} message{'s' if len(dropped) != 1 else ''} ({self._format_bytes(total_size)})\n")

    def _drop_preview_line(self, msg: Dict[str, Any]) -> str:
        role = msg.get("role", "unknown")
        content = msg.get("content", "")
        tool_calls = msg.get("tool_calls") or []

        tag = {"user": "You", "assistant": "lc", "tool": "Tool", "system": "System"}.get(role, role)
        size = len(str(content).encode("utf-8")) if content else 0
        size_str = self._format_bytes(size)

        if role == "assistant" and tool_calls:
            names = [tc.get("function", {}).get("name", "unknown") for tc in tool_calls]
            desc = f"tool call: {', '.join(names)}"
            if content: desc += f" — {self._preview_text(content)}"

        elif role == "tool":
            desc = f"\"{self._preview_text(content)}\""
            name = msg.get("name")
            if name: desc = f"{name}: {desc}"

        else: desc = f"\"{self._preview_text(content)}\"" if content else "(no content)"

        return f"{self.DIM}[{tag}]{self.RESET} {size_str} {desc}"

    def _preview_text(self, content: Any, limit: int = DROP_PREVIEW_BYTES) -> str:
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    if item.get("type") == "text": parts.append(str(item.get("text", "")))
                    else: parts.append(f"[{item.get('type')}]")
            text = " ".join(parts)
        else: text = str(content)

        text = " ".join(text.split())
        encoded = text.encode("utf-8")
        if len(encoded) > limit: return encoded[:limit].decode("utf-8", "replace") + "…"
        return text

    @staticmethod
    def _format_bytes(size: int) -> str:
        if size >= 1_000_000: return f"{size/1_000_000:.1f} MB"
        if size >= 1_000:     return f"{round(size/1_000)} KB"
        return f"{size} B"

    ##############################
    # Event receivers from agent #
    ##############################

    def event_gate_request(self, tool_name: str, tool_gate: int, arguments: Dict[str, any]) -> bool:
        if not self.can_prompt: return False

        args_display = []
        gate_desc = GATE_DESCRIPTIONS.get(tool_gate, f"level {tool_gate}")        
        for key, value in arguments.items():
            value_str = str(value)
            value_str = value_str.replace('\n', '\\n')
            args_display.append(f"  {key}: {value_str}")

        args_str = '\n'.join(args_display) if args_display else "  (no arguments)"

        print(f"\n⚠ Gate level {tool_gate} ({gate_desc})")
        print(f"Tool: {tool_name}")
        print(f"Arguments:\n{args_str}")

        try:
            response = input("Allow? [y/N] ").strip().lower()
            return response in ('y', 'yes')

        except (EOFError, KeyboardInterrupt):
            print()
            return False

    def event_interrupt_retention(self, interrupted) -> bool:
        if not self.can_prompt: return False
        self._cleanup_interrupted_display()

        content_len   = len(interrupted.content or "")
        reasoning_len = len(interrupted.reasoning_content or "")
        tool_calls    = interrupted.tool_calls or []

        summary_parts = []
        if content_len:   summary_parts.append(f"{content_len} characters of output")
        if reasoning_len: summary_parts.append(f"{reasoning_len} characters of reasoning")
        if tool_calls:    summary_parts.append("a tool call in progress")
        summary = ", ".join(summary_parts) if summary_parts else "no generated output yet"

        try:
            response = input("⚠ Interrupted. Retain in-progress output? [y/N] ").strip().lower()
            return response in ('y', 'yes')

        except (EOFError, KeyboardInterrupt):
            print()
            return False

    def event_interrupted_retained(self, tool_calls_dropped: bool = False) -> None:
        if not self._is_tty(): return
        note = "Partial response retained"
        # if tool_calls_dropped: note += " (in-progress tool call not retained)"
        self.write(f"{self.DIM}⚙ {note}{self.RESET}", end="")

    def event_tool_call(self, tool_name: str, arguments: dict) -> None:
        if not self._is_tty(): return
        if not self.stream_response: self.clear_thinking()
        self._guard_preparing()
        self._guard_reasoning()
        self._guard_content()

        truncate_for = ["Filesystem.write", "Filesystem.edit", "Filesystem.edit_lines"]
        self.write(f"{self.CYAN}▶ {tool_name}{self.RESET}", end="")
        if arguments:
            for key, value in arguments.items():
                display_value = str(value)
                if tool_name in truncate_for: display_value = self._compact_multiline(display_value)
                self.write(f" {self.DIM}{key}:{self.RESET} {display_value}", end="")

        self.write("")
    
    def event_tool_result(self, result: str, modality: str = "text") -> None:
        if not self._is_tty(): return
        self._guard_reasoning()
        self._guard_content()

        is_error = result.startswith("Error:") or result.startswith("[Invalid") or result.startswith("[Could not")

        if self.session.config.display.get("token_stats", True):
            estimate = int(len(result)/3.75) if modality == "text" else 2000
            ts = f" {self.DIM}~{self._format_token_count(estimate)}:"
        else: ts = ":"
        
        # Handle non-text modalities with placeholder
        if modality != "text":
            if is_error: self.write(f"\n{self.RED}✗ Result{ts}{self.RESET} {result}\n")
            else:        self.write(f"\n{self.GREEN}✓ Result{ts}{self.RESET} ({modality} data)\n")
            return

        else:
            display = self._compact_multiline(result)
            if is_error: self.write(f"\n{self.RED}✗ Result{ts}{self.RESET} {display}{self.RESET}\n\n")
            else:        self.write(f"\n{self.GREEN}✓ Result{ts}{self.RESET} {display}{self.RESET}\n\n")
    
    def event_error(self, message: str) -> None:
        if not self._is_tty(): return
        self._guard_reasoning()
        self.write(f"\n{self.RED}✗ Error: {message}{self.RESET}\n")

    def event_connecting(self) -> None:
        self._speech_turn_cache = []
        self._force_play = False
        self._speech_silenced = False
        if not self._is_tty(): return
        self._guard_reasoning()
        self._spinner_shown = True
        self.write(f"\r{self.SYSTEM_ICON} {self.THINKING_ICON} Processing request...", end="")

    def event_connected(self) -> None:
        if not self._is_tty(): return
        self._guard_reasoning()
        self._spinner_shown = True
        self.write(f"\r{self.SYSTEM_ICON} {self.THINKING_ICON} Processing prompt...", end="")

    def event_context_shifted(self, shift_msg="") -> None:
        if not self._is_tty(): return
        self.write(f"{self.CYAN}{shift_msg}{self.RESET}\n\n")

    def event_prepare_tool(self) -> None:
        if not self._is_tty(): return
        self._guard_reasoning()
        self._guard_content()
        spinner = random.choice(SPINNER_FRAMES)
        self._spinner_shown = True
        if time.time() > self._last_frame + self.FRAME_INTERVAL:
            self._last_streamed = "preparing"
            self.write(f"\r{self.SYSTEM_ICON} {self.THINKING_ICON} Preparing tool... {spinner} ", end="")
            self._last_frame = time.time()

    def event_thinking(self, delta) -> None:
        if not self._is_tty(): return
        spinner = random.choice(SPINNER_FRAMES)
        if self.stream_response:
            if self.show_reasoning:
                self.stream_reasoning_chunk(delta)
                self._spinner_shown = False
            else:
                self._spinner_shown = True
                if time.time() > self._last_frame + self.FRAME_INTERVAL:
                    self.write(f"\r{self.SYSTEM_ICON} {self.THINKING_ICON} Thinking... {spinner} ", end="")
                    self._last_frame = time.time()
                    self._in_reasoning = True
        else:
            self._spinner_shown = True
            if time.time() > self._last_frame + self.FRAME_INTERVAL:
                if self.show_reasoning: self.write(f"\r{self.SYSTEM_ICON} {self.THINKING_ICON} Thinking... {spinner} ", end="")
                else:                   self.write(f"\r{self.SYSTEM_ICON} {self.THINKING_ICON} Thinking... {spinner} ", end="")
                self._last_frame = time.time()

    def event_stream_chunk(self, chunk: str) -> None:
        if self._spinner_shown: self.clear_thinking()
        self._guard_reasoning()
        
        if self._render_markdown and self._md_streamer: self._md_streamer.ingest(chunk)
        else:                                           self.write(chunk, end="")

        if self._tts: self.speech_enqueue(chunk)
        
        self._last_streamed = "content"
    
    def event_response(self, content: str, reasoning_content: Optional[str] = None) -> None:
        output_trail = self.output_trail
        if self._is_tty():
            if reasoning_content and self.show_reasoning: self.display_reasoning_content(reasoning_content)
            
            if content and not self.stream_response:
                self.clear_thinking()
                
                if self._render_markdown and self._md_formatter:
                    formatted = self._md_formatter.format_block(content).rstrip().lstrip()
                    self.write(f"{formatted}", end=output_trail)
                
                else: self.write(f"{content.rstrip().lstrip()}", end=output_trail)

                if self._tts:
                    self.speech_enqueue(content.rstrip().lstrip())
                    self.speech_finalize()

        # Pipe mode: Final, raw output only
        else:
            if content:
                self._final = self._stdout_sanitize(content).rstrip()
                self.write(self._final, end="\n")

    def event_finalize_stream(self) -> None:
        if self._render_markdown and self._md_streamer:
            self._md_streamer.finalize()
            self._md_streamer.reset()

        if self._tts: self.speech_finalize()

    ###################
    # Speech Handling #
    ###################

    SPEECH_BLOCK_MAX_CHARS = 375
    SPEECH_BLOCK_MIN_CHARS = 250

    @property
    def transcription_enabled(self) -> bool:
        return self._stt

    @property
    def speech_enabled(self) -> bool:
        return self._tts

    def disable_speech(self) -> None:
        self._tts = False
    
    def enable_speech(self) -> None:
        if not self._tts: self._init_speech()

    def _validate_speech_config(self) -> None:
        if self._tts:
            model_cfg = self.session.get_model_config()
            speech_url = model_cfg.get("speech_url")
            speech_model = model_cfg.get("speech_model")
            self._autospeak = model_cfg.get("autospeak", True)
            self._voice_gain = model_cfg.get("voice_gain", 0.0)
            if not speech_url or not speech_model:
                RNS.log("TTS enabled but speech_url or speech_model not configured, disabling TTS", RNS.LOG_WARNING)
                print("TTS enabled but speech_url or speech_model not configured, disabling TTS\n")
                self._tts = False

        if self._tts:
            if self.session.config.display.get("player_backend", "lxst") == "lxst":
                try: import LXST
                except Exception as e:
                    RNS.log("TTS enabled but the LXST module is not installed, disabling TTS", RNS.LOG_WARNING)
                    print("TTS enabled but the LXST module is not installed, disabling TTS\nYou can install LXST with: pip install lxst\n")

    def _init_speech(self) -> None:
        self._tts = True
        self._validate_speech_config()
        if self._tts:
            self._speech_buffer = ""
            self._speech_backend_warmed = False
            self._speech_queue = queue.Queue()
            self._speech_audio_queue = queue.Queue()
            self._speech_dispatch_lock = threading.Lock()
            self._speech_tempdir = tempfile.TemporaryDirectory(prefix="lc_speech_")
            self._speech_backend = None
            self._speech_seq = 0
            self._speech_synth_active = threading.Event()
            self._speech_preprocessor = StreamingSpeechPreprocessor()
            self._speech_synth_thread = threading.Thread(target=self._speech_synth_loop, daemon=True)
            self._speech_play_thread = threading.Thread(target=self._speech_play_loop, daemon=True)
            self._speech_synth_thread.start()
            self._speech_play_thread.start()

    def speech_enqueue(self, chunk: str) -> None:
        if not self._tts: return
        
        clean = self._speech_preprocessor.feed(chunk)
        if clean:
            if self._speech_buffer and not self._speech_buffer[-1].isspace():
                self._speech_buffer += "\n\n"
            self._speech_buffer += clean

        # Just buffer while generating
        if not self._speech_dispatch_lock.locked() and self._speech_chunk_ready():
            block, self._speech_buffer = self._get_speech_block(self._speech_buffer)
            if block: self._speech_queue.put(block)

    def _speech_chunk_ready(self):
        buflen = len(self._speech_buffer)
        if buflen < self.SPEECH_BLOCK_MIN_CHARS: return False
        else:
            if self._is_sentence_complete(self._speech_buffer): return True
            elif buflen >= self.SPEECH_BLOCK_MAX_CHARS:         return True
            else:                                               return False

    def _get_speech_blocks(self, text: str) -> list[str]:
        return self._split_speech_into_blocks(text, self.SPEECH_BLOCK_MAX_CHARS)

    def _get_speech_block(self, text: str) -> tuple[str, str]:
        blocks = self._split_speech_into_blocks(text, self.SPEECH_BLOCK_MAX_CHARS)
        if not blocks: return None, text
        first = blocks[0]
        idx = text.find(first)
        if idx != -1: remainder = text[idx + len(first):].lstrip()
        else:         remainder = text[len(first):].lstrip()
        return first, remainder

    def _is_sentence_complete(self, text: str) -> bool:
        if text.endswith("\n"): return True 
        text = text.strip()
        if not text: return True
        return text[-1] in ".!?:"

    @staticmethod
    def _find_split_points(text: str) -> list[int]:
        """Return sorted list of indices where it's safe to split text."""
        points = []
        i = 0
        while i < len(text):
            if text[i] == '\n':
                j = i
                while j < len(text) and text[j] == '\n': j += 1
                if j - i >= 2:
                    points.append(j)
                    i = j
                    continue
                i += 1
                continue

            if text[i] in '.!?':
                # Skip ellipsis
                if text[i] == '.' and i + 1 < len(text) and text[i + 1] == '.':
                    i += 1
                    continue

                # Period between digits (decimals, version numbers)
                if text[i] == '.' and i > 0 and text[i - 1].isdigit():
                    k = i + 1
                    if k < len(text) and text[k].isdigit():
                        i += 1
                        continue

                # Abbreviation
                if text[i] == '.':
                    k = i - 1
                    while k >= 0 and text[k].isalpha(): k -= 1
                    word = text[k + 1:i].lower()
                    if word in ABBREVS:
                        i += 1
                        continue

                # Next non-space is lowercase → not a sentence end
                k = i + 1
                while k < len(text) and text[k].isspace():
                    k += 1
                if k < len(text) and text[k].islower():
                    i += 1
                    continue

                # Valid boundary. Consume this terminator and any following !?
                k = i + 1
                while k < len(text) and text[k] in '!?':   k += 1
                while k < len(text) and text[k].isspace(): k += 1
                points.append(k)
                i = k
                continue

            i += 1

        points = sorted(set(p for p in points if p > 0))
        return points

    @staticmethod
    def _split_oversized(text: str, max_chunk: int) -> list[str]:
        """Split text that exceeds max_chunk on clause then word boundaries."""
        chunks = []
        start = 0
        while start < len(text):
            remaining = len(text) - start
            if remaining <= max_chunk:
                chunk = text[start:].strip()
                if chunk: chunks.append(chunk)
                break

            # Prefer splitting at the last comma/semicolon before max_chunk
            end = start + max_chunk
            best = -1
            for i in range(start, end):
                if text[i] in ',;': best = i + 1

            if best == -1 or best == start:
                # Fall back to last space before max_chunk
                for i in range(end - 1, start, -1):
                    if text[i].isspace():
                        best = i
                        break
                if best == -1 or best == start:
                    best = end  # hard split

            chunk = text[start:best].strip()
            if chunk: chunks.append(chunk)
            start = best

        return [c for c in chunks if c]

    @staticmethod
    def _split_speech_into_blocks(text: str, max_chunk_size: int) -> list[str]:
        text = text.strip()
        if not text:
            return []
        if len(text) <= max_chunk_size:
            return [text]

        points = [0] + TTYRenderer._find_split_points(text) + [len(text)]
        points = sorted(set(p for p in points if 0 <= p <= len(text)))

        chunks = []
        start = 0
        idx = 1

        while idx < len(points):
            # Find the furthest split point we can reach from start
            farthest = idx
            while farthest < len(points) and points[farthest] - start <= max_chunk_size: farthest += 1
            farthest -= 1  # back up to last valid

            if farthest < idx:
                # No valid split point reachable; force split the next segment
                end = points[idx]
                segment = text[start:end].strip()
                if segment: chunks.extend(TTYRenderer._split_oversized(segment, max_chunk_size))
                start = end
                idx += 1
            else:
                segment = text[start:points[farthest]].strip()
                if segment: chunks.append(segment)
                start = points[farthest]
                idx = farthest + 1

        trailing = text[start:].strip()
        if trailing:
            if len(trailing) <= max_chunk_size: chunks.append(trailing)
            else:                               chunks.extend(TTYRenderer._split_oversized(trailing, max_chunk_size))

        if len(chunks) > 1: RNS.log(f"Split input into {len(chunks)} chunks", RNS.LOG_DEBUG)
        return [c for c in chunks if c]

    def speech_finalize(self) -> None:
        if not self._tts: return
        clean = self._speech_preprocessor.finalize()
        if clean:
            if self._speech_buffer and not self._speech_buffer[-1].isspace():
                self._speech_buffer += "\n\n"
            self._speech_buffer += clean
        if self._speech_buffer.strip():
            for block in self._get_speech_blocks(self._speech_buffer):
                self._speech_queue.put(block)
            self._speech_buffer = ""

    def speak_text(self, text: str) -> bool:
        if not self._tts:
            self.enable_speech()
            if not self._tts: return False
        
        self._speech_silenced = False
        self._force_play = True
        self._speech_turn_cache = []
        self._speech_error = False
        
        self.speech_enqueue(text)
        self.speech_finalize()
        
        if self._is_tty(): self.write(f"{self.SYSTEM_ICON} {self.THINKING_ICON} Synthesizing speech...", end="")
        
        stable_count = 0
        while stable_count < 5:
            if (self._speech_queue.empty() and not self._speech_synth_active.is_set() and
                self._speech_audio_queue.empty() and not self._audio_playing):
                stable_count += 1
            else: stable_count = 0
            time.sleep(0.05)
        
        if self._is_tty(): self.write(f"\r{self.CLEAR_LINE}{self.SYSTEM_ICON} {self.DONE_THINKING_ICON} Done\n")
        return not self._speech_error

    def speech_dispatch(self, block: str, warmup: bool = False) -> None:
        if not self._tts: return
        with self._speech_dispatch_lock:
            backend = self._get_speech_backend()
            try:
                result = backend.synthesize_speech(block)
                if result.get("success"):
                    if warmup: RNS.log(f"Warming up speech synthesis backend...", RNS.LOG_DEBUG)
                    else:
                        fmt = result.get("format", "opus")
                        seq = self._speech_seq
                        self._speech_seq += 1
                        path = os.path.join(self._speech_tempdir.name, f"{seq}.{fmt}")
                        with open(path, "wb") as f: f.write(result["audio"])
                        self._speech_turn_cache.append(result)
                        if (self._autospeak or self._force_play) and not self._speech_silenced:
                            self._speech_audio_queue.put(path)
                
                else:
                    RNS.log(f"Speech synthesis failed: {result.get('error')}", RNS.LOG_ERROR)
                    self._speech_error = True
            except Exception as e:
                RNS.log(f"Speech dispatch error: {e}", RNS.LOG_ERROR)
                self._speech_error = True

    def _get_speech_backend(self):
        if self._speech_backend is None: self._speech_backend = self.session._create_model_backend()
        return self._speech_backend

    def _speech_synth_loop(self) -> None:
        while self._tts:
            block = self._speech_queue.get()
            self._speech_synth_active.set()
            try: self.speech_dispatch(block)
            except Exception as e:
                RNS.log(f"Speech synthesis thread error: {e}", RNS.LOG_ERROR)
                self._speech_error = True
            self._speech_synth_active.clear()

    def _speech_play_loop(self) -> None:
        while self._tts:
            path = self._speech_audio_queue.get()
            try: self._play_audio(path)
            except Exception as e:
                RNS.log(f"Audio playback error: {e}", RNS.LOG_ERROR)
                self._speech_error = True
            finally:
                try: os.unlink(path)
                except Exception as e: RNS.log(f"Could not remove temporary audio file at {path}: {e}", RNS.LOG_ERROR)

    def _play_audio(self, path: str) -> None:
        backend = self.session.config.display.get("player_backend", "lxst")
        if backend == "lxst":
            try: from LXST.Primitives.Players import FilePlayer
            except Exception as e:
                RNS.log(f"Could not load LXST module for audio playback: {e}", RNS.LOG_ERROR)
                RNS.log(f"You can install it with \"pip install lxst\"", RNS.LOG_ERROR)

            try:
                self._audio_playing = True
                player = FilePlayer(path, gain=self._voice_gain)
                self._active_player = player
                player.release_on_finish = True; player.start()
                while player.running:
                    time.sleep(0.1)
                    if not self._tts: player.stop()

            except Exception as e: RNS.log(f"LXST playback failed: {e}", RNS.LOG_ERROR)
            finally:
                self._audio_playing = False
                self._active_player = None

        elif backend == "mplayer":
            try:
                self._audio_playing = True
                subprocess.run(["mplayer", "-quiet", "-nolirc", "-really-quiet", path],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            except (subprocess.CalledProcessError, FileNotFoundError) as e:
                RNS.log(f"mplayer playback failed: {e}", RNS.LOG_ERROR)
            finally: self._audio_playing = False

        else: RNS.log(f"Unknown audio backend \"{backend}\", cannot play audio", RNS.LOG_ERROR)

    ##################
    # Output Helpers #
    ##################

    def calibrate_widths(self) -> None:
        # Ground-truth calibration of printed character widths on the
        # connected terminal. Only runs on an interactive TTY with the
        # feature enabled; on failure or timeout, statically computed
        # widths remain in effect.
        if self._width_calibration != "auto": return
        if not self._is_tty() or not self.can_prompt: return

        try:
            results, unconsumed = charwidth.calibrate(charwidth.DEFAULT_CALIBRATION_SEEDS, sys.stdin, sys.stdout)
            charwidth.apply_calibration(results)
            RNS.log(f"Calibrated printed widths for {len(results)} sequences", RNS.LOG_DEBUG)
            if unconsumed: RNS.log(f"{len(unconsumed)} unconsumed bytes after width calibration", RNS.LOG_DEBUG)

        except Exception as e:
            RNS.log(f"Width calibration failed: {e}", RNS.LOG_WARNING)

    def probe_display(self) -> None:
        if not self._is_tty() or not self._render_markdown: return
        if self._image_mode == "off" or self._md_formatter is None: return

        try:
            supported = kgp.probe()
            if self._image_mode == "on": supported = True

            if supported:
                self._md_formatter.image_emitter = ImageEmitter(working_dir=self.session.working_dir,
                                                                source_limit_mb=self._image_size_limit)
                RNS.log("Kitty graphics protocol supported, image output enabled", RNS.LOG_DEBUG)

        except Exception as e:
            RNS.log(f"Display capability probe failed: {e}", RNS.LOG_WARNING)

    def clear_thinking(self) -> None:
        if not self._is_tty():
            self._spinner_shown = False
            return

        if self._spinner_shown:
            self.write(self.CLEAR_LINE, end="\r")
            self._spinner_shown = False
    
    def format_markdown(self, text: str) -> str:
        if self._render_markdown and self._md_formatter: return self._md_formatter.format_block(text)
        return text

    @staticmethod
    def _format_token_count(count: int) -> str:
        if count >= 1_000_000: return f"{count/1_000_000:.1f}M"
        if count >= 1_000:     return f"{round(count/1_000)}K"
        return str(count)

    @staticmethod
    def _token_stats_line(session, formatting=True, add=0, fixed=None, estimated=False) -> str:
        tokens = session.input_tokens if not fixed else fixed
        limit = session._context_limit()
        pct = round((session.input_tokens+add) * 100 / limit) if limit > 0 else 0
        td = TTYRenderer.DIM if formatting else ""
        tr = TTYRenderer.DIM if formatting else ""
        te = "~" if estimated else ""
        return f"{td}{te}{TTYRenderer._format_token_count(tokens)}/{TTYRenderer._format_token_count(limit)}, {pct}%{tr}"

    def _cleanup_interrupted_display(self) -> None:
        if not self._is_tty(): return

        if self._spinner_shown: self.clear_thinking()
        if self._last_streamed == "preparing": self._guard_preparing()
        if self._in_reasoning:
            # Ends the reasoning block and resets formatting
            self._guard_reasoning()
        if self._md_streamer: self._md_streamer.clear_pause_spinner()
        if self._last_streamed == "content":
            # Terminate the partial content line
            self.write("\n", end="")
        self._last_streamed = None
        if self._md_streamer: self._md_streamer.reset()

    def _guard_reasoning(self):
        if self.show_reasoning and self._in_reasoning:
            self.end_reasoning()
            if hasattr(self, "_last_reasoning_char"):
                if self._last_reasoning_char != "\n": self.write("\n", end="")

        if self.show_reasoning == False and self._in_reasoning:
            self._in_reasoning = False
            self.write(f"{self.RESET}\r{self.CLEAR_LINE}", end="")

    def _guard_content(self):
        if self._last_streamed == "content":
            if self._render_markdown and self._md_streamer:
                if len(self._md_streamer.line_buffer) > 0: self._md_streamer.ingest("\n")
                if self._md_streamer.consecutive_newlines == 0: self._md_streamer.ingest("\n")
            else: self.write("\n", end="\n")
            self._last_streamed = None
            if self._tts: self.speech_finalize()

    def _guard_preparing(self):
        if self._last_streamed == "preparing":
            self.write(self.CLEAR_LINE, end="\r")
            self._last_streamed = None
    
    ANSI_PATTERN = re.compile(r'\x1b\[[0-9;]*m')
    def _stdout_sanitize(self, text: str) -> str:
        strip_ansi = False
        if strip_ansi: return self.ANSI_PATTERN.sub('', text)
        else:          return text

    def _compact_multiline(self, text, limit=384):
        display = text
        if len(display) > limit: display = f"{display[:limit-1]}…"
        lsep = f"{self.DIM}\\{self.RESET}"
        display = f"{lsep}".join(display.rstrip().splitlines())
        return display
