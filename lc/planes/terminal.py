# Copyright (c) 2026 Mark Qvist - See LICENSE.md and README.md

import RNS

import sys
import re
import time
import random
from typing import Optional

from lc.rendering.markdown import MarkdownFormatter, StreamingMarkdownRenderer
from lc.rendering.util import GATE_DESCRIPTIONS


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

    THINKING_ICON      = "⧖"
    DONE_THINKING_ICON = "⧗"
    SYSTEM_ICON        = "⚙"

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
        
        self._buffer = ""
        self._in_reasoning = False
        self._reasoning_content = ""
        self._spinner_shown = False
        self._last_streamed = None
        self._last_frame = 0
        self._final = ""

        self._md_formatter: Optional[MarkdownFormatter] = None
        self._md_streamer: Optional[StreamingMarkdownRenderer] = None

        self.output_trail = "" if self.session._is_interactive else "\n"
        
        if self._render_markdown:
            self._md_formatter = MarkdownFormatter()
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
            self._last_streamed = "reasoning"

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

    def event_tool_call(self, tool_name: str, arguments: dict) -> None:
        if not self._is_tty(): return
        if not self.stream_response: self.clear_thinking()
        self._guard_preparing()
        self._guard_reasoning()
        self._guard_content()

        truncate_for = ["Filesystem.write", "Filesystem.edit"]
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
        
        # Handle non-text modalities with placeholder
        if modality != "text":
            if is_error: self.write(f"\n{self.RED}✗ Result:{self.RESET} {result}\n")
            else:        self.write(f"\n{self.GREEN}✓ Result:{self.RESET} ({modality} data)\n")
            return

        else:
            display = self._compact_multiline(result)
            if is_error: self.write(f"\n{self.RED}✗ Result:{self.RESET} {display}{self.RESET}\n\n")
            else:        self.write(f"\n{self.GREEN}✓ Result:{self.RESET} {display}{self.RESET}\n\n")
    
    def event_error(self, message: str) -> None:
        if not self._is_tty(): return
        self._guard_reasoning()
        self.write(f"\n{self.RED}✗ Error: {message}{self.RESET}\n")

    def event_connecting(self) -> None:
        if not self._is_tty(): return
        self._guard_reasoning()
        self._spinner_shown = True
        self.write(f"\r{self.SYSTEM_ICON} {self.THINKING_ICON} Processing request...", end="")

    def event_connected(self) -> None:
        if not self._is_tty(): return
        self._guard_reasoning()
        self._spinner_shown = True
        self.write(f"\r{self.SYSTEM_ICON} {self.THINKING_ICON} Processing prompt...", end="")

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

                if self._tts:
                    self.speech_enqueue(content.rstrip().lstrip())
                    self.speech_finalize()
                
                if self._render_markdown and self._md_formatter:
                    formatted = self._md_formatter.format_block(content).rstrip().lstrip()
                    self.write(f"{formatted}", end=output_trail)
                
                else: self.write(f"{content.rstrip().lstrip()}", end=output_trail)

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

    SPEECH_MAX_INFLIGHT = 2
    SPEECH_QUEUE_TRIGGER_CHARACTERS = 375
    SPEECH_QUEUE_TRIGGER_SENTENCES  = 2
    SPEECH_QUEUE_TRIGGER_PARAGRAPHS = 1
    def speech_enqueue(self, chunk) -> None:
        # TODO: Implement
        # Receive an arbitrarily sized response chunk for
        # enqueuing into the pending speech queue.
        #
        # Hand to pre-processing function to strip sections
        # such as code & math blocks, tables, diagrams, and
        # replace with a speech-appropriate placeholder such as
        # "see this code" or "have a look at this table". Also
        # naturalize inline math to STT-appropriate text, strip
        # markdown headers, et cetera.
        #
        # Continously track the height of the speech queue
        # in terms of both characters, sentences and paragraphs.
        # If any of these thresholds are reached, we must
        # dispatch to the TTS model, to ensure continous speech
        # streaming with relatively low latency (the user should
        # not have to wait for a complete response for the speech
        # to start). We must of course pre-process and remove
        # irrelevant content *before* counting - large code blocks
        # and other "unspeakable" content should not count towards
        # the trigger limits.
        pass

    def speech_preprocess(self, block) -> None:
        # TODO: Implement
        # All LLM output -> speech-naturalized text happens
        # in this method.
        pass

    def speech_finalize(self) -> None:
        # TODO: Implement
        # Ensure finalization of queued speech chunks.
        pass

    def speech_dispatch(self, block) -> None:
        # TODO: Implement
        # After buffering, chunking and pre-processing, the
        # queued speech fragments are finally dispatched to
        # the speech generation model in this method. We keep
        # track of in-flight requests, and hold on dispatching
        # more until currently in-flight < SPEECH_MAX_INFLIGHT.
        # Once generated audio fragments are returned, we
        # enqueue playback to a FIFO playback queue. For now,
        # we can simply shell out to `aplay`, with a native
        # player backend being added later. We should use a
        # TemporaryDirectory to store intermediate/queued audio
        # fragments, so that they are cleaned up on exit, but
        # cached while the session is active.
        pass

    ##################
    # Output Helpers #
    ##################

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

    def _guard_reasoning(self):
        if self.show_reasoning and self._in_reasoning:
            self.end_reasoning()
            self.write("\n", end="")

        if self.show_reasoning == False and self._in_reasoning:
            self._in_reasoning = False
            self.write(f"{self.RESET}\r{self.CLEAR_LINE}", end="")

    def _guard_content(self):
        if self._last_streamed == "content":
            self.write("\n", end="\n")
            self._last_streamed = None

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


SPINNER_FRAMES = ['□□□□□□□□', '■□□□□□□□', '□■□□□□□□', '□□■□□□□□', '□□□■□□□□', '□□□□■□□□', '□□□□□■□□', '□□□□□□■□',
                  '□□□□□□□■', '□□□□■■□□', '□□□□□■■□', '■□■□□□□□', '□■□■□□□□', '□□■□■□□□', '□□□■□■□□', '□□□□■□■□',
                  '□□□□□■□■', '■□□■□□■□', '□■□□■□□■', '□□□□■■□■', '□■□■□□□□', '□■■□■□□□', '□□■□■■□□', '□□□■■□■□',
                  '□□□□■□■■', '■□■□■□■□', '□■□■□■□■', '■■■□■□□□', '□□■□■□■□', '□□□■□■□■', '□■■□■□□□', '□■□■□■□□',
                  '□□■□□■■□', '□□□■□■□■', '■□■■□■□□', '□■□□□□■□', '□□■■□■□■', '■□■□■□■□', '□■□■■□□■']
