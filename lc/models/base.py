# Copyright (c) 2026 Mark Qvist - See LICENSE.md and README.md

"""Base model backend for lc."""

import json
from typing import List, Dict, Any, Optional, Iterator


class InterruptedGeneration(KeyboardInterrupt):
    def __init__(self, content: str = "", reasoning_content: str = "", tool_calls: Optional[List[Dict[str, Any]]] = None):
        super().__init__("Generation interrupted by operator")
        self.content = content
        self.reasoning_content = reasoning_content
        self.tool_calls = tool_calls or []


class ModelBackend:
    """Abstract base for model backends."""
    
    def complete(self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """
        Send completion request to model.
        
        Args:
            messages: Conversation history
            tools: Available tools (if any)
        
        Returns:
            Response dict with 'message' key
        """
        raise NotImplementedError
    
    def complete_stream(self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None) -> Iterator[str]:
        """Stream completion tokens (future implementation)."""
        raise NotImplementedError

    def synthesize_speech(self, text: str) -> Dict[str, Any]:
        """
        Synthesize speech from text.

        Args:
            text: Text to synthesize.

        Returns:
            Response dict with keys:
                - success (bool)
                - audio (bytes|None)
                - format (str|None)
                - error (str|None)
        """
        raise NotImplementedError

    def transcribe_speech(self, audio_path: str) -> Dict[str, Any]:
        """
        Transcribe speech from audio file.

        Args:
            audio_path: Path to audio file.

        Returns:
            Response dict with keys:
                - success (bool)
                - text (str|None)
                - error (str|None)
        """
        raise NotImplementedError
