# Copyright (c) 2026 Mark Qvist - See LICENSE.md and README.md

import re
import RNS
import json
from typing import List, Dict, Any, Optional, Iterator, Callable, TYPE_CHECKING

from lc.config import Config
from lc.toolkit import Context
from lc.quirks import get_quirk_registry
from lc.models.base import InterruptedGeneration

if TYPE_CHECKING: from lc.session import Session


class Agent:
    
    def __init__(self, session: "Session", model_backend, toolkits: Dict[str, Any], gate_level: Optional[int] = None):
        self.session          = session
        self.model            = model_backend
        self.toolkits         = toolkits
        self.gate_level       = gate_level
        self.quirks           = get_quirk_registry(session.config)
        self.enabled_quirks   = model_backend.config.get("quirks", [])
        # Per-turn usage aggregation: every model call made during a turn
        # (tool-use turns make multiple sequential calls) contributes usage
        # that is consolidated into a single per-turn record.
        self._turn_usages                  = []
        self._turn_last_call_conversation  = None
    
    def run_turn(self, user_input: str, checkpoint_callback: Callable = None) -> str:
        if checkpoint_callback: checkpoint_callback()
        # Note: User message already added by session.execute()
        # Just ensure we have the latest tools and model response
        tools = self._get_all_tools()
        self._turn_usages = []
        self._turn_last_call_conversation = None

        response = self._call_model(tools)
        if response is None: return "" # The generation was interrupted by the operator
        output = self._process_response(response, checkpoint_callback=checkpoint_callback)

        # Aggregate usage from all model calls made during this turn and
        # record it as a single per-turn entry. Tool-use turns involve
        # multiple sequential completion calls, and each contributes tokens
        # to the turn total. Recording with the conversation snapshot from
        # the last model call keeps the context analyzer's per-message
        # attribution consistent with the recorded prompt_tokens (the
        # final assistant response is not yet part of that prompt).
        if self._turn_usages:
            usage = self._aggregate_turn_usage()
            RNS.log(f"Recording turn usage: {usage} ({len(self._turn_usages)} model calls)", RNS.LOG_DEBUG)
            self.session.record_turn_usage(usage, conversation=self._turn_last_call_conversation)

        return output

    def _aggregate_turn_usage(self) -> Dict[str, Any]:
        last_call_usage = self._turn_usages[-1]
        prompt_tokens = last_call_usage.get("prompt_tokens", 0)
        completion_tokens = sum(u.get("completion_tokens", 0) for u in self._turn_usages)
        return { "prompt_tokens": prompt_tokens,
                 "completion_tokens": completion_tokens,
                 "total_tokens": prompt_tokens + completion_tokens }
    
    def _get_all_tools(self) -> List[Dict[str, Any]]:
        tools = []
        
        # Built-in toolkits
        for toolkit_name, toolkit in self.toolkits.items():
            for tool_spec in toolkit.tools.values():
                tools.append({"type": "function",
                              "function": { "name": tool_spec["name"],
                                            "description": tool_spec["description"],
                                            "parameters": tool_spec["parameters"] } })
        
        # Skill toolkits (namespaced)
        if hasattr(self.session, 'skill_registry'):
            for skill_name, toolkit in self.session.skill_registry.get_all_toolkits().items():
                for tool_key, tool_spec in toolkit.tools.items():
                    # Namespace skill tools: SkillName.tool_name
                    short_name = tool_key.split('.')[-1]
                    namespaced_name = f"{skill_name}.{short_name}"
                    tools.append({"type": "function",
                                  "function": { "name": namespaced_name,
                                                "description": tool_spec["description"],
                                                "parameters": tool_spec["parameters"] } })
        
        # Add load_skill tool
        tools.append({"type": "function",
                      "function": { "name": "skills.load_skill",
                                    "description": "Load a skill by name to access its documentation and tools. Required before using skill-specific tools.",
                                    "parameters": { "type": "object",
                                                    "properties": { "name": { "type": "string", "description": "Name of the skill to load" } },
                                                    "required": ["name"] } } })

        return tools
    
    def _got_chunk(self, type, delta):
        if   type == "reasoning": self.session.control_plane.event_thinking(delta)
        elif type == "content"  : self.session.control_plane.event_stream_chunk(delta)
        elif type == "tool_call": self.session.control_plane.event_prepare_tool()
        elif type == "status":
            if delta == "request_sent": self.session.control_plane.event_connected()

    def _call_model(self, tools: List[Dict[str, Any]]) -> Dict[str, Any]:
        self.session.control_plane.event_connecting()
        
        try:
            if self.session.control_plane.stream_response:
                response = self.model.complete(messages=self.session.conversation, tools=tools if tools else None, chunk_callback=self._got_chunk)
                # Finalize streaming to flush markdown buffers
                self.session.control_plane.event_finalize_stream()
            else:
                response = self.model.complete(messages=self.session.conversation, tools=tools if tools else None, chunk_callback=None)
            
            # Accumulate usage for per-turn aggregation. Captured at call time
            # so the conversation snapshot matches the prompt of this call
            # (the response has not been appended to the conversation yet).
            if response.get("usage"):
                self._turn_usages.append(response["usage"])
                self._turn_last_call_conversation = self.session.conversation.copy()
            
            return response

        except InterruptedGeneration as e:
            if self.session.control_plane.stream_response:
                self.session.control_plane.event_finalize_stream()

            retention = getattr(self.session.control_plane, "event_interrupt_retention", None)
            if retention and retention(e):
                self._persist_interrupted_generation(e)
                # Signal the caller to abort the turn gracefully (the partial
                # output has been persisted, so we drop back to the prompt).
                return None

            # Operator declined retention, follow normal interrupt path
            raise

        except Exception as e:
            # Ensure stream is finalized even on error
            if self.session.control_plane.stream_response:
                self.session.control_plane.event_finalize_stream()
            raise e
    
    def _process_response(self, response: Dict[str, Any], checkpoint_callback: Callable = None) -> str:
        for quirk in self.enabled_quirks:
            if not self.quirks.available(quirk): RNS.log(f"Enabled quirk \"{quirk}\" not available, cannot handle", RNS.LOG_ERROR)
            else:
                RNS.log(f"Handling quirk {quirk}", RNS.LOG_DEBUG)
                response = self.quirks.handle(quirk, response)

        message = response.get("message", {})
        tool_calls = message.get("tool_calls", [])

        if tool_calls:
            content = message.get("content")
            if not content: content = None
            reasoning_content = message.get("reasoning_content", "")
            
            assistant_msg = { "role": "assistant", "content": content, "tool_calls": tool_calls }
            if reasoning_content: assistant_msg["reasoning_content"] = reasoning_content

            tool_results_appended = 0
            try:
                self.session.conversation.append(assistant_msg)
                self.session.control_plane.event_response(content, reasoning_content)

                for tool_call in tool_calls:
                    if checkpoint_callback: checkpoint_callback()
                    result, modality = self._execute_tool_call(tool_call)

                    if modality == "image":
                        if not self.model.config["vision"]:
                            self.session.conversation.append({"role": "tool", "tool_call_id": tool_call.get("id"),
                                                              "name": tool_call.get("function", {}).get("name"), "content": "[Cannot display image, vision not enabled]"})
                        else:
                            image_content = self._create_image_content(result, tool_call)
                            if image_content:
                                self.session.conversation.append({"role": "tool", "tool_call_id": tool_call.get("id"),
                                                                  "name": tool_call.get("function", {}).get("name"), "content": image_content})
                            else:
                                self.session.conversation.append({"role": "tool", "tool_call_id": tool_call.get("id"),
                                                                  "name": tool_call.get("function", {}).get("name"), "content": "[Failed to load image]"})
                    elif modality == "video":
                        if not self.model.config.get("video"):
                            self.session.conversation.append({"role": "tool", "tool_call_id": tool_call.get("id"),
                                                              "name": tool_call.get("function", {}).get("name"), "content": "[Cannot display video, video not enabled]"})
                        else:
                            video_content = self._create_video_content(result, tool_call)
                            if video_content:
                                self.session.conversation.append({"role": "tool", "tool_call_id": tool_call.get("id"),
                                                                  "name": tool_call.get("function", {}).get("name"), "content": video_content})
                            else:
                                self.session.conversation.append({"role": "tool", "tool_call_id": tool_call.get("id"),
                                                                  "name": tool_call.get("function", {}).get("name"), "content": "[Failed to load video]"})
                    elif modality == "audio":
                        if not self.model.config.get("audio"):
                            self.session.conversation.append({"role": "tool", "tool_call_id": tool_call.get("id"),
                                                              "name": tool_call.get("function", {}).get("name"), "content": "[Cannot play audio, audio not enabled]"})
                        else:
                            audio_content = self._create_audio_content(result, tool_call)
                            if audio_content:
                                self.session.conversation.append({"role": "tool", "tool_call_id": tool_call.get("id"),
                                                                  "name": tool_call.get("function", {}).get("name"), "content": audio_content})
                            else:
                                self.session.conversation.append({"role": "tool", "tool_call_id": tool_call.get("id"),
                                                                  "name": tool_call.get("function", {}).get("name"), "content": "[Failed to load audio]"})
                    else:
                        self.session.conversation.append({"role": "tool", "tool_call_id": tool_call.get("id"),
                                                          "name": tool_call.get("function", {}).get("name"), "content": result})

                    tool_results_appended += 1

            except KeyboardInterrupt:
                # The operator interrupted while one or more tool calls were
                # in flight, so no tool result was received for them.
                # Incomplete tool calls must not be persisted. Roll back the
                # assistant message and any partial results already appended.
                rollback_start = len(self.session.conversation) - 1 - tool_results_appended
                del self.session.conversation[rollback_start:]
                try: self.session.save()
                except Exception as e: RNS.log(f"Could not save session after tool call rollback: {e}", RNS.LOG_WARNING)
                RNS.log("Rolled back incomplete tool call(s) after operator interrupt", RNS.LOG_WARNING)
                raise

            final_response = self._call_model(self._get_all_tools())
            if final_response is None: return ""
            return self._process_response(final_response, checkpoint_callback=checkpoint_callback)
        
        # No tool calls - just content response
        content = message.get("content", "")
        reasoning_content = message.get("reasoning_content")
        self.session.control_plane.event_response(content, reasoning_content)
        
        assistant_msg = { "role": "assistant", "content": content }
        if reasoning_content: assistant_msg["reasoning_content"] = reasoning_content
        self.session.conversation.append(assistant_msg)
        
        return content
    
    def _persist_interrupted_generation(self, interrupted: InterruptedGeneration) -> None:
        content = interrupted.content or ""
        reasoning = interrupted.reasoning_content or ""
        dropped_tool_calls = bool(interrupted.tool_calls)

        marker = " [interrupted]"

        if content:
            content = content.rstrip() + marker
        elif reasoning:
            # Interrupted during the reasoning phase
            content = "[interrupted]"
            reasoning = reasoning.rstrip() + marker
        else:
            # Interrupted before any output was generated at all
            content = "[interrupted]"

        assistant_msg = { "role": "assistant", "content": content }
        if reasoning: assistant_msg["reasoning_content"] = reasoning

        self.session.conversation.append(assistant_msg)
        self.session.save()

        if self.session.control_plane:
            notify = getattr(self.session.control_plane, "event_interrupted_retained", None)
            if notify: notify(dropped_tool_calls)

    # Built-in toolkit prefixes that bypass skill gating
    BUILTIN_TOOLKIT_PREFIXES = {"Filesystem", "Shell", "Cryptography"}
    
    def _execute_tool_call(self, tool_call: Dict[str, Any]) -> tuple[str, str]:
        function = tool_call.get("function", {})
        tool_name = function.get("name", "")
        arguments_raw = function.get("arguments", "{}")

        # Handle both string and dict arguments (APIs vary)
        if isinstance(arguments_raw, dict): arguments = arguments_raw
        elif isinstance(arguments_raw, str):
            try: arguments = json.loads(arguments_raw)
            except json.JSONDecodeError: arguments = {}
        else: arguments = {}

        self.session.control_plane.event_tool_call(tool_name, arguments)

        if tool_name == "skills.load_skill": 
            result = self._load_skill(arguments.get("name", ""))
            self.session.control_plane.event_tool_result(result)
            return result, "text"

        if "." in tool_name: toolkit_name, method_name = tool_name.rsplit(".", 1)
        else: return f"Error: Invalid tool name '{tool_name}'", "text"
        
        if toolkit_name not in self.BUILTIN_TOOLKIT_PREFIXES and toolkit_name not in self.toolkits:
            if not self._is_skill_tool_allowed(toolkit_name):
                error_msg = f"Error: Skill '{toolkit_name}' documentation not loaded. Call skills.load_skill with name='{toolkit_name}' first."
                self.session.control_plane.event_tool_result(error_msg)
                return error_msg, "text"

        toolkit = None
        if toolkit_name in self.toolkits: toolkit = self.toolkits[toolkit_name]
        elif hasattr(self.session, 'skill_registry'):
            skill = self.session.skill_registry.get_skill(toolkit_name)
            if skill and skill._toolkit: toolkit = skill._toolkit
        
        if toolkit is None: return f"Error: Unknown toolkit '{toolkit_name}'", "text"
        
        # Validate and cast arguments to correct types per tool schema
        schema = toolkit._schemas.get(method_name, {})
        cast_error = self._cast_arguments(arguments, schema, tool_name)
        if cast_error:
            self.session.control_plane.event_tool_result(cast_error)
            return cast_error, "text"
        
        toolkit._lc_context = Context(session=self.session, config=self.session.config, model=self.model.config)
        
        modality = toolkit.get_modality(method_name)
        tool_gate = toolkit._gate_levels.get(method_name, toolkit.gate_level)
        if self.gate_level is not None and tool_gate >= self.gate_level:
            if not self._confirm_gate(tool_name, tool_gate, arguments):
                denied_msg = f"Tool execution denied by user at gate level {self.gate_level} (tool requires level {tool_gate})"
                self.session.control_plane.event_tool_result(denied_msg)
                return denied_msg, "text"
        
        result = toolkit.dispatch(tool_name=method_name, arguments=arguments, gate_level=self.gate_level)
        self.session.control_plane.event_tool_result(result, modality)
        
        return result, modality
    
    def _cast_arguments(self, arguments: Dict[str, Any], schema: Dict[str, Any], tool_name: str) -> Optional[str]:
        properties = schema.get("properties", {})
        for param_name, param_spec in properties.items():
            # Skip missing optional params
            if param_name not in arguments: continue
                
            value = arguments[param_name]
            target_type = param_spec.get("type", "string")
            
            # Skip if already correct type
            type_map = { "string": str,
                         "integer": int,
                         "number": (int, float),
                         "boolean": bool,
                         "array": list,
                         "object": dict }
            
            expected = type_map.get(target_type)
            if expected and isinstance(value, expected): continue
            
            try:
                if target_type == "string": arguments[param_name] = str(value)
                
                elif target_type == "integer":
                    # Handle float strings like "5.0" -> 5, and actual floats
                    if isinstance(value, float):                  arguments[param_name] = int(value)
                    elif isinstance(value, str) and "." in value: arguments[param_name] = int(float(value))
                    else:                                         arguments[param_name] = int(value)
                        
                elif target_type == "number": arguments[param_name] = float(value)
                    
                elif target_type == "boolean":
                    if isinstance(value, str):
                        lowered = value.lower()
                        if lowered in ("true", "1", "yes", "on"):    arguments[param_name] = True
                        elif lowered in ("false", "0", "no", "off"): arguments[param_name] = False
                        else: return f"Error: Parameter '{param_name}' has invalid boolean value: '{value}' (expected true/false, yes/no, 1/0, on/off)"
                    
                    else: arguments[param_name] = bool(value)
                        
                elif target_type == "array":
                    if isinstance(value, str):
                        try:
                            import json
                            parsed = json.loads(value)
                            if not isinstance(parsed, list): return f"Error: Parameter '{param_name}' cannot be converted to array: '{value}'"
                            arguments[param_name] = parsed
                        
                        except json.JSONDecodeError: return f"Error: Parameter '{param_name}' has invalid array format: '{value}'"
                    
                    else: arguments[param_name] = list(value)
                        
                elif target_type == "object":
                    if isinstance(value, str):
                        try:
                            import json
                            parsed = json.loads(value)
                            if not isinstance(parsed, dict): return f"Error: Parameter '{param_name}' cannot be converted to object: '{value}'"
                            arguments[param_name] = parsed
                        
                        except json.JSONDecodeError: return f"Error: Parameter '{param_name}' has invalid object format: '{value}'"
                    
                    else: arguments[param_name] = dict(value)
                        
            except (ValueError, TypeError) as e:
                return f"Error: Parameter '{param_name}' has invalid type: expected {target_type}, got '{value}' ({type(value).__name__})"
        
        return None
    
    def _confirm_gate(self, tool_name: str, tool_gate: int, arguments: Dict[str, Any]) -> bool:
        if not self.session.control_plane: return False
        else: return self.session.control_plane.event_gate_request(tool_name, tool_gate, arguments)
    
    def _is_skill_tool_allowed(self, skill_name: str) -> bool:
        if skill_name in self.session.loaded_skills: return True

        if hasattr(self.session, 'skill_registry'):
            skill = self.session.skill_registry.get_skill(skill_name)
            if skill and skill.pinned: return True
        
        return False
    
    def _create_image_content(self, image_data: str, tool_call: Dict[str, Any]) -> list:
        function = tool_call.get("function", {})
        arguments_raw = function.get("arguments", "{}")
        if isinstance(arguments_raw, str):
            try: arguments = json.loads(arguments_raw)
            except: arguments = {}
        else: arguments = arguments_raw
        
        path = arguments.get("path", "image")
        filename = path.split("/")[-1] if "/" in path else path
        if not image_data.startswith("data:image/"): return [{"type": "text", "text": f"[Invalid image data for {filename}: {image_data[:128] if image_data else 'No data returned'}]"}]
        
        match = re.match(r"data:([^;]+);base64,(.+)", image_data)
        if not match: return [{"type": "text", "text": f"[Could not parse image data for {filename}]"}]
        mime_type, base64_data = match.groups()
        
        return [ {"type": "text", "text": f"Image: {filename}"},
                 {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{base64_data}"}} ]

    def _create_video_content(self, video_data: str, tool_call: Dict[str, Any]) -> list:
        function = tool_call.get("function", {})
        arguments_raw = function.get("arguments", "{}")
        if isinstance(arguments_raw, str):
            try: arguments = json.loads(arguments_raw)
            except: arguments = {}
        else: arguments = arguments_raw
        
        path = arguments.get("path", "video")
        filename = path.split("/")[-1] if "/" in path else path
        if not video_data.startswith("data:video/"): return [{"type": "text", "text": f"[Invalid video data for {filename}: {video_data[:128] if video_data else 'No data returned'}]"}]
        
        match = re.match(r"data:([^;]+);base64,(.+)", video_data)
        if not match: return [{"type": "text", "text": f"[Could not parse video data for {filename}]"}]
        mime_type, base64_data = match.groups()
        
        return [ {"type": "text", "text": f"Video: {filename}"},
                 {"type": "input_video", "input_video": {"data": base64_data}} ]

    def _create_audio_content(self, audio_data: str, tool_call: Dict[str, Any]) -> list:
        function = tool_call.get("function", {})
        arguments_raw = function.get("arguments", "{}")
        if isinstance(arguments_raw, str):
            try: arguments = json.loads(arguments_raw)
            except: arguments = {}
        else: arguments = arguments_raw
        
        path = arguments.get("path", "audio")
        filename = path.split("/")[-1] if "/" in path else path
        if not audio_data.startswith("data:audio/"): return [{"type": "text", "text": f"[Invalid audio data for {filename}: {audio_data[:128] if audio_data else 'No data returned'}]"}]
        
        match = re.match(r"data:([^;]+);base64,(.+)", audio_data)
        if not match: return [{"type": "text", "text": f"[Could not parse audio data for {filename}]"}]
        mime_type, base64_data = match.groups()
        
        return [ {"type": "text", "text": f"Audio: {filename}"},
                 {"type": "input_audio", "input_audio": {"data": base64_data}} ]

    def _load_skill(self, skill_name: str) -> str:
        if not hasattr(self.session, 'skill_registry'): return "Error: Skill registry not available"
        
        skill = self.session.skill_registry.get_skill(skill_name)
        if not skill: return f"Error: Skill '{skill_name}' not found"
        if skill_name not in self.session.loaded_skills: self.session.loaded_skills.append(skill_name)

        if skill.content: full_skill = skill.content
        else:             full_skill = "Error: Could not load skill content for \"{skill_name}\""

        full_skill += f"\n\n---\n\nIf the skill documentation references additional documentation or resources, you can find them in `{skill.path}`, and you may read them now if required."

        return full_skill
