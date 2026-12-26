"""Bounded, sequential agent loop using Ollama's native tool-calling API."""

from __future__ import annotations

import json
import logging
import threading
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ..tools.playlists import PlaylistTools

from ..logging_config import logged_request, mark_private
from ..llm import OllamaClient
from .executor import ToolExecutor
from .models import AgentResponse, ToolCall, ToolResult
from .registry import ToolRegistry


class AgentCore:
    MAX_TOOL_ROUNDS = 5
    MAX_TOOL_CALLS = 8

    def __init__(
        self,
        llm: OllamaClient,
        registry: ToolRegistry,
        executor: ToolExecutor,
        history_turns: int = 10,
        max_tool_rounds: int = MAX_TOOL_ROUNDS,
        max_tool_calls: int = MAX_TOOL_CALLS,
        playlist_tools: PlaylistTools | None = None,
        memory=None,
    ) -> None:
        if history_turns < 1:
            raise ValueError("history_turns must be at least 1.")
        if max_tool_rounds < 1 or max_tool_calls < 1:
            raise ValueError("Tool-call limits must be positive.")
        self.memory = memory
        self.playlist_tools = playlist_tools
        self.llm = llm
        self.registry = registry
        self.executor = executor
        self.history_turns = history_turns
        self.max_tool_rounds = max_tool_rounds
        self.max_tool_calls = max_tool_calls
        self._history: list[list[dict[str, Any]]] = []
        self._lock = threading.Lock()

    @logged_request
    def run(self, user_text: str) -> AgentResponse:
        user_text = user_text.strip()
        if not user_text:
            raise ValueError("Empty user text cannot be sent to the agent.")

        with self._lock:
            prior_messages = [message for turn in self._history for message in turn]
            if any(str(message.get("tool_name", "")).startswith("memory_") for message in prior_messages):
                mark_private()
            messages: list[dict[str, Any]] = [*prior_messages, {"role": "user", "content": user_text}]
            turn_start = len(prior_messages)
            if self.memory is not None:
                self.memory.begin_turn(user_text)
                profile = self.memory.read()
                if profile:
                    mark_private()

            tool_results: list[ToolResult] = []
            unresolved_errors: dict[str, str] = {}
            llm_seconds = 0.0
            calls_used = 0
            rounds_used = 0

            confirmed = self.playlist_tools.begin_turn(user_text) if self.playlist_tools else None
            if confirmed is not None:
                call = ToolCall("play_playlist", {"name": confirmed})
                result = self.executor.execute(call)
                messages.append({"role": "assistant", "content": "", "tool_calls": [
                    {"function": {"name": call.name, "arguments": call.arguments}}
                ]})
                messages.append(self._tool_message(result))
                text = (result.data["message"] if result.success else self._failure_summary({call.name: result.error or "Tool failed"}))
                messages.append({"role": "assistant", "content": text})
                self._save_turn(messages[turn_start:])
                return AgentResponse(text, 0.0, 1, (result,))

            llm_round = 0
            while True:
                llm_round += 1
                logging.getLogger("grub.agent").debug("LLM round=%d tool_rounds=%d calls_used=%d", llm_round, rounds_used, calls_used)
                raw_message, elapsed = self.llm.chat_messages(messages, tools=self.registry.schemas())
                llm_seconds += elapsed
                assistant_message = self._assistant_message(raw_message)
                messages.append(assistant_message)
                raw_calls = assistant_message.get("tool_calls") or []

                if not raw_calls:
                    text = str(assistant_message.get("content") or "").strip() or None
                    if unresolved_errors:
                        text = self._failure_summary(unresolved_errors)
                        messages.append({"role": "assistant", "content": text})
                    if text is None:
                        logging.getLogger("grub.agent").warning(
                            "Empty Gemma final response; llm_rounds=%d tool_calls=%d unresolved_errors=%d",
                            llm_round, calls_used, len(unresolved_errors),
                        )
                    logging.getLogger("grub.agent").debug("Agent completed; llm_rounds=%d tool_rounds=%d tool_calls=%d", llm_round, rounds_used, calls_used)
                    self._save_turn(messages[turn_start:])
                    return AgentResponse(
                        text=text,
                        llm_seconds=llm_seconds,
                        tool_calls=calls_used,
                        tool_results=tuple(tool_results),
                    )

                if rounds_used >= self.max_tool_rounds:
                    for raw_call in raw_calls:
                        call = ToolCall.from_ollama(raw_call)
                        result = ToolResult(
                            call.name,
                            False,
                            error="Maximum tool-call rounds reached; this call was not executed.",
                        )
                        tool_results.append(result)
                        unresolved_errors[call.name] = result.error or "Tool call limit reached."
                        messages.append(self._tool_message(result))
                    text = self._limit_summary("rounds", rounds_used)
                    messages.append({"role": "assistant", "content": text})
                    self._save_turn(messages[turn_start:])
                    return AgentResponse(text, llm_seconds, calls_used, tuple(tool_results), complete=False)

                rounds_used += 1
                call_limit_reached = False
                for call_index, raw_call in enumerate(raw_calls):
                    call = ToolCall.from_ollama(raw_call)
                    if calls_used >= self.max_tool_calls:
                        result = ToolResult(
                            call.name,
                            False,
                            error="Maximum tool-call count reached; this call was not executed.",
                        )
                        call_limit_reached = True
                    else:
                        calls_used += 1
                        result = self.executor.execute(call)

                    tool_results.append(result)
                    if result.success:
                        unresolved_errors.pop(result.tool, None)
                    else:
                        unresolved_errors[result.tool] = result.error or "Tool failed."
                    messages.append(self._tool_message(result))
                    if result.success and isinstance(result.data, dict) and (
                        call.name in {"start_work_protocol", "stop_work_protocol"}
                        or (self.playlist_tools is not None and call.name == "play_playlist"
                            and result.data.get("status") in {"confirmation_required", "not_found"})
                    ):
                        # Speak the handler's result directly: preserve confirmation
                        # questions and report each completed protocol step as observed.
                        assistant_message["tool_calls"] = raw_calls[:call_index + 1]
                        text = result.data["message"]
                        if unresolved_errors:
                            text = self._failure_summary(unresolved_errors) + " " + text
                        messages.append({"role": "assistant", "content": text})
                        self._save_turn(messages[turn_start:])
                        return AgentResponse(text, llm_seconds, calls_used, tuple(tool_results))

                if call_limit_reached:
                    text = self._limit_summary("calls", calls_used)
                    messages.append({"role": "assistant", "content": text})
                    self._save_turn(messages[turn_start:])
                    return AgentResponse(text, llm_seconds, calls_used, tuple(tool_results), complete=False)

    def _save_turn(self, messages: list[dict[str, Any]]) -> None:
        if self.memory is not None:
            final = next((str(message.get("content") or "") for message in reversed(messages) if message.get("role")=="assistant" and not message.get("tool_calls")), "")
            if any(message.get("role")=="tool" and not str(message.get("tool_name", "")).startswith("memory_") for message in messages):
                final = "<external tool context excluded>"
            self.memory.attach_context(final)
            self.memory.schedule(self.llm)
        self._history.append(messages)
        self._history = self._history[-self.history_turns :]

    @staticmethod
    def _assistant_message(value: Any) -> dict[str, Any]:
        if not isinstance(value, dict):
            return {"role": "assistant", "content": "", "tool_calls": []}
        message: dict[str, Any] = {"role": "assistant", "content": str(value.get("content") or "")}
        tool_calls = value.get("tool_calls")
        if isinstance(tool_calls, list):
            message["tool_calls"] = tool_calls
        return message

    @staticmethod
    def _tool_message(result: ToolResult) -> dict[str, Any]:
        return {
            "role": "tool",
            "tool_name": result.tool,
            "content": json.dumps(result.as_dict(), ensure_ascii=False),
        }

    @staticmethod
    def _failure_summary(errors: dict[str, str]) -> str:
        details = "; ".join(f"{name}: {error}" for name, error in errors.items())
        return f"Не удалось подтвердить результат инструмента. {details}"

    @staticmethod
    def _limit_summary(kind: str, used: int) -> str:
        label = "раундов" if kind == "rounds" else "вызовов"
        return f"Не удалось завершить запрос: достигнут лимит инструментов ({used} {label})."
