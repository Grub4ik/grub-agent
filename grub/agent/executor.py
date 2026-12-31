"""Validates permissions and arguments before dispatching a tool handler."""

from __future__ import annotations

import json
import logging
from time import perf_counter
from typing import Any, Iterable, Mapping

from jsonschema import Draft202012Validator

from ..logging_config import logged_request, mark_private, private_request, safe_arguments

from .models import ToolCall, ToolResult
from .registry import ToolRegistry


class ToolExecutor:
    def __init__(
        self,
        registry: ToolRegistry,
        allowed_permissions: Iterable[str] = ("read",),
        allowed_tool_permissions: Mapping[str, Iterable[str]] | None = None,
    ) -> None:
        self.registry = registry
        self.allowed_permissions = frozenset(allowed_permissions)
        self.allowed_tool_permissions = {
            permission: frozenset(tool_names)
            for permission, tool_names in (allowed_tool_permissions or {}).items()
        }

    @logged_request
    def execute(self, call: ToolCall | dict[str, Any]) -> ToolResult:
        parsed = ToolCall.from_ollama(call) if isinstance(call, dict) else call
        name = parsed.name if isinstance(parsed, ToolCall) else "<invalid>"
        if name.startswith("memory_"):
            mark_private()
        logger = logging.getLogger("grub.tools")
        arguments = safe_arguments(parsed.arguments if isinstance(parsed, ToolCall) else None,
                                   private=private_request())
        logger.info("Calling tool %s", name)
        logger.debug("Tool %s arguments=%s", name, arguments)
        started = perf_counter()
        result = self._execute(call)
        elapsed = perf_counter() - started
        logger.log(logging.INFO if result.success else logging.WARNING,
                   "Tool %s result=%s duration=%.3fs%s", name,
                   "success" if result.success else "failed", elapsed,
                   "" if result.success else "; " + ("<private error>" if private_request() else result.error or "Unknown error"))
        return result

    def _execute(self, call: ToolCall | dict[str, Any]) -> ToolResult:
        if isinstance(call, dict):
            call = ToolCall.from_ollama(call)
        if not isinstance(call, ToolCall):
            return ToolResult("<invalid>", False, error="Invalid tool call.")

        definition = self.registry.get(call.name)
        if definition is None:
            return ToolResult(call.name, False, error="Tool not found.")
        tool_permissions = self.allowed_tool_permissions.get(definition.permission, frozenset())
        if definition.permission not in self.allowed_permissions and call.name not in tool_permissions:
            return ToolResult(
                call.name,
                False,
                error=f"Permission {definition.permission!r} is denied.",
            )

        validator = Draft202012Validator(definition.parameters)
        errors = sorted(
            validator.iter_errors(call.arguments),
            key=lambda item: tuple(str(part) for part in item.path),
        )
        if errors:
            first = errors[0]
            location = ".".join(str(part) for part in first.path) or "arguments"
            return ToolResult(
                call.name,
                False,
                error=f"Invalid arguments at {location}: {first.message}",
            )

        try:
            data = definition.handler(**call.arguments)
            # A tool result must be serializable before it can be returned to Ollama.
            json.dumps(data, ensure_ascii=False)
        except Exception as exc:
            logging.getLogger("grub.tools").debug("Tool handler raised %s", type(exc).__name__, exc_info=True)
            return ToolResult(
                call.name,
                False,
                error=f"Tool execution failed: {type(exc).__name__}: {exc}",
            )
        return ToolResult(call.name, True, data=data)
