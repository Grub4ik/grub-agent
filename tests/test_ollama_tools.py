from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

from grub.llm import OllamaClient, OllamaError


class OllamaToolTransportTests(unittest.TestCase):
    def test_chat_messages_sends_native_tools_and_tool_history(self):
        client = OllamaClient(system_prompt="system", model="gemma4:12b")
        self.addCleanup(client.close)
        messages = [
            {"role": "user", "content": "sum"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "calculate_sum", "arguments": {"a": 2, "b": 3}}}],
            },
            {"role": "tool", "tool_name": "calculate_sum", "content": "{\"success\": true}"},
        ]
        tools = [{"type": "function", "function": {"name": "calculate_sum"}}]
        with patch.object(
            client,
            "_request",
            return_value={"message": {"role": "assistant", "content": "5"}, "total_duration": 50_000_000},
        ) as request:
            message, elapsed = client.chat_messages(messages, tools=tools)

        payload = request.call_args.args[2]
        self.assertEqual(message["content"], "5")
        self.assertEqual(elapsed, 0.05)
        self.assertEqual(payload["tools"], tools)
        self.assertEqual(payload["messages"][0]["role"], "system")
        self.assertEqual(payload["messages"][-1]["role"], "tool")
        self.assertEqual(payload["messages"][-1]["tool_name"], "calculate_sum")
        self.assertEqual(payload["options"]["num_ctx"], 8192)
        self.assertIs(payload["truncate"], False)

    def test_configured_context_and_memory_budget(self):
        client = OllamaClient(num_ctx=12288)
        self.addCleanup(client.close)
        with patch.object(client, "_request", return_value={
            "message": {"content": "OK"}, "done_reason": "stop",
        }) as request:
            client.chat_messages([])
            self.assertEqual(request.call_args.args[2]["options"], {"num_ctx": 12288})
            client.chat_messages([], require_complete=True)
            payload = request.call_args.args[2]
            self.assertEqual(payload["options"], {"num_ctx": 16384, "num_predict": 2048})
            self.assertIs(payload["truncate"], False)

    def test_overflow_is_reported_without_retrying_or_mutating_messages(self):
        with patch("grub.llm.http.client.HTTPConnection") as connection:
            response = Mock(status=400)
            response.read.return_value = b'{"error":"request (9000 tokens) exceeds the available context size (8192 tokens), try increasing it"}'
            connection.return_value.getresponse.return_value = response
            client = OllamaClient()
            messages = [{"role": "user", "content": "Keep my task"}]
            with self.assertRaisesRegex(OllamaError, "9000.*8192"):
                client.chat_messages(messages)
            self.assertEqual(messages, [{"role": "user", "content": "Keep my task"}])
            connection.return_value.request.assert_called_once()

    def test_context_must_be_positive_integer(self):
        for value in (0, 511, True, "8192"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                OllamaClient(num_ctx=value)


if __name__ == "__main__":
    unittest.main()
