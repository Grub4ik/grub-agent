import http.client
import io
import json
import unittest
from unittest.mock import Mock, patch

from grub.llm import OllamaClient, OllamaError


class StreamTests(unittest.TestCase):
    def setUp(self):
        patcher = patch("grub.llm.http.client.HTTPConnection")
        self.socket = patcher.start()
        self.addCleanup(patcher.stop)
        self.persistent, self.connection = Mock(), Mock()
        self.socket.side_effect = [self.persistent, self.connection]
        self.client = OllamaClient(base_url="http://localhost:11434/prefix", system_prompt="System")
        self.messages = [{"role": "user", "content": "Привет"}]

    def response(self, body, status=200):
        response = io.BytesIO(body)
        response.status = status
        self.connection.getresponse.return_value = response
        return response

    def test_yields_individual_packets_and_closes_before_final_yield(self):
        response = self.response(
            b'\n{"message":{"content":"Hello"},"done":false}\n'
            b'{"message":{"content":"!"},"done":false}\n{"done":true,"eval_count":2}\n'
        )
        stream = self.client.chat_messages_stream(self.messages)
        self.addCleanup(stream.close)
        self.connection.request.assert_not_called()
        self.assertEqual(next(stream)["message"]["content"], "Hello")
        self.assertFalse(response.closed)
        method, path = self.connection.request.call_args.args
        payload = json.loads(self.connection.request.call_args.kwargs["body"])
        self.assertEqual((method, path), ("POST", "/prefix/api/chat"))
        self.assertIs(payload["stream"], True)
        self.assertIs(payload["think"], False)
        self.assertIs(payload["truncate"], False)
        self.assertEqual(payload["options"]["num_ctx"], 8192)
        self.assertNotIn("tools", payload)
        self.assertEqual(payload["messages"], [{"role": "system", "content": "System"}, *self.messages])
        self.assertEqual(next(stream)["message"]["content"], "!")
        self.assertEqual(next(stream), {"done": True, "eval_count": 2})
        self.assertTrue(response.closed)
        self.connection.close.assert_called_once()
        self.persistent.close.assert_not_called()
        with self.assertRaises(StopIteration):
            next(stream)

    def test_early_close_releases_response_and_connection(self):
        response = self.response(b'{"done":false}\n{"done":true}\n')
        stream = self.client.chat_messages_stream(self.messages, tools=[])
        next(stream)
        self.assertEqual(json.loads(self.connection.request.call_args.kwargs["body"])["tools"], [])
        stream.close()
        self.assertTrue(response.closed)
        self.connection.close.assert_called_once()

    def test_protocol_errors_close_response_and_connection(self):
        samples = [
            (b'{"done":false}\n', 200, "до done=true"),
            (b'no JSON\n', 200, "NDJSON"),
            (b'\xff\n', 200, "NDJSON"),
            (b'[]\n', 200, "JSON-объекта"),
            (b'{"error":"server stopped"}\n', 200, "server stopped"),
            (b'error detail', 503, "HTTP 503: error detail"),
        ]
        for body, status, expected in samples:
            with self.subTest(body=body, status=status):
                self.socket.side_effect = None
                self.socket.return_value = self.connection
                self.connection.close.reset_mock()
                response = self.response(body, status)
                with self.assertRaisesRegex(OllamaError, expected):
                    list(self.client.chat_messages_stream(self.messages))
                self.assertTrue(response.closed)
                self.connection.close.assert_called_once()

    def test_transport_error_closes_stream_connection(self):
        self.connection.getresponse.side_effect = http.client.RemoteDisconnected("network down")
        with self.assertRaisesRegex(OllamaError, "network down"):
            list(self.client.chat_messages_stream(self.messages))
        self.connection.close.assert_called_once()
        self.persistent.close.assert_not_called()

    def test_context_overflow_closes_stream_without_retry(self):
        response = self.response(
            b'{"error":"request (9000 tokens) exceeds the available context size (8192 tokens)"}', 400,
        )
        with self.assertRaisesRegex(OllamaError, "Контекст переполнен"):
            list(self.client.chat_messages_stream(self.messages))
        self.assertTrue(response.closed)
        self.connection.close.assert_called_once()
        self.connection.request.assert_called_once()

    def test_interrupted_read_closes_response(self):
        class BrokenResponse(io.BytesIO):
            status = 200

            def __next__(self):
                raise TimeoutError("read timed out")

        response = BrokenResponse()
        self.connection.getresponse.return_value = response
        with self.assertRaisesRegex(OllamaError, "read timed out"):
            list(self.client.chat_messages_stream(self.messages))
        self.assertTrue(response.closed)
        self.connection.close.assert_called_once()
