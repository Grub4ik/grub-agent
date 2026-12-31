import io
import logging
import re
import threading
import unittest
from unittest.mock import Mock

from grub.agent import ToolRegistry, ToolExecutor
from grub.agent.models import AgentResponse, ToolCall
from grub.assistant import VoiceAssistant
from grub.audio import Recording
from grub.logging_config import (
    SafeFormatter, bind_log_context, configure_logging, log_dialogue,
    mark_private, request_context, safe_arguments,
)
from main import _parser


class LoggingTests(unittest.TestCase):
    def setUp(self):
        self.root = logging.getLogger()
        self.handlers, self.level = self.root.handlers[:], self.root.level
        self.grub_level = logging.getLogger("grub").level
        self.output = io.StringIO()
        configure_logging(stream=self.output)

    def tearDown(self):
        self.root.handlers = self.handlers
        self.root.setLevel(self.level)
        logging.getLogger("grub").setLevel(self.grub_level)

    def test_flag_info_and_debug_format(self):
        self.assertFalse(_parser().parse_args([]).debug)
        self.assertTrue(_parser().parse_args(["--debug"]).debug)
        logger = logging.getLogger("grub.test")
        logger.info("hello")
        logger.debug("hidden")
        self.assertRegex(self.output.getvalue(), r"\d\d:\d\d:\d\d INFO\s+\[grub.test\] hello")
        self.assertNotIn("hidden", self.output.getvalue())
        configure_logging(True, stream=self.output)
        with request_context():
            logger.debug("visible")
        self.assertRegex(self.output.getvalue(), r"request=[a-f0-9]{8} thread=MainThread.*visible")

    def test_secrets_and_traceback_policy(self):
        logger = logging.getLogger("grub.test")
        for debug in (False, True):
            self.output.seek(0); self.output.truncate()
            configure_logging(debug, stream=self.output)
            with request_context():
                args = safe_arguments({"password": "special-password-xyz", "nested": {"token": "special-token-xyz"}})
                logger.info("arguments=%s proxy=http://proxyuser:proxypass@localhost:1234 Bearer abcsecret", args)
                try:
                    raise RuntimeError("special-password-xyz password=plain-secret")
                except RuntimeError as exc:
                    logger.error("failure %s", exc, exc_info=True)
            output = self.output.getvalue()
            for secret in ("special-password-xyz", "special-token-xyz", "proxyuser", "proxypass", "abcsecret", "plain-secret"):
                self.assertNotIn(secret, output)
            self.assertEqual("Traceback" in output, debug)

    def test_private_context_is_shared_with_existing_workers(self):
        configure_logging(True, stream=self.output)
        with request_context():
            def memory_worker():
                mark_private()
                log_dialogue("grub.reply", "private-fact-xyz")
                try:
                    raise RuntimeError("private-fact-xyz")
                except RuntimeError as exc:
                    logging.getLogger("grub.test").error("Memory failure: %s", exc, exc_info=True)
            worker = threading.Thread(target=bind_log_context(memory_worker), name="test-memory")
            worker.start(); worker.join(2)
            self.assertFalse(worker.is_alive())
            log_dialogue("grub.reply", "private-fact-xyz")
        log_dialogue("grub.reply", "public reply")
        output = self.output.getvalue()
        self.assertNotIn("private-fact-xyz", output)
        self.assertIn("public reply", output)
        self.assertIn("Traceback", output)
        ids = re.findall(r"request=([a-f0-9]{8})", output)
        self.assertEqual(len(set(ids)), 1)

    def test_concurrent_logging_has_distinct_request_ids_and_complete_lines(self):
        configure_logging(True, stream=self.output)
        def run():
            with request_context():
                for i in range(10):
                    logging.getLogger("grub.test").debug("message %d", i)
        workers = [threading.Thread(target=run) for _ in range(4)]
        for worker in workers: worker.start()
        for worker in workers: worker.join(2)
        lines = self.output.getvalue().splitlines()
        self.assertEqual(len(lines), 40)
        self.assertEqual(len(set(re.findall(r"request=([a-f0-9]{8})", self.output.getvalue()))), 4)
        self.assertTrue(all("[grub.test]" in line and "message" in line for line in lines))

    def test_tool_outcome_duration_and_private_arguments(self):
        configure_logging(True, stream=self.output)
        registry = ToolRegistry()
        registry.register(name="memory_update", description="test", parameters={"type": "object"},
                          handler=lambda **kwargs: {"fact": "personal-fact-123"}, permission="read")
        with request_context():
            result = ToolExecutor(registry).execute(ToolCall("memory_update", {"text": "personal-fact-123"}))
            log_dialogue("grub.reply", "personal-fact-123")
        self.assertTrue(result.success)
        output = self.output.getvalue()
        self.assertIn("Tool memory_update result=success duration=", output)
        self.assertIn("arguments=<private memory arguments>", output)
        self.assertNotIn("personal-fact-123", output)

    def test_info_dialogue_without_repeated_ready_or_timings(self):
        stt, agent = Mock(), Mock()
        stt.transcribe.return_value = ("Привет", .01)
        agent.run.return_value = AgentResponse("Здравствуйте", .02)
        assistant = VoiceAssistant(Mock(), stt, Mock(), agent, playback=Mock())
        assistant.process_recording(Recording([.1], 1))
        assistant._recover_to_idle()
        output = self.output.getvalue()
        self.assertIn("Привет", output)
        self.assertIn("Здравствуйте", output)
        self.assertNotIn("Ready", output)
        self.assertNotIn("Recognition took", output)

    def test_formatter_does_not_modify_original_record_or_emit_escape_controls(self):
        record = logging.LogRecord("grub.test", logging.INFO, "test", 1, "text=%s", ("\x1b[19~\nforged",), None)
        rendered = SafeFormatter().format(record)
        self.assertNotIn("\x1b", rendered)
        self.assertNotIn("\n", rendered)
        self.assertEqual(record.msg, "text=%s")

    def test_empty_gemma_diagnostics_do_not_log_thinking(self):
        from grub.llm import OllamaClient
        from unittest.mock import patch
        configure_logging(True, stream=self.output)
        client = OllamaClient()
        with patch.object(client, "_request", return_value={
            "message": {"content": "", "thinking": "hidden-thinking-xyz"},
            "done": True, "done_reason": "length", "eval_count": 12,
            "prompt_eval_count": 7000,
        }):
            message, elapsed = client.chat_messages([])
        client.close()
        output = self.output.getvalue()
        self.assertIn("Empty Gemma response", output)
        self.assertIn("done_reason=length", output)
        self.assertIn("prompt_tokens=7000 num_ctx=8192 truncate=false", output)
        self.assertNotIn("hidden-thinking-xyz", output)
        self.assertEqual(message["content"], "")

    def test_first_audio_info_in_all_speech_modes(self):
        from grub.tts import SynthesizedAudio
        from unittest.mock import patch
        import time
        for mode in ({}, {"parallel_speech": True}, {"agent_speech": True}, {"stream_speech": True}):
            with self.subTest(mode=mode):
                self.output.seek(0); self.output.truncate()
                stt, agent, llm, tts, playback = [Mock() for _ in range(5)]
                stt.transcribe.return_value = ("Привет", .01)
                agent.run.return_value = AgentResponse("Ответ.", .01)
                llm.history_turns = 2
                llm.chat_messages_stream.return_value = (packet for packet in [
                    {"message": {"content": "Ответ."}}, {"done": True},
                ])
                tts.synthesize.return_value = SynthesizedAudio([.1]*100, 24000, .01)
                def play(*args, on_started=None, on_first_audio=None, **kwargs):
                    if on_started: on_started()
                    if on_first_audio: on_first_audio()
                    return True
                playback.play.side_effect = play
                assistant = VoiceAssistant(Mock(), stt, llm, agent, tts=tts, playback=playback, **mode)
                assistant.process_recording(Recording([.1], 1), released_at=time.perf_counter())
                output = self.output.getvalue()
                self.assertEqual(output.count("First audio latency="), 1)
                self.assertEqual(output.count("Ответ."), 1)
                self.assertNotIn("State", output)

    def test_memory_in_agent_history_keeps_reply_private_without_changing_text(self):
        from grub.agent import AgentCore
        llm = Mock()
        llm.chat_messages.return_value = ({"content": "saved-personal-fact"}, .01)
        agent = AgentCore(llm, ToolRegistry(), Mock())
        agent._history = [[{"role": "tool", "tool_name": "memory_update", "content": "saved-personal-fact"}]]
        with request_context():
            response = agent.run("Продолжай")
            log_dialogue("grub.reply", response.text)
        self.assertEqual(response.text, "saved-personal-fact")
        self.assertNotIn("saved-personal-fact", self.output.getvalue())

    def test_f8_repeat_and_unrelated_keys_keep_existing_behaviour(self):
        assistant = VoiceAssistant(Mock(), Mock(), Mock(), Mock())
        assistant._keyboard = Mock()
        f8 = assistant._keyboard.Key.f8
        assistant._on_key_press("a")
        self.assertTrue(assistant._events.empty())
        for _ in range(10): assistant._on_key_press(f8)
        self.assertEqual(assistant._events.qsize(), 1)
        self.assertEqual(assistant._events.get_nowait()[0], "pressed")
        assistant._on_key_release(f8)
        self.assertEqual(assistant._events.get_nowait()[0], "released")
        self.assertFalse(assistant._f8_down)
