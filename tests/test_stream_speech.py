import io
import threading
import time
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

from grub.assistant import AssistantState, VoiceAssistant
from grub.audio import Recording
from grub.stream_speech import StreamSpeechError, StreamSpeechRequest
from grub.tts import SynthesizedAudio


def packet(text="", **fields):
    return {"message": {"content": text}, "done": False, **fields}


class StreamSpeechTests(unittest.TestCase):
    def setUp(self):
        # Queue ordering tests use text as fake audio; padding has numeric tests.
        pause = patch("grub.stream_speech.prepend_pause", side_effect=lambda audio: audio)
        pause.start()
        self.addCleanup(pause.stop)
        self.request = StreamSpeechRequest(time.perf_counter())
        self.llm, self.tts, self.playback = Mock(), Mock(), Mock()
        self.messages = [{"role": "user", "content": "Вопрос"}]
        self.tts.synthesize.side_effect = lambda text: SynthesizedAudio(text, 24_000, 0)
        self.playback.play.side_effect = self.play

    def play(self, samples, rate, *, cancel, on_started, on_first_audio):
        if on_started:
            on_started()
        on_first_audio()
        return not cancel.is_set()

    def run_pipeline(self, on_text=None):
        return self.request.run(
            self.llm, self.messages, self.tts, self.playback, on_text=on_text or Mock(),
        )

    def test_overlap_order_flush_and_statistics(self):
        first_playing = threading.Event()
        second_synthesized = threading.Event()

        def stream(_messages):
            yield packet("Первое. ")
            self.assertTrue(first_playing.wait(2))
            yield packet("Второе. Остаток")
            yield packet(done=True)

        def synthesize(text):
            if text.strip() == "Второе.":
                second_synthesized.set()
            return SynthesizedAudio(text, 24_000, 0)

        def play(audio, rate, **kwargs):
            if audio == "Первое.":
                first_playing.set()
                self.assertTrue(second_synthesized.wait(2))
            return self.play(audio, rate, **kwargs)

        self.llm.chat_messages_stream.side_effect = stream
        self.tts.synthesize.side_effect = synthesize
        self.playback.play.side_effect = play
        printed = Mock()
        self.assertEqual(self.run_pipeline(printed), "Первое. Второе. Остаток")
        self.llm.chat_messages_stream.assert_called_once_with(self.messages)
        self.assertEqual([call.args[0].strip() for call in self.playback.play.call_args_list],
                         ["Первое.", "Второе.", "Остаток"])
        self.assertEqual([call.args[0] for call in printed.call_args_list], ["Первое. ", "Второе. Остаток"])
        self.assertEqual(self.request.text_queue.maxsize, 3)
        self.assertEqual(self.request.audio_queue.maxsize, 1)
        self.assertEqual(set(self.request.timings()),
                         {"first_text", "first_sentence", "first_audio", "first_output", "llm_done"})

    def test_cancellation_releases_full_queue_and_closes_generator_in_owner(self):
        closed = threading.Event()
        playing = threading.Event()
        reached_backpressure = threading.Event()

        def stream(_messages):
            try:
                yield packet("Первое. " * 50)
                self.fail("The generator should close before another read")
            finally:
                self.assertEqual(threading.current_thread().name, "grub-stream-llm")
                closed.set()

        def play(*args, **kwargs):
            playing.set()
            return not self.request.cancel.wait(2)

        original_put = self.request._put

        def observe_put(channel, item):
            if channel is self.request.text_queue and channel.full():
                reached_backpressure.set()
            original_put(channel, item)

        self.request._put = observe_put
        self.llm.chat_messages_stream.side_effect = stream
        self.playback.play.side_effect = play
        results = []
        thread = threading.Thread(target=lambda: results.append(self.run_pipeline()), daemon=True)
        thread.start()
        try:
            self.assertTrue(playing.wait(2))
            self.assertTrue(reached_backpressure.wait(2))
        finally:
            self.request.cancel.set()
            thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertTrue(closed.is_set())
        self.assertEqual(results, [None])
        self.playback.play.assert_called_once()

    def test_errors_end_all_stages(self):
        for stage in ("llm", "tts", "playback"):
            with self.subTest(stage=stage):
                self.setUp()
                self.llm.chat_messages_stream.return_value = (p for p in (packet("Текст. "), packet(done=True)))
                mock = {"llm": self.llm.chat_messages_stream,
                        "tts": self.tts.synthesize, "playback": self.playback.play}[stage]
                mock.side_effect = RuntimeError("failed")
                with self.assertRaisesRegex(StreamSpeechError, f"{stage}: failed"):
                    self.run_pipeline()
                self.assertTrue(self.request.cancel.is_set())

    def test_tool_calls_and_thinking_are_never_spoken(self):
        self.llm.chat_messages_stream.return_value = (
            p for p in (
                {"message": {"thinking": "private"}},
                {"message": {"content": "Готово.", "tool_calls": [{"function": {"name": "tool"}}]}},
            )
        )
        printed = Mock()
        with self.assertRaisesRegex(StreamSpeechError, "Unexpected tool call"):
            self.run_pipeline(printed)
        printed.assert_not_called()
        self.tts.synthesize.assert_not_called()

    def test_assistant_retains_successful_history_and_ignores_agent(self):
        self.llm.history_turns = 1
        self.llm.chat_messages_stream.side_effect = lambda _: (
            p for p in (packet("Ответ."), packet(done=True))
        )
        stt, agent = Mock(), Mock()
        stt.transcribe.return_value = ("Вопрос", 0.01)
        assistant = VoiceAssistant(Mock(), stt, self.llm, agent,
                                   tts=self.tts, playback=self.playback, stream_speech=True)
        with self.assertLogs("grub", level="DEBUG") as output:
            for _ in range(2):
                assistant.process_recording(Recording([0.0], 1.0))
        self.assertEqual(len(self.llm.chat_messages_stream.call_args.args[0]), 3)
        self.assertEqual(len(assistant._stream_history), 2)
        self.assertIn("stt_done=", "\n".join(output.output))
        agent.run.assert_not_called()

    def test_f8_cancels_during_processing_before_first_sound(self):
        assistant = VoiceAssistant(Mock(), Mock(), self.llm, Mock(), stream_speech=True)
        assistant._keyboard = Mock()
        assistant._state = AssistantState.PROCESSING
        assistant._speech_cancel = self.request.cancel
        assistant._on_key_press(assistant._keyboard.Key.f8)
        self.assertTrue(self.request.cancel.is_set())
        self.assertEqual(assistant._events.get_nowait()[0], "interrupt_speech")

    def test_cancellation_waits_for_inflight_synthesis_before_request_returns(self):
        started = threading.Event()
        release = threading.Event()
        returned = threading.Event()

        def synthesize(text):
            started.set()
            release.wait(2)
            return SynthesizedAudio(text, 24_000, 0)

        self.tts.synthesize.side_effect = synthesize
        self.llm.chat_messages_stream.return_value = (
            p for p in (packet("Ответ. "), packet(done=True))
        )

        def run():
            self.run_pipeline()
            returned.set()

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        try:
            self.assertTrue(started.wait(2))
            self.request.cancel.set()
            self.assertFalse(returned.is_set())
        finally:
            release.set()
            worker.join(2)
        self.assertTrue(returned.is_set())
        self.playback.play.assert_not_called()
