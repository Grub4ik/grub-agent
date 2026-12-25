import threading
import types
import unittest
from unittest.mock import Mock, patch

from grub.assistant import AssistantState, VoiceAssistant
from grub.parallel_speech import sentences, speak_in_parallel
from grub.playback import AudioPlayback, PlaybackError
from grub.tts import SynthesizedAudio, TTSError


class ParallelSpeechTests(unittest.TestCase):
    def test_sentence_boundaries(self):
        self.assertEqual(
            list(sentences("Проверь IP 192.168.0.42. Версия 3.12. Спроси, напр. в чате. Остаток")),
            ["Проверь IP 192.168.0.42.", "Версия 3.12.", "Спроси, напр. в чате.", "Остаток"],
        )

    @patch("grub.parallel_speech.prepend_pause", side_effect=lambda audio: audio)
    def test_synthesis_overlaps_playback_and_audio_stays_in_order(self, pause):
        playing = threading.Event()
        second_ready = threading.Event()
        first_audio = Mock()
        tts, playback = Mock(), Mock()

        def synthesize(text):
            if text == "Второе.":
                self.assertTrue(playing.wait(2))
                second_ready.set()
            return SynthesizedAudio(text, 24_000, 0)

        def play(samples, _rate, *, cancel, on_first_audio):
            if on_first_audio:
                on_first_audio()
            if samples == "Первое.":
                playing.set()
                self.assertTrue(second_ready.wait(2))
            return True

        tts.synthesize.side_effect = synthesize
        playback.play.side_effect = play
        speak_in_parallel("Первое. Второе. Третье.", tts, playback, threading.Event(), first_audio)
        self.assertEqual([call.args[0] for call in playback.play.call_args_list],
                         ["Первое.", "Второе.", "Третье."])
        first_audio.assert_called_once_with()

    def test_f8_between_fragments_discards_in_flight_synthesis(self):
        tts, playback = Mock(), Mock()
        first_played = threading.Event()
        assistant = VoiceAssistant(Mock(), Mock(), Mock(), Mock(), tts=tts,
                                   playback=playback, parallel_speech=True)
        assistant._keyboard = Mock()
        f8 = assistant._keyboard.Key.f8

        def play(*args, **kwargs):
            first_played.set()
            return True

        def synthesize(text):
            if text == "Второе.":
                self.assertTrue(first_played.wait(2))
                self.assertIs(assistant.state, AssistantState.SPEAKING)
                assistant._on_key_press(f8)
                self.assertEqual(assistant._events.get_nowait()[0], "interrupt_speech")
                assistant._interrupt_speech()
            return SynthesizedAudio(text, 24_000, 0)

        tts.synthesize.side_effect = synthesize
        playback.play.side_effect = play
        assistant._speak_fragments("Первое. Второе. Третье.", 0)
        playback.play.assert_called_once()
        playback.stop.assert_called_once_with()
        self.assertEqual(tts.synthesize.call_count, 2)
        self.assertIsNone(assistant._speech_cancel)

    def test_playback_error_releases_producer_even_with_more_sentences(self):
        tts, playback = Mock(), Mock()
        third_ready = threading.Event()

        def synthesize(text):
            if text == "Три.":
                third_ready.set()
            return SynthesizedAudio([0.1], 24_000, 0)

        def play(*args, **kwargs):
            self.assertTrue(third_ready.wait(2))
            raise OSError("output failed")

        tts.synthesize.side_effect = synthesize
        playback.play.side_effect = play
        cancel = threading.Event()
        with self.assertRaisesRegex(PlaybackError, "output failed"):
            speak_in_parallel("Один. Два. Три. Четыре.", tts, playback, cancel, Mock())
        self.assertTrue(cancel.is_set())

    def test_playback_reports_first_write_and_observes_cancel(self):
        playback = AudioPlayback(block_frames=128)
        cancel = threading.Event()
        stream = Mock()
        output = Mock()
        output.return_value = manager = unittest.mock.MagicMock()
        manager.__enter__.return_value = stream

        def first_block():
            self.assertEqual(stream.write.call_count, 1)
            cancel.set()

        with patch.dict("sys.modules", {"sounddevice": types.SimpleNamespace(OutputStream=output)}):
            self.assertFalse(playback.play(
                [0.1] * 400, 24_000, cancel=cancel, on_first_audio=first_block,
            ))
            self.assertFalse(playback.play([0.1] * 400, 24_000, cancel=cancel))
        output.assert_called_once()
        manager.__exit__.assert_called_once()
        self.assertFalse(playback.playing)

    def test_synthesis_error_releases_waiting_consumer(self):
        tts, playback = Mock(), Mock()
        tts.synthesize.side_effect = TTSError("synthesis failed")
        cancel = threading.Event()
        with self.assertRaisesRegex(TTSError, "synthesis failed"):
            speak_in_parallel("Ответ.", tts, playback, cancel, Mock())
        self.assertTrue(cancel.is_set())
        playback.play.assert_not_called()
