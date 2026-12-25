"""Final Kitten-only configuration, CLI and audio-boundary regression checks."""
import io
import logging
import sys
import threading
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
import main
from grub.parallel_speech import speak_in_parallel
from grub.stream_speech import StreamSpeechRequest
from grub.tts import AUDIO_GAP_SECONDS, SynthesizedAudio


class CleanupTests(unittest.TestCase):
    def test_cli_defaults_and_removed_engine_selection(self):
        args = main._parser().parse_args([])
        self.assertEqual(args.tts_language, "ru")
        self.assertEqual(args.tts_device, "cpu")
        self.assertNotIn("tts_engine", vars(args))
        self.assertEqual(main._parser().parse_args(["--voice", "Dmitri"]).voice, "Dmitri")

    def test_normal_and_debug_startup_dispatch(self):
        root = logging.getLogger()
        handlers, level = root.handlers[:], root.level
        grub_level = logging.getLogger('grub').level
        try:
            for flags in ([], ["--debug"]):
                with self.subTest(flags=flags), patch.object(sys, "argv", ["main.py", *flags]), \
                     patch.object(main, "configure_cuda_library_path"), \
                     patch.object(main, "AudioCapture"), patch.object(main, "WhisperSTT"), \
                     patch.object(main, "OllamaClient"), patch.object(main, "FactMemory"), \
                     patch.object(main, "SmartLEDTools"), patch.object(main, "SpeechSynthesizer") as tts, \
                     patch.object(main, "VoiceAssistant") as assistant, patch('sys.stderr', io.StringIO()):
                    self.assertEqual(main.main(), 0)
                    assistant.return_value.run.assert_called_once()
                    self.assertEqual(logging.getLogger('grub').level, logging.DEBUG if flags else logging.INFO)
                    self.assertNotIn('engine', tts.call_args.kwargs)
        finally:
            root.handlers = handlers
            root.setLevel(level)
            logging.getLogger('grub').setLevel(grub_level)

    def check_parts(self, playback):
        parts = [call.args[0] for call in playback.play.call_args_list]
        self.assertEqual(len(parts), 2)
        np.testing.assert_array_equal(parts[0], np.full(5, .25, dtype=np.float32))
        gap = int(24000 * AUDIO_GAP_SECONDS)
        self.assertEqual(len(parts[1]), gap+5)
        np.testing.assert_array_equal(parts[1][:gap], np.zeros(gap))
        np.testing.assert_array_equal(parts[1][gap:], np.full(5, .5, dtype=np.float32))

    def voices(self):
        tts, playback = Mock(), Mock()
        tts.synthesize.side_effect = [SynthesizedAudio(np.full(5, .25, dtype=np.float32),24000,0),
                                      SynthesizedAudio(np.full(5, .5, dtype=np.float32),24000,0)]
        playback.play.return_value = True
        return tts, playback

    def test_parallel_speech_adds_gap_once_only_between_fragments(self):
        tts, playback = self.voices()
        speak_in_parallel("Первое. Второе.", tts, playback, threading.Event(), Mock())
        self.check_parts(playback)

    def test_default_and_stream_speech_add_gap_once_only_between_fragments(self):
        for agent_mode in (True, False):
            with self.subTest(agent_mode=agent_mode):
                tts, playback = self.voices()
                llm = Mock()
                llm.chat_messages_stream.return_value = (packet for packet in [
                    {"message":{"content":"Первое. Второе."}}, {"done":True},
                ])
                request=StreamSpeechRequest(time.perf_counter())
                request.run(llm, [], tts, playback, on_text=Mock(),
                            final_text=(lambda:"Первое. Второе.") if agent_mode else None)
                self.check_parts(playback)
