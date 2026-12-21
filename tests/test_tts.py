from __future__ import annotations

import sys
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np

from grub.tts import SAMPLE_RATE, SpeechSynthesizer, TTSError, clean_for_speech


PHRASE = "Я нашёл SmartLED в Local Network. IP-адрес: 192.168.0.42. Python 3.12"


class FakeKitten:
    sample_rate = 24_000
    weights = "int8"

    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs
        self.generate = Mock(return_value=np.array([0.1, -0.1], dtype=np.float32))
        self._session = Mock(return_value=types.SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"]))
        self.resolve_voice = Mock(return_value=("Dmitri", "dmitri"))
        self._pack = Mock()
        self.phonemize = Mock()


class FakeSupertonic:
    sample_rate = 44_100

    def __init__(self, **kwargs):
        self.style = object()
        self.get_voice_style = Mock(return_value=self.style)
        self.synthesize = Mock(return_value=(np.array([[0.1, -0.1]], dtype=np.float32), np.array([0.01])))


class SpeechSynthesizerTests(unittest.TestCase):
    def test_default_loads_kitten_int8_cpu_once_and_synthesizes_at_24khz(self):
        model = FakeKitten()
        kitten_class = Mock(return_value=model)
        module = types.ModuleType("kittenml")
        module.KittenTTS = kitten_class
        synthesizer = SpeechSynthesizer()

        with patch.dict(sys.modules, {"kittenml": module}):
            first_load = synthesizer.load()
            second_load = synthesizer.load()
            audio = synthesizer.synthesize(PHRASE)

        kitten_class.assert_called_once_with(
            "KittenML/kitten-tts-2-mini", backend="onnx", weights="int8", device="cpu"
        )
        model.generate.assert_called_once_with(PHRASE, voice="Dmitri", language="ru")
        self.assertGreaterEqual(first_load, 0.0)
        self.assertEqual(second_load, 0.0)
        self.assertEqual(audio.sample_rate, SAMPLE_RATE)
        self.assertAlmostEqual(audio.duration, 2 / SAMPLE_RATE)

    def test_supertonic_remains_available_as_alternative(self):
        model = FakeSupertonic()
        module = types.ModuleType("supertonic")
        module.TTS = Mock(return_value=model)
        synthesizer = SpeechSynthesizer(engine="supertonic", language="ru")

        with patch.dict(sys.modules, {"supertonic": module}):
            synthesizer.load()
            audio = synthesizer.synthesize(PHRASE)

        model.get_voice_style.assert_called_once_with(voice_name="M1")
        self.assertEqual(model.synthesize.call_args.kwargs["lang"], "ru")
        self.assertEqual(audio.sample_rate, 44_100)

    def test_markdown_and_links_are_cleaned_but_math_symbols_are_kept(self):
        text = clean_for_speech("[x](https://example.com) **2 + 2 = 4; ± 0.5**")
        self.assertIn("2 + 2 = 4; ± 0.5", text)
        self.assertNotIn("https://", text)

    def test_invalid_device_voice_and_language_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "device"):
            SpeechSynthesizer(device="cuda")
        with self.assertRaisesRegex(ValueError, "Voice"):
            SpeechSynthesizer(voice="Ryan")
        with self.assertRaisesRegex(ValueError, "language"):
            SpeechSynthesizer(language="fr")

    def test_missing_kitten_package_has_actionable_error(self):
        with patch.dict(sys.modules, {"kittenml": None}):
            with self.assertRaisesRegex(TTSError, "kittenml is not installed"):
                SpeechSynthesizer().load()


if __name__ == "__main__":
    unittest.main()
