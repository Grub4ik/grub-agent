from __future__ import annotations

import sys
import tempfile
from pathlib import Path
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np

from grub.tts import AUDIO_GAP_SECONDS, SAMPLE_RATE, SpeechSynthesizer, SynthesizedAudio, TTSError, clean_for_speech, prepend_pause

PHRASE = "Я нашёл SmartLED в Local Network. IP-адрес: 192.168.0.42. Python 3.12"


class FakeKitten:
    sample_rate = 24_000
    weights = "int8"

    def __init__(self, *args, **kwargs):
        self.generate_stream = Mock(side_effect=lambda *a, **k: iter([np.array([.1, -.1], dtype=np.float32)]))
        self._session = Mock(return_value=types.SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"]))
        self.resolve_voice = Mock(return_value=("Dmitri", "dmitri"))
        self._pack = Mock()
        self.phonemize = Mock()


class SpeechSynthesizerTests(unittest.TestCase):
    def test_loads_local_int8_cpu_once_and_synthesizes_at_real_rate(self):
        model = FakeKitten()
        kitten_class = Mock(return_value=model)
        with tempfile.TemporaryDirectory() as model_dir:
            Path(model_dir, "config.json").write_text("{}")
            synthesizer = SpeechSynthesizer(kitten_model_dir=model_dir)
            with patch.dict(sys.modules, {"kittenml": types.SimpleNamespace(KittenTTS=kitten_class)}):
                self.assertGreaterEqual(synthesizer.load(), 0)
                self.assertEqual(synthesizer.load(), 0)
                audio = synthesizer.synthesize(PHRASE)
        kitten_class.assert_called_once_with(str(Path(model_dir).resolve()), backend="onnx", weights="int8", device="cpu")
        model.generate_stream.assert_called_once_with(PHRASE, voice="Dmitri", language="ru")
        self.assertEqual(audio.sample_rate, SAMPLE_RATE)
        self.assertAlmostEqual(audio.duration, 2 / SAMPLE_RATE)

    def test_one_gap_for_each_internal_and_outer_chunk_boundary_no_trimming(self):
        synth = SpeechSynthesizer()
        synth._model = FakeKitten()
        synth._sample_rate = 16000
        first = np.array([0, .1, .2, 0], dtype=np.float32)
        second = np.array([0, .3, 0], dtype=np.float32)
        third = np.array([.4, .5], dtype=np.float32)
        synth._model.generate_stream.side_effect = [iter([first, second]), iter([third])]
        with patch("grub.tts.split_text", return_value=["First.", "Second."]):
            audio = synth.synthesize(PHRASE)
        gap = np.zeros(960, dtype=np.float32)
        np.testing.assert_array_equal(audio.samples, np.concatenate([first, gap, second, gap, third]))
        self.assertEqual(AUDIO_GAP_SECONDS, .060)

    def test_single_chunk_unmodified_and_empty_parts_do_not_add_gaps(self):
        synth = SpeechSynthesizer()
        synth._model = FakeKitten()
        samples = np.array([0, .2, .4, 0], dtype=np.float32)
        synth._model.generate_stream.return_value = iter([[], samples, []])
        synth._model.generate_stream.side_effect = None
        np.testing.assert_array_equal(synth.synthesize(PHRASE).samples, samples)

    def test_zero_gap_disables_only_artificial_silence(self):
        synth = SpeechSynthesizer()
        synth._model = FakeKitten()
        synth._model.generate_stream.side_effect = lambda *a, **k: iter([[.1], [.2]])
        with patch("grub.tts.AUDIO_GAP_SECONDS", 0):
            audio = synth.synthesize(PHRASE)
            self.assertIs(prepend_pause(audio), audio)
        np.testing.assert_array_equal(audio.samples, np.array([.1, .2], dtype=np.float32))

    def test_prepend_pause_preserves_all_samples_and_uses_actual_rate(self):
        audio = SynthesizedAudio(np.array([0, .2, .3, 0], dtype=np.float32), 16000, .1)
        padded = prepend_pause(audio)
        self.assertEqual(len(padded.samples), len(audio.samples)+960)
        np.testing.assert_array_equal(padded.samples[:960], np.zeros(960))
        np.testing.assert_array_equal(padded.samples[960:], audio.samples)

    def test_empty_output_is_rejected(self):
        synth = SpeechSynthesizer()
        synth._model = FakeKitten()
        synth._model.generate_stream.side_effect = lambda *a, **k: iter([[]])
        with self.assertRaisesRegex(TTSError, "empty audio"):
            synth.synthesize(PHRASE)

    def test_default_uses_permanent_cap10_directory(self):
        from grub.tts import _kitten_directory
        with patch.dict("os.environ", {"GRUB_KITTEN_MODEL_DIR": ""}):
            with patch("pathlib.Path.is_file", return_value=True):
                directory = _kitten_directory(None)
        self.assertEqual(directory, Path.home() / ".local/share/grub-agent/models/kitten-mini-cap10")

    def test_model_path_override_does_not_fall_back_to_hub(self):
        from grub.tts import _kitten_directory
        with tempfile.TemporaryDirectory() as model_dir:
            with patch.dict("os.environ", {"GRUB_KITTEN_MODEL_DIR": model_dir}):
                with patch("huggingface_hub.try_to_load_from_cache") as lookup:
                    with self.assertRaisesRegex(TTSError, "config.json"):
                        _kitten_directory(None)
                lookup.assert_not_called()

    def test_markdown_and_links_cleaned_but_math_symbols_kept(self):
        text = clean_for_speech("[x](https://example.com) **2 + 2 = 4; ± 0.5**")
        self.assertIn("2 + 2 = 4; ± 0.5", text)
        self.assertNotIn("https://", text)

    def test_invalid_device_voice_language_rejected(self):
        for args, message in (({"device": "cuda"}, "device"), ({"voice": "Ryan"}, "Voice"), ({"language": "fr"}, "language")):
            with self.assertRaisesRegex(ValueError, message):
                SpeechSynthesizer(**args)

    def test_missing_package_has_actionable_error(self):
        with patch.dict(sys.modules, {"kittenml": None}):
            with self.assertRaisesRegex(TTSError, "kittenml is not installed"):
                SpeechSynthesizer().load()

    def test_latex_arrows_are_spoken_as_prose_without_markup(self):
        text = clean_for_speech(r'**Ток включен:** Ток идет по катушке $\rightarrow$ создается поле $\rightarrow$ сердечник намагничивается.')
        self.assertEqual(text, 'Ток включен: Ток идет по катушке, затем создается поле, затем сердечник намагничивается.')
        for char in '$\\*':
            self.assertNotIn(char, text)

    def test_formula_delimiters_preserve_equation_contents(self):
        self.assertEqual(clean_for_speech(r'$2 + 2 = 4$; $$U = I R$$; \(x = 2\); \[y = 3\]'),
                         '2 + 2 = 4; U = I R; x = 2; y = 3')

    def test_technical_paths_currency_and_versions_are_not_deleted(self):
        text = r'Цена $50 или $100. Переменная $HOME. Файл /home/grub/test.py, C:\Users\grub и C:\rightarrow. Дробь 1/2, Python 3.12 и IP 192.168.0.42.'
        self.assertEqual(clean_for_speech(text), text)

    def test_synthesis_receives_clean_text_not_formula_markup(self):
        synth = SpeechSynthesizer()
        synth._model = FakeKitten()
        synth.synthesize(r'Ток $\rightarrow$ поле. **Важно.**')
        synth._model.generate_stream.assert_called_once_with('Ток, затем поле. Важно.', voice='Dmitri', language='ru')

    def test_sentence_chunks_do_not_leave_markdown_or_arrow_delimiters(self):
        from grub.chunker import SentenceChunker
        raw = r'**Катушка.** Ток $\rightarrow$ поле. Следующий шаг.'
        chunker = SentenceChunker()
        parts = chunker.feed(raw) + chunker.flush()
        cleaned = [clean_for_speech(part) for part in parts]
        for text in cleaned:
            self.assertFalse(any(char in text for char in '$\\*'))
        self.assertIn('затем', ' '.join(cleaned))
