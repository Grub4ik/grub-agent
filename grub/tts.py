"""Local CPU text-to-speech using Kitten TTS 2 Mini or Supertonic 3."""

from __future__ import annotations

import os
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path


SUPERTONIC_MODEL_ID = "supertonic-3"
KITTEN_MODEL_ID = "KittenML/kitten-tts-2-mini"
SUPPORTED_ENGINES = ("kitten", "supertonic")
SUPERTONIC_VOICES = ("M1", "M2", "M3", "M4", "M5", "F1", "F2", "F3", "F4", "F5")
KITTEN_VOICES = ("Dmitri",)
SUPPORTED_VOICES = SUPERTONIC_VOICES + KITTEN_VOICES
SUPPORTED_DEVICES = ("cpu",)
SUPPORTED_LANGUAGES = ("na", "ru", "en")
SAMPLE_RATE = 24_000
_AUDIO_TRIM_SECONDS = 0  # Kitten only. Set to 0.0 to disable.
_AUDIO_GAP_SECONDS = 0.12
_MAX_CHUNK_CHARS = 300


class TTSError(RuntimeError):
    """Raised when a configured TTS engine cannot load or synthesize speech."""


@dataclass(frozen=True)
class SynthesizedAudio:
    samples: object
    sample_rate: int
    synthesis_seconds: float

    @property
    def duration(self) -> float:
        return len(self.samples) / self.sample_rate


def clean_for_speech(text: str) -> str:
    """Remove Markdown and control/symbol characters while retaining words."""
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"!?\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*>\s?", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*\d+[.)]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"[*_~]{1,3}", "", text)
    text = "".join(
        char
        # Keep mathematical/symbol characters such as +, =, >, % and ±.
        if char.isprintable() and unicodedata.category(char)[0] != "C"
        else " "
        for char in text
    )
    return re.sub(r"\s+", " ", text).strip()


def split_text(text: str, max_chars: int = _MAX_CHUNK_CHARS) -> list[str]:
    """Split long text near sentence boundaries, then at whitespace if needed."""
    if len(text) <= max_chars:
        return [text] if text else []
    sentences = re.split(r"(?<=[.!?…])\s+", text)
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        sentence = sentence.strip()
        while len(sentence) > max_chars:
            boundary = sentence.rfind(" ", 0, max_chars + 1)
            if boundary <= 0:
                boundary = max_chars
            part, sentence = sentence[:boundary].strip(), sentence[boundary:].strip()
            if current:
                chunks.append(current)
                current = ""
            if part:
                chunks.append(part)
        if not sentence:
            continue
        if current and len(current) + 1 + len(sentence) > max_chars:
            chunks.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks


def _kitten_directory(configured: str | Path | None) -> Path:
    if configured is None:
        override = os.environ.get("GRUB_KITTEN_MODEL_DIR")
        configured = Path(override) if override else None
    if configured is not None:
        directory = Path(configured).expanduser().resolve()
    else:
        from huggingface_hub import try_to_load_from_cache

        # A local installation may contain only the files for INT8 and the
        # selected language, so a full repository snapshot is unnecessary.
        cached_config = try_to_load_from_cache(KITTEN_MODEL_ID, "config.json")
        if not isinstance(cached_config, str):
            raise TTSError(
                "Локальная модель Kitten не найдена в кэше. "
                "Укажите каталог установленной модели через --kitten-model-dir или GRUB_KITTEN_MODEL_DIR."
            )
        directory = Path(cached_config).parent.resolve()
    if not (directory / "config.json").is_file():
        raise TTSError(f"В каталоге Kitten нет config.json: {directory}")
    return directory


class SpeechSynthesizer:
    """Load the selected local CPU TTS model once and reuse it for replies."""

    def __init__(
        self,
        voice: str | None = None,
        device: str = "cpu",
        engine: str = "kitten",
        language: str = "ru",
        *,
        kitten_model_dir: str | Path | None = None,
    ) -> None:
        if engine not in SUPPORTED_ENGINES:
            raise ValueError(f"Unsupported TTS engine {engine!r}; choose from {SUPPORTED_ENGINES}.")
        if device not in SUPPORTED_DEVICES:
            raise ValueError(f"Unsupported TTS device {device!r}; choose from {SUPPORTED_DEVICES}.")

        voice = voice or ("Dmitri" if engine == "kitten" else "M1")
        valid_voices = KITTEN_VOICES if engine == "kitten" else SUPERTONIC_VOICES
        if voice not in valid_voices:
            raise ValueError(
                f"Voice {voice!r} is not supported; choose from {SUPPORTED_VOICES}."
            )
        if language not in SUPPORTED_LANGUAGES:
            raise ValueError(f"Unsupported TTS language {language!r}; choose from {SUPPORTED_LANGUAGES}.")

        self.engine = engine
        self.voice = voice
        self.device = device
        self.language = language
        self.kitten_model_dir = kitten_model_dir
        self.MODEL_ID = KITTEN_MODEL_ID if engine == "kitten" else SUPERTONIC_MODEL_ID
        self._model = None
        self._voice_style = None
        self._sample_rate = SAMPLE_RATE

    def load(self) -> float:
        """Load the selected model once and return its wall-clock load time."""
        if self._model is not None:
            return 0.0
        started = time.perf_counter()
        try:
            if self.engine == "kitten":
                from kittenml import KittenTTS
            else:
                from supertonic import TTS
        except ImportError as exc:
            package = "kittenml" if self.engine == "kitten" else "supertonic"
            raise TTSError(f"{package} is not installed. Install project requirements.") from exc
        try:
            if self.engine == "kitten":
                directory = _kitten_directory(self.kitten_model_dir)
                model = KittenTTS(str(directory), backend="onnx", weights="int8", device="cpu")
                # Kitten initializes these lazily. Touch them here so startup
                # includes model/session and selected-language voice setup.
                model._session(self.language)
                _, voice_key = model.resolve_voice(self.voice, self.language)
                model._pack(self.language, voice_key)
                model.phonemize("Проверка загрузки модели.", language=self.language)
                sample_rate = int(model.sample_rate)
                voice_style = None
            else:
                model = TTS(model=self.MODEL_ID, auto_download=True)
                voice_style = model.get_voice_style(voice_name=self.voice)
                sample_rate = int(getattr(model, "sample_rate", 44_100))
        except TTSError:
            raise
        except Exception as exc:
            raise TTSError(f"Could not load {self.engine} TTS model {self.MODEL_ID}: {exc}") from exc

        self._model = model
        self._voice_style = voice_style
        self._sample_rate = sample_rate
        return time.perf_counter() - started

    def synthesize(self, text: str) -> SynthesizedAudio:
        """Synthesize the cleaned answer and return mono float samples."""
        if self._model is None:
            raise TTSError("TTS model has not been loaded.")
        chunks = split_text(clean_for_speech(text))
        if not chunks:
            raise TTSError("There is no text to synthesize.")

        np = __import__("numpy")
        started = time.perf_counter()
        outputs = []
        trim_samples = int(self._sample_rate * _AUDIO_TRIM_SECONDS) if self.engine == "kitten" else 0
        try:
            for index, chunk in enumerate(chunks):
                if self.engine == "kitten":
                    audio = self._model.generate(
                        chunk, voice=self.voice, language=self.language
                    )
                else:
                    audio, _duration = self._model.synthesize(
                        text=chunk,
                        voice_style=self._voice_style,
                        lang=self.language,
                        total_steps=8,
                    )
                audio = np.asarray(audio, dtype=np.float32).reshape(-1)
                if 0 < trim_samples < audio.size:
                    audio = audio[trim_samples:]
                if audio.size:
                    outputs.append(audio)
                if index + 1 < len(chunks):
                    outputs.append(np.zeros(int(self._sample_rate * _AUDIO_GAP_SECONDS), dtype=np.float32))
        except Exception as exc:
            raise TTSError(f"{self.engine} speech synthesis failed: {exc}") from exc

        if not outputs:
            raise TTSError(f"{self.engine} generated empty audio.")
        samples = np.concatenate(outputs)
        return SynthesizedAudio(
            samples=samples,
            sample_rate=self._sample_rate,
            synthesis_seconds=time.perf_counter() - started,
        )
