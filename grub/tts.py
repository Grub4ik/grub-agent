"""Local CPU text-to-speech using the installed Kitten TTS 2 Mini INT8 model."""

from __future__ import annotations

import os
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path


KITTEN_MODEL_ID = "KittenML/kitten-tts-2-mini"
KITTEN_VOICES = ("Dmitri",)
SUPPORTED_VOICES = KITTEN_VOICES
SUPPORTED_DEVICES = ("cpu",)
SUPPORTED_LANGUAGES = ("ru", "en")
SAMPLE_RATE = 24_000
AUDIO_GAP_SECONDS = 0.060  # Only artificial silence; cap10 and natural speech are untouched.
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


def prepend_pause(audio: SynthesizedAudio) -> SynthesizedAudio:
    """One gap before a subsequent queued fragment; no speech is trimmed."""
    if AUDIO_GAP_SECONDS <= 0:
        return audio
    import numpy as np
    gap = np.zeros(int(audio.sample_rate * AUDIO_GAP_SECONDS), dtype=np.float32)
    return SynthesizedAudio(
        np.concatenate((gap, np.asarray(audio.samples, dtype=np.float32).reshape(-1))),
        audio.sample_rate, audio.synthesis_seconds,
    )


def clean_for_speech(text: str) -> str:
    """Remove Markdown and control/symbol characters while retaining words."""
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    # Strip paired formula delimiters, not currency ($50) or shell names ($HOME).
    text = re.sub(r"\$\$(.+?)\$\$", r"\1", text, flags=re.DOTALL)
    text = re.sub(r"(?<![\\$])\$(?![\s$])(.+?)(?<!\s)\$(?![\w$])", r"\1", text, flags=re.DOTALL)
    text = re.sub(r"\\\((.*?)\\\)|\\\[(.*?)\\\]", lambda match: match[1] or match[2] or "", text, flags=re.DOTALL)
    # A small presentation cleanup, not a general TeX/math normalizer.
    # Do not interpret a path such as C:\rightarrow as a formula command.
    text = re.sub(r"(?<![\w:\\])\\(?:longrightarrow|rightarrow)\b|→", ", затем ", text)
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
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"\s+([,;:!?])", r"\1", text)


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
        directory = Path.home() / ".local/share/grub-agent/models/kitten-mini-cap10"
    if not (directory / "config.json").is_file():
        raise TTSError(f"В каталоге Kitten нет config.json: {directory}")
    return directory


class SpeechSynthesizer:
    """Load the selected local CPU TTS model once and reuse it for replies."""

    def __init__(
        self,
        voice: str | None = None,
        device: str = "cpu",
        language: str = "ru",
        *,
        kitten_model_dir: str | Path | None = None,
    ) -> None:
        if device not in SUPPORTED_DEVICES:
            raise ValueError(f"Unsupported TTS device {device!r}; choose from {SUPPORTED_DEVICES}.")

        voice = voice or "Dmitri"
        if voice not in KITTEN_VOICES:
            raise ValueError(
                f"Voice {voice!r} is not supported; choose from {SUPPORTED_VOICES}."
            )
        if language not in SUPPORTED_LANGUAGES:
            raise ValueError(f"Unsupported TTS language {language!r}; choose from {SUPPORTED_LANGUAGES}.")

        self.engine = "kitten"
        self.voice = voice
        self.device = device
        self.language = language
        self.kitten_model_dir = kitten_model_dir
        self.MODEL_ID = KITTEN_MODEL_ID
        self._model = None
        self._sample_rate = SAMPLE_RATE

    def load(self) -> float:
        """Load the selected model once and return its wall-clock load time."""
        if self._model is not None:
            return 0.0
        started = time.perf_counter()
        try:
            from kittenml import KittenTTS
        except ImportError as exc:
            raise TTSError("kittenml is not installed. Install project requirements.") from exc
        try:
            directory = _kitten_directory(self.kitten_model_dir)
            model = KittenTTS(str(directory), backend="onnx", weights="int8", device="cpu")
            model._session(self.language)
            _, voice_key = model.resolve_voice(self.voice, self.language)
            model._pack(self.language, voice_key)
            model.phonemize("Проверка загрузки модели.", language=self.language)
            sample_rate = int(model.sample_rate)
        except TTSError:
            raise
        except Exception as exc:
            raise TTSError(f"Could not load {self.engine} TTS model {self.MODEL_ID}: {exc}") from exc

        self._model = model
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
        try:
            for chunk in chunks:
                # SDK generate() inserts its own fixed 150 ms silence. Collect
                # its unjoined parts instead; this remains a blocking TTS call.
                for audio in self._model.generate_stream(chunk, voice=self.voice, language=self.language):
                    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
                    if audio.size:
                        if outputs:
                            outputs.append(np.zeros(int(self._sample_rate * AUDIO_GAP_SECONDS), dtype=np.float32))
                        outputs.append(audio)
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
