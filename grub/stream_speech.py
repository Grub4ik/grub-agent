"""Request-local pipeline for tool-free streaming dialogue and speech."""

from __future__ import annotations

import queue
import logging
import threading
import time
from collections.abc import Callable
from contextlib import closing

from .logging_config import bind_log_context

from .chunker import SentenceChunker
from .llm import OllamaClient, OllamaError
from .playback import AudioPlayback
from .tts import SpeechSynthesizer, SynthesizedAudio, clean_for_speech, prepend_pause


_END = object()
_POLL_SECONDS = 0.05


class StreamSpeechError(RuntimeError):
    """One of the streaming stages failed."""


class StreamSpeechRequest:
    def __init__(self, started_at: float) -> None:
        self.started_at = started_at
        self.cancel = threading.Event()
        self.text_queue: queue.Queue = queue.Queue(maxsize=3)
        self.audio_queue: queue.Queue = queue.Queue(maxsize=1)
        self._timings: dict[str, float] = {}
        self._timings_lock = threading.Lock()

    def mark(self, stage: str) -> None:
        with self._timings_lock:
            first = stage not in self._timings
            self._timings.setdefault(stage, time.perf_counter() - self.started_at)
            elapsed = self._timings[stage]
        if first:
            logging.getLogger("grub.pipeline").debug("Stage %s=%.3fs", stage, elapsed)
            if stage == "first_output":
                logging.getLogger("grub.playback").info("First audio latency=%.3fs", elapsed)

    def timings(self) -> dict[str, float]:
        with self._timings_lock:
            return dict(self._timings)

    def _put(self, channel: queue.Queue, item: object) -> None:
        while not self.cancel.is_set():
            try:
                channel.put(item, timeout=_POLL_SECONDS)
                return
            except queue.Full:
                continue

    def _items(self, channel: queue.Queue):
        while not self.cancel.is_set():
            try:
                item = channel.get(timeout=_POLL_SECONDS)
            except queue.Empty:
                continue
            if item is _END or self.cancel.is_set():
                return
            yield item

    def run(
        self,
        llm: OllamaClient,
        messages: list[dict[str, str]],
        tts: SpeechSynthesizer | None,
        playback: AudioPlayback,
        *,
        on_text: Callable[[str], None],
        on_playback_started: Callable[[], None] | None = None,
        final_text: Callable[[], str] | None = None,
    ) -> str | None:
        """Return a complete turn, or None if cancelled; join before reusing TTS."""
        parts: list[str] = []
        errors: queue.SimpleQueue[tuple[str, Exception]] = queue.SimpleQueue()

        def publish(fragments: list[str]) -> None:
            for fragment in fragments:
                if fragment.strip() and not self.cancel.is_set():
                    self.mark("first_sentence")
                    self._put(self.text_queue, fragment)

        def generate() -> None:
            chunker = SentenceChunker()
            if final_text is not None:
                text = final_text()
                self.mark("llm_done")
                if text and not self.cancel.is_set():
                    self.mark("first_text")
                    parts.append(text)
                    on_text(text)
                    publish(chunker.feed(text))
                    publish(chunker.flush())
                self._put(self.text_queue, _END)
                return
            # The producer owns the generator, including close after a blocked
            # read returns. F8 only sets an Event from the coordinator.
            with closing(llm.chat_messages_stream(messages)) as stream:
                for packet in stream:
                    if self.cancel.is_set():
                        return
                    message = packet.get("message") or {}
                    if not isinstance(message, dict):
                        raise OllamaError("Invalid message in Ollama stream.")
                    if message.get("tool_calls"):
                        raise OllamaError("Unexpected tool call in tool-free streaming mode.")
                    if packet.get("done") is True:
                        self.mark("llm_done")
                    text = message.get("content") or ""
                    if not isinstance(text, str):
                        raise OllamaError("Invalid content in Ollama stream.")
                    if text:
                        self.mark("first_text")
                        parts.append(text)
                        on_text(text)
                        publish(chunker.feed(text))
                    if packet.get("done") is True:
                        publish(chunker.flush())
                        self._put(self.text_queue, _END)
                        return
                    if self.cancel.is_set():
                        return
            raise OllamaError("Ollama stream ended before done=true.")

        def synthesize() -> None:
            for fragment in self._items(self.text_queue):
                if tts is None or not clean_for_speech(fragment):
                    continue
                audio = tts.synthesize(fragment)
                if not self.cancel.is_set():
                    self.mark("first_audio")
                    self._put(self.audio_queue, audio)
            self._put(self.audio_queue, _END)

        def play() -> None:
            first = True
            for audio in self._items(self.audio_queue):
                assert isinstance(audio, SynthesizedAudio)
                if not first:
                    audio = prepend_pause(audio)
                if not playback.play(
                    audio.samples, audio.sample_rate, cancel=self.cancel,
                    on_started=on_playback_started,
                    on_first_audio=lambda: self.mark("first_output"),
                ):
                    self.cancel.set()
                    return
                first = False

        def run_stage(name: str, stage: Callable[[], None]) -> None:
            try:
                if not self.cancel.is_set():
                    stage()
            except Exception as exc:
                if not self.cancel.is_set():
                    logging.getLogger("grub.pipeline").error("Stage %s failed (%s)", name, type(exc).__name__, exc_info=True)
                    errors.put((name, exc))
                self.cancel.set()

        workers = []
        try:
            for name, stage in (("playback", play), ("tts", synthesize), ("llm", generate)):
                worker = threading.Thread(
                    target=bind_log_context(run_stage), args=(name, stage), name=f"grub-stream-{name}", daemon=True,
                )
                worker.start()
                workers.append(worker)
            for worker in workers:
                while worker.is_alive():
                    worker.join(timeout=_POLL_SECONDS)
        except BaseException:
            self.cancel.set()
            playback.stop()
            for worker in workers:
                worker.join()
            raise

        if not errors.empty():
            name, error = errors.get_nowait()
            raise StreamSpeechError(f"{name}: {error}") from error
        return None if self.cancel.is_set() else "".join(parts)
