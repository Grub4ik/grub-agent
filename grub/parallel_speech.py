"""Synthesize final-answer sentences while one consumer plays them in order."""

from __future__ import annotations

import queue
import logging
import re
import threading
from collections.abc import Callable, Iterator

from .logging_config import bind_log_context

from .playback import AudioPlayback, PlaybackError
from .tts import SpeechSynthesizer, SynthesizedAudio, clean_for_speech, prepend_pause

_END = object()
_BOUNDARY = re.compile(r"""[.!?…]+["'»”)]*(?=\s|$)""")
_ABBREVIATION = re.compile(
    r"\b(?:г|ул|д|им|рис|стр|см|напр|т|е|п|и|др|н|mr|mrs|dr|prof|vs|e\.g|i\.e)\.$",
    re.IGNORECASE,
)


def sentences(answer: str) -> Iterator[str]:
    text = clean_for_speech(answer)
    start = 0
    for match in _BOUNDARY.finditer(text):
        part = text[start:match.end()].strip()
        if match.group().startswith(".") and _ABBREVIATION.search(part.rstrip("\"'»”)")):
            continue
        yield part
        start = match.end()
    if tail := text[start:].strip():
        yield tail


def speak_in_parallel(
    answer: str,
    tts: SpeechSynthesizer,
    playback: AudioPlayback,
    cancel: threading.Event,
    on_first_audio: Callable[[], None],
) -> None:
    """Produce audio on the calling thread, with one fragment buffered."""
    audio_queue: queue.Queue[SynthesizedAudio | object] = queue.Queue(maxsize=1)
    errors: queue.SimpleQueue[Exception] = queue.SimpleQueue()

    def enqueue(item: SynthesizedAudio | object) -> None:
        while not cancel.is_set():
            try:
                audio_queue.put(item, timeout=0.05)
                return
            except queue.Full:
                continue

    def consume() -> None:
        first = True
        try:
            while not cancel.is_set():
                try:
                    audio = audio_queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                if audio is _END or cancel.is_set():
                    return
                assert isinstance(audio, SynthesizedAudio)
                if not first:
                    audio = prepend_pause(audio)
                if not playback.play(
                    audio.samples, audio.sample_rate, cancel=cancel,
                    on_first_audio=on_first_audio if first else None,
                ):
                    cancel.set()
                    return
                first = False
        except Exception as exc:
            logging.getLogger("grub.playback").error("Playback worker failed (%s)", type(exc).__name__, exc_info=True)
            errors.put(exc)
            cancel.set()

    player = threading.Thread(target=bind_log_context(consume), name="grub-fragment-playback", daemon=True)
    player.start()
    try:
        for sentence in sentences(answer):
            if cancel.is_set():
                break
            enqueue(tts.synthesize(sentence))
        enqueue(_END)
        # Do not allow a new request to use the output before this one closes it.
        player.join()
    except BaseException:
        cancel.set()
        playback.stop()
        player.join()
        raise
    if not errors.empty():
        raise PlaybackError(f"Fragment playback failed: {errors.get_nowait()}")
