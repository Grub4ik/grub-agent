#!/usr/bin/env python3
"""Run Grub Agent from the project root."""

from __future__ import annotations

import argparse
from functools import partial
import os
import logging
import sys

from grub.logging_config import configure_logging, request_context, mark_private

from grub.agent import AgentCore, ToolExecutor, ToolRegistry
from grub.audio import AudioCapture, AudioError
from grub.assistant import STREAM_SYSTEM_PROMPT, SYSTEM_PROMPT, VoiceAssistant
from grub.feedback import FeedbackManager
from grub.llm import OllamaClient, OllamaError
from grub.memory import FactMemory, MemoryError
from grub.playback import AudioPlayback
from grub.stt import STTError, WhisperSTT, configure_cuda_library_path
from grub.tools import (
    CALCULATE_SUM_SCHEMA,
    CURRENT_TIME_SCHEMA,
    SMARTLED_DISCOVERY_SCHEMA,
    SMARTLED_RAINBOW_SCHEMA,
    SMARTLED_STATIC_SCHEMA,
    SMARTLED_EMPTY_SCHEMA,
    SYSTEM_INFO_SCHEMA,
    YOUTUBE_PLAY_SCHEMA,
    WEB_SEARCH_SCHEMA,
    MEMORY_UPDATE_SCHEMA, update_memory,
    SmartLEDTools,
    calculate_sum,
    get_current_time,
    get_system_info,
    play_youtube_video,
    web_search,
)
from grub.tools.smartled import SMARTLED_SPECTRUM_SCHEMA, SMARTLED_EFFECT_SCHEMA
from grub.tools.playlists import PLAY_PLAYLIST_SCHEMA, STOP_MUSIC_SCHEMA, PlaylistTools
from grub.tools.work_protocol import WORK_PROTOCOL_SCHEMA, WorkProtocol
from grub.tts import (
    SUPPORTED_DEVICES,
    SUPPORTED_LANGUAGES,
    SUPPORTED_VOICES,
    SpeechSynthesizer,
)


def _int_env(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(os.environ.get(name, default))
    except (TypeError, ValueError):
        value = default
    return max(minimum, min(maximum, value))


def _choice_env(name: str, choices: tuple[str, ...], default: str | None) -> str | None:
    value = os.environ.get(name)
    return value if value in choices else default


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local Grub voice assistant")
    parser.add_argument("--debug", action="store_true", help="show detailed logs with request IDs and tracebacks")
    parser.add_argument("--no-tts", action="store_true", help="disable speech synthesis")
    parser.add_argument("--kitten-model-dir", help="directory containing the installed Kitten model")
    speech_mode = parser.add_mutually_exclusive_group()
    speech_mode.add_argument("--sequential-speech", action="store_true", help="synthesize the whole reply before playback")
    speech_mode.add_argument(
        "--parallel-speech", action="store_true",
        help="experimentally synthesize the next sentence during playback",
    )
    speech_mode.add_argument(
        "--stream-speech", action="store_true",
        help="experimentally speak streaming replies in tool-free conversation mode",
    )
    parser.add_argument(
        "--voice",
        choices=SUPPORTED_VOICES,
        default=_choice_env("GRUB_TTS_VOICE", SUPPORTED_VOICES, None),
        help="Kitten TTS voice (Dmitri)",
    )
    parser.add_argument(
        "--tts-device",
        choices=SUPPORTED_DEVICES,
        default="cpu",
        help="TTS device; Kitten uses CPU ONNX Runtime",
    )
    parser.add_argument(
        "--tts-language",
        choices=SUPPORTED_LANGUAGES,
        default=_choice_env("GRUB_TTS_LANGUAGE", SUPPORTED_LANGUAGES, "ru"),
        help="TTS text language: ru (default) or en",
    )
    parser.add_argument(
        "--playback-device",
        type=int,
        default=None,
        help="sounddevice output device index",
    )
    parser.add_argument("--tts-volume", type=float, default=None, help="speech volume from 0.0 to 1.0")
    return parser


def main() -> int:
    try:
        args = _parser().parse_args()
        configure_logging(args.debug)
        configure_cuda_library_path()

        audio_device_value = os.environ.get("GRUB_AUDIO_DEVICE", "").strip()
        try:
            audio_device = int(audio_device_value) if audio_device_value else None
        except ValueError as exc:
            raise AudioError("GRUB_AUDIO_DEVICE должен быть номером аудиоустройства.") from exc

        feedback_device_value = os.environ.get("GRUB_FEEDBACK_DEVICE", "").strip()
        try:
            feedback_device = int(feedback_device_value) if feedback_device_value else None
        except ValueError as exc:
            raise AudioError("GRUB_FEEDBACK_DEVICE must be an output device number.") from exc

        playback_device = args.playback_device
        if playback_device is None:
            playback_device_value = os.environ.get("GRUB_PLAYBACK_DEVICE", "").strip()
            try:
                playback_device = int(playback_device_value) if playback_device_value else None
            except ValueError as exc:
                raise AudioError("GRUB_PLAYBACK_DEVICE must be an output device number.") from exc

        tts_volume = args.tts_volume
        if tts_volume is None:
            tts_volume = float(os.environ.get("GRUB_TTS_VOLUME", "1.0"))
        if not 0.0 <= tts_volume <= 1.0:
            raise ValueError("TTS volume must be between 0.0 and 1.0.")

        audio = AudioCapture(device=audio_device)
        stt = WhisperSTT(
            model_name=os.environ.get("GRUB_STT_MODEL", "small"),
            device=os.environ.get("GRUB_STT_DEVICE", "cuda"),
            compute_type=os.environ.get("GRUB_STT_COMPUTE_TYPE", "float16"),
            language=os.environ.get("GRUB_STT_LANGUAGE", "ru"),
        )
        llm = OllamaClient(
            model=os.environ.get("GRUB_MODEL", "gemma4:12b"),
            base_url=os.environ.get("GRUB_OLLAMA_URL", "http://localhost:11434"),
            system_prompt=STREAM_SYSTEM_PROMPT if args.stream_speech else SYSTEM_PROMPT,
            history_turns=_int_env("GRUB_HISTORY_TURNS", 10, 1, 50),
            timeout=float(os.environ.get("GRUB_OLLAMA_TIMEOUT", "120")),
            keep_alive=os.environ.get("GRUB_OLLAMA_KEEP_ALIVE", "10m"),
            num_ctx=_int_env("GRUB_OLLAMA_NUM_CTX", 8192, 512, 131072),
        )
        registry = ToolRegistry()
        smartled = SmartLEDTools()
        try:
            memory = FactMemory(path=os.environ.get("GRUB_MEMORY_PATH") or None,
                                auto=os.environ.get("GRUB_MEMORY_AUTO", "1") != "0")
        except (MemoryError, OSError, ValueError) as exc:
            memory = None
            with request_context():
                mark_private()
                logging.getLogger("grub.memory").warning("Memory disabled; check profile configuration (%s).", type(exc).__name__, exc_info=True)
        llm.memory = memory
        registry.register(
            name="get_system_info",
            description="Get the operating system name, release, and architecture.",
            parameters=SYSTEM_INFO_SCHEMA,
            handler=get_system_info,
            permission="read",
        )
        registry.register(
            name="calculate_sum",
            description="Add two integers and return their sum.",
            parameters=CALCULATE_SUM_SCHEMA,
            handler=calculate_sum,
            permission="read",
        )
        registry.register(
            name="discover_smartled",
            description="Find the configured SmartLED 2.0 among already paired Bluetooth devices. Does not connect, change lighting or pair devices.",
            parameters=SMARTLED_DISCOVERY_SCHEMA,
            handler=smartled.discover,
            permission="read",
        )
        registry.register(
            name="smartled_set_static",
            description=(
                "Set Bluetooth SmartLED to static RGB color using integer channels r, g, b from 0 to 255. "
                "Do not provide an address, channel, or command. "
                "Only a matching OK confirms execution; connect on demand and disconnect after success, preserving STATIC."
            ),
            parameters=SMARTLED_STATIC_SCHEMA,
            handler=smartled.set_static,
            permission="write",
        )
        registry.register(
            name="smartled_set_rainbow",
            description=(
                "Set Bluetooth SmartLED to autonomous rainbow mode. Provide interval in milliseconds, an integer from 100 to 3600000. "
                "Do not provide an address, channel, or command. Only matching OK confirms execution; disconnect after it, preserving RAINBOW."
            ),
            parameters=SMARTLED_RAINBOW_SCHEMA,
            handler=smartled.set_rainbow,
            permission="write",
        )
        for name, description, handler, permission in (
            ("smartled_connect", "Explicitly connect the configured Bluetooth SmartLED and verify PONG. Use only when the user asks to connect, ping or inspect the connection; mode tools connect on demand, so do not call this first for a lighting mode. Connecting sets blue STATIC; do not connect at startup. Other clients are never forcibly disconnected.", smartled.connect, "write"),
            ("smartled_disconnect", "Release Grub Bluetooth connection. Autonomous modes persist, DYNAMIC becomes red STATIC.", smartled.disconnect, "write"),
            ("smartled_ping", "PING an already open SmartLED connection; no implicit connection.", smartled.ping, "read"),
            ("smartled_status", "Read actual mode/state/uptime from an already open SmartLED connection; RGB readback is unavailable. If disconnected, call smartled_connect then smartled_status without another permission question; connection changes the mode to blue STATIC.", smartled.status, "read"),
            ("smartled_turn_off", "Turn off the strip with confirmed black STATIC, then disconnect. Do not claim off after a timeout.", smartled.turn_off, "write"),
            ("smartled_set_traffic_light", "Select autonomous traffic-light mode and disconnect after OK.", smartled.set_traffic_light, "write"),
        ):
            registry.register(name=name, description=description, parameters=SMARTLED_EMPTY_SCHEMA, handler=handler, permission=permission)
        registry.register(name="smartled_start_spectrum", description="Start Bluetooth Spectrum from system output audio, not microphone. Runs until stopped unless the user gives duration_seconds. Do not invent a duration or claim per-frame display confirmation.", parameters=SMARTLED_SPECTRUM_SCHEMA, handler=smartled.start_spectrum, permission="write")
        registry.register(name="smartled_stop_audio_mode", description="Stop Spectrum, confirm black STATIC and disconnect; report errors if safe shutdown is unconfirmed.", parameters=SMARTLED_EMPTY_SCHEMA, handler=smartled.stop_audio_mode, permission="write")
        registry.register(
            name="smartled_start_effect",
            description=(
                "Run a bounded declarative RGB scene on the whole analog SmartLED strip. "
                "Connects on demand and replaces the active effect or Spectrum; do not connect or stop first, even when the user corrects a scene with 'стоп'. "
                "Use RGB steps and schema fields only, never executable code or pixel effects. "
                "Default duration is 1800 seconds; duration takes precedence over repeat. "
                "MODE DYNAMIC is acknowledged, individual frames are not. Ends with confirmed black STATIC and disconnect."
            ),
            parameters=SMARTLED_EFFECT_SCHEMA,
            handler=smartled.start_effect,
            permission="write",
        )
        registry.register(
            name="smartled_stop_effect",
            description="Stop the running declarative SmartLED RGB scene only when the user explicitly wants it stopped with no replacement mode. If the user asks for a new effect or corrects the previous mode, call smartled_start_effect directly; it cancels the old scene.",
            parameters=SMARTLED_EMPTY_SCHEMA,
            handler=smartled.stop_effect,
            permission="write",
        )
        registry.register(
            name="youtube_play_video",
            description=(
                "Find and open a matching YouTube video or song. Pass the exact title and artist when known, without request wording; "
                "never provide a URL or video ID. Reports an opened page, not confirmed playback; no download."
            ),
            parameters=YOUTUBE_PLAY_SCHEMA,
            handler=play_youtube_video,
            permission="write",
        )
        registry.register(
            name="web_search",
            description=(
                "Search the public web for current, obscure, or user-requested information. "
                "Returns source titles, snippets and URLs. Form a concise plain-text query from the exact subject "
                "and a few relevant topic words; omit greetings and request filler. Quotation marks are removed before search; "
                "use plain keywords. Avoid advanced search operators unless the user specifically requests restricted search. "
                "Preserve names, established aliases and meaningful technical punctuation (C++, C#, .NET, versions and IP addresses); "
                "never replace a name with a better-known one. For transliterated names, retain the spoken spelling "
                "and add a likely Latin spelling when useful. Add dates or years only when supplied by the user or verified "
                "from context or get_current_time; never guess a year to make a query seem current."
            ),
            parameters=WEB_SEARCH_SCHEMA,
            handler=web_search,
            permission="read",
        )
        registry.register(
            name="get_current_time",
            description="Get current local date/time and timezone when needed, including tomorrow, upcoming holidays and countdowns. Takes no arguments.",
            parameters=CURRENT_TIME_SCHEMA,
            handler=get_current_time,
            permission="read",
        )
        if memory is not None:
            registry.register(name="memory_update", description="Proactively save or update confirmed durable user facts, preferences, interests, goals and projects, or handle explicit memory requests. Never infer preferences from information questions, and never save guesses, temporary details or credentials. Avoid duplicate facts. Forget only on user request. Use exact instruction 'очисти память' for full clearing, which requires human confirmation. Profile is already in context; answer memory-review questions directly.",
                              parameters=MEMORY_UPDATE_SCHEMA, handler=partial(update_memory, memory, llm), permission="write")
        playlist_tools = PlaylistTools()
        registry.register(
            name="play_playlist",
            description="Play a Rhythmbox playlist. Omit name for Work. Use the exact user-requested name; never guess or replace it. Similar names require confirmation on the next user turn.",
            parameters=PLAY_PLAYLIST_SCHEMA, handler=playlist_tools.play_playlist, permission="write",
        )
        registry.register(
            name="stop_music", description="Stop current Rhythmbox music playback without closing the player.",
            parameters=STOP_MUSIC_SCHEMA, handler=playlist_tools.stop_music, permission="write",
        )
        work_protocol = WorkProtocol(smartled, playlist_tools)
        registry.register(
            name="start_work_protocol",
            description="Start the fixed Work protocol: play the Work playlist and send the LED rainbow preset, then open ChatGPT Desktop if the KarVPN route passes its check.",
            parameters=WORK_PROTOCOL_SCHEMA, handler=work_protocol.start, permission="write",
        )
        registry.register(
            name="stop_work_protocol",
            description="End the Work protocol and stop only its Rhythmbox playback. Sends no LED command.",
            parameters=WORK_PROTOCOL_SCHEMA, handler=work_protocol.stop, permission="write",
        )
        agent = AgentCore(
            memory=memory,
            playlist_tools=playlist_tools,
            llm=llm,
            registry=registry,
            executor=ToolExecutor(
                registry,
                allowed_tool_permissions={"write": {
                    "smartled_set_static",
                    "smartled_start_spectrum", "smartled_stop_audio_mode", "smartled_start_effect", "smartled_stop_effect",
                    "smartled_connect", "smartled_disconnect", "smartled_turn_off", "smartled_set_traffic_light",
                    "smartled_set_rainbow",
                    "youtube_play_video",
                    "play_playlist",
                    "stop_music",
                    "start_work_protocol",
                    "stop_work_protocol",
                    "memory_update",
                }},
            ),
            history_turns=_int_env("GRUB_HISTORY_TURNS", 10, 1, 50),
        )
        feedback = FeedbackManager(
            volume=float(os.environ.get("GRUB_BEEP_VOLUME", "0.12")),
            output_device=feedback_device,
        )
        tts = None if args.no_tts else SpeechSynthesizer(
            voice=args.voice,
            device=args.tts_device,
            language=args.tts_language,
            kitten_model_dir=args.kitten_model_dir,
        )
        playback = AudioPlayback(device=playback_device, volume=tts_volume)
        try:
            VoiceAssistant(
                audio, stt, llm, agent, feedback, tts, playback,
                parallel_speech=args.parallel_speech,
                stream_speech=args.stream_speech,
                agent_speech=not (args.stream_speech or args.parallel_speech or args.sequential_speech),
            ).run()
        finally:
            smartled.close()
            llm.close()
        return 0
    except KeyboardInterrupt:
        logging.getLogger("grub.app").info("Завершение работы.")
        return 0
    except (AudioError, OllamaError, STTError, OSError, ValueError) as exc:
        logging.getLogger("grub.app").error("Startup/runtime failure: %s", exc, exc_info=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
