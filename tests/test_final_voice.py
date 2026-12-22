import io
import threading
import time
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

from grub.agent.models import AgentResponse
from grub.assistant import VoiceAssistant
from grub.audio import Recording
from grub.tts import SynthesizedAudio
from main import _parser


class FinalVoiceTests(unittest.TestCase):
    def test_default_and_compatibility_flags(self):
        for flag in ([], ["--sequential-speech"], ["--parallel-speech"], ["--stream-speech"]):
            args = _parser().parse_args(flag)
            self.assertEqual(args.stream_speech, flag == ["--stream-speech"])
            self.assertEqual(args.sequential_speech, flag == ["--sequential-speech"])

    def test_agent_mode_preserves_tools_and_reuses_pipeline_for_two_requests(self):
        agent, stt, llm, tts, playback = [Mock() for _ in range(5)]
        stt.transcribe.return_value = ("Сколько будет два плюс два?", .01)
        agent.run.return_value = AgentResponse("Ответ четыре.", .01)
        tts.synthesize.return_value = SynthesizedAudio([.1] * 100, 24000, .01)
        playback.play.return_value = True
        assistant = VoiceAssistant(Mock(), stt, llm, agent, tts=tts,
                                   playback=playback, agent_speech=True)
        with redirect_stdout(io.StringIO()):
            assistant.process_recording(Recording([.1], 1))
            old = playback.play.call_args.kwargs["cancel"]
            assistant.process_recording(Recording([.1], 1))
        self.assertEqual(agent.run.call_count, 2)
        llm.chat_messages_stream.assert_not_called()
        self.assertIsNot(old, playback.play.call_args.kwargs["cancel"])
        self.assertEqual(tts.synthesize.call_count, 2)
        self.assertEqual(assistant._stream_history, [])
        self.assertIsNone(assistant._speech_cancel)
