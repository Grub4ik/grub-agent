import subprocess
import unittest
from unittest.mock import Mock, patch

from grub.agent import AgentCore, ToolExecutor, ToolRegistry
from grub.tools.playlists import PlaylistTools, RhythmboxPlayer, PLAY_PLAYLIST_SCHEMA, STOP_MUSIC_SCHEMA


class PlaylistTests(unittest.TestCase):
    def setUp(self):
        self.player = Mock()
        self.player.playlists.return_value = [("/work", "Work"), ("/basic", "Basic")]
        self.player.play.return_value = "playing"
        self.tools = PlaylistTools(self.player)

    def test_default_and_case_insensitive(self):
        self.assertEqual(self.tools.play_playlist()["playlist"], "Work")
        self.tools.play_playlist("  BASIC ")
        self.player.play.assert_called_with("/basic")

    def test_similar_name_requires_next_user_turn(self):
        result = self.tools.play_playlist("Wrok")
        self.assertEqual(result["status"], "confirmation_required")
        self.tools.play_playlist("Work")
        self.player.play.assert_not_called()
        confirmed = self.tools.begin_turn("Да!")
        self.assertEqual(confirmed, "Work")
        self.tools.play_playlist(confirmed)
        self.player.play.assert_called_once_with("/work")

    def test_cancel_on_new_request_or_no(self):
        for reply in ["нет", "Который час?", "да, но сначала скажи время"]:
            self.tools.play_playlist("Wrok")
            self.assertIsNone(self.tools.begin_turn(reply))
            self.assertFalse(self.tools.pending)
            self.assertIsNone(self.tools.begin_turn("да"))
        self.player.play.assert_not_called()

    def test_multiple_candidates_require_choice(self):
        self.player.playlists.return_value = [("/a", "Work One"), ("/b", "Work Two"), ("/c", "Work Three"), ("/d", "Work Four")]
        result = self.tools.play_playlist("Work")
        self.assertLessEqual(len(result["suggestions"]), 3)
        selected = result["suggestions"][1]
        self.assertEqual(self.tools.begin_turn("2"), selected)
        self.tools.play_playlist("Work")
        self.assertIsNone(self.tools.begin_turn("да"))

    def test_missing_playlist_leaves_audio_alone(self):
        self.assertEqual(self.tools.play_playlist("zzzzzz")["status"], "not_found")
        self.player.play.assert_not_called()

    def test_stop_and_permission_validation(self):
        registry = ToolRegistry()
        registry.register("play_playlist", "Play", PLAY_PLAYLIST_SCHEMA, self.tools.play_playlist, "write")
        denied = ToolExecutor(registry).execute({"function": {"name": "play_playlist", "arguments": {}}})
        self.assertFalse(denied.success)
        executor = ToolExecutor(registry, allowed_tool_permissions={"write": {"play_playlist"}})
        invalid = executor.execute({"function": {"name": "play_playlist", "arguments": {"confirmed": True}}})
        self.assertFalse(invalid.success)
        self.tools.stop_music()
        self.player.stop.assert_called_once()

    def test_core_cannot_accept_its_own_suggestion(self):
        registry = ToolRegistry()
        registry.register("play_playlist", "Play", PLAY_PLAYLIST_SCHEMA, self.tools.play_playlist, "write")
        llm = Mock()
        llm.chat_messages.return_value = ({"tool_calls": [
            {"function": {"name": "play_playlist", "arguments": {"name": name}}}
            for name in ["Wrok", "Work"]
        ]}, 0.1)
        agent = AgentCore(llm, registry, ToolExecutor(registry, allowed_permissions=("write",)), playlist_tools=self.tools)
        response = agent.run("Включи плейлист Wrok")
        self.assertIn("Подтверди", response.text)
        self.player.play.assert_not_called()
        self.assertEqual(len(agent._history[0][1]["tool_calls"]), 1)
        response = agent.run("Да")
        self.assertIn("Включён", response.text)
        self.player.play.assert_called_once_with("/work")
        self.assertEqual(llm.chat_messages.call_count, 1)


class PlayerTests(unittest.TestCase):
    def test_bus_json_and_argument_list(self):
        with patch("grub.tools.playlists.subprocess.run", return_value=Mock(returncode=0, stdout='{"type":"b","data":[false]}', stderr="")) as run:
            self.assertFalse(RhythmboxPlayer().running())
            self.assertIsInstance(run.call_args.args[0], list)
            self.assertFalse(run.call_args.kwargs.get("shell", False))

    def test_failures_are_reported(self):
        for error in [FileNotFoundError("busctl"), subprocess.TimeoutExpired("busctl", 4)]:
            with patch("grub.tools.playlists.subprocess.run", side_effect=error):
                with self.assertRaises(RuntimeError):
                    RhythmboxPlayer().running()

    def test_already_playing_does_not_restart(self):
        player = RhythmboxPlayer()
        player.property = Mock(side_effect=[[True, ["/work", "Work", ""]], "Playing"])
        player.call = Mock()
        self.assertEqual(player.play("/work"), "already_playing")
        player.call.assert_not_called()

    def test_switch_and_verify(self):
        player = RhythmboxPlayer()
        player.property = Mock(side_effect=[[True, ["/old", "Basic", ""]], [True, ["/work", "Work", ""]], "Playing"])
        player.call = Mock()
        self.assertEqual(player.play("/work"), "playing")
        player.call.assert_called_once_with(player.PLAYLISTS, "ActivatePlaylist", "o", "/work")

    def test_stop_does_not_launch_closed_player(self):
        player = RhythmboxPlayer()
        player.running = Mock(return_value=False)
        player.call = Mock()
        player.stop()
        player.call.assert_not_called()

    def test_launch_closed_player(self):
        player = RhythmboxPlayer()
        player.running = Mock(side_effect=[False, True])
        with patch("grub.tools.playlists.subprocess.Popen") as launch:
            player.ensure_started()
            self.assertEqual(launch.call_args.args[0], ["rhythmbox"])

    def test_playlist_response_shape(self):
        player = RhythmboxPlayer()
        player.ensure_started = Mock()
        player.property = Mock(side_effect=[1, ["Alphabetical"]])
        player.call = Mock(return_value=[[["/work", "Work", ""]]])
        self.assertEqual(player.playlists(), [("/work", "Work")])

    def test_unconfirmed_playback_reports_error(self):
        player = RhythmboxPlayer()
        player.property = Mock(side_effect=lambda interface, name: [False, ["/", "", ""]] if name == "ActivePlaylist" else "Stopped")
        player.call = Mock()
        with patch("grub.tools.playlists.time.sleep"):
            with self.assertRaisesRegex(RuntimeError, "не подтверждено"):
                player.play("/work")


if __name__ == "__main__":
    unittest.main()
