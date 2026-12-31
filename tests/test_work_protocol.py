import unittest
from unittest.mock import Mock, patch

from grub.tools.playlists import PlaylistTools, RhythmboxPlayer
from grub.tools.smartled import SmartLEDTools
from grub.tools.work_protocol import WorkProtocol


class WorkProtocolTests(unittest.TestCase):
    def setUp(self):
        desktop = patch("grub.tools.work_protocol.open_work_desktop", return_value={"message": "mock desktop"})
        desktop.start()
        self.addCleanup(desktop.stop)
        self.player = Mock(spec=RhythmboxPlayer)
        self.player.playlists.return_value = [("/work", "Work"), ("/basic", "Basic")]
        self.player.owner.return_value = ":1.9"
        self.player.play.return_value = "playing"
        self.player.stop_playlist.return_value = True
        self.led = Mock(spec=SmartLEDTools)
        self.led.set_work_rainbow.return_value = {"status": "sent_unconfirmed"}
        self.playlists = PlaylistTools(self.player)
        self.protocol = WorkProtocol(self.led, self.playlists)

    def test_music_error_still_sends_rainbow(self):
        self.player.play.side_effect = RuntimeError("unavailable")
        result = self.protocol.start()
        self.assertEqual(result["music"]["status"], "error")
        self.assertEqual(result["light"]["status"], "sent_unconfirmed")

    def test_led_error_keeps_music_and_stop_does_not_touch_led(self):
        self.led.set_work_rainbow.side_effect = RuntimeError("timeout")
        result = self.protocol.start()
        self.assertEqual(result["music"]["status"], "playing")
        self.assertEqual(result["light"]["status"], "error")
        self.led.reset_mock()
        self.assertTrue(self.protocol.stop()["music_stopped"])
        self.assertEqual(self.led.mock_calls, [])
        self.player.stop_playlist.assert_called_once_with(":1.9", "/work")

    def test_already_playing_work_is_not_claimed(self):
        self.player.play.return_value = "already_playing"
        self.protocol.start()
        self.assertFalse(self.protocol.stop()["music_stopped"])
        self.player.stop_playlist.assert_not_called()

    def test_grub_switch_updates_owned_playlist(self):
        self.protocol.start()
        self.playlists.play_playlist("Basic")
        self.protocol.stop()
        self.player.stop_playlist.assert_called_once_with(":1.9", "/basic")

    def test_missing_work_never_queues_a_suggestion(self):
        self.player.playlists.return_value = [("/other", "Workday")]
        result = self.protocol.start()
        self.assertEqual(result["music"]["status"], "not_found")
        self.assertFalse(self.playlists.pending)
        self.player.play.assert_not_called()

    def test_stop_with_other_active_playlist_leaves_playback_untouched(self):
        player = RhythmboxPlayer()
        player.owner = Mock(return_value=":1.9")
        player._bus = Mock(return_value=[True, ["/basic", "Basic", ""]])
        self.assertFalse(player.stop_playlist(":1.9", "/work"))
        self.assertEqual(player._bus.call_count, 1)

    def test_bluetooth_preset_uses_configured_device_without_wifi_discovery(self):
        led = SmartLEDTools()
        led.discover = Mock()
        led.set_rainbow = Mock()
        led.set_work_rainbow()
        led.discover.assert_not_called()
        led.set_rainbow.assert_called_once_with(16000)

    def test_confirmed_bluetooth_rainbow_is_reported_as_confirmed(self):
        self.led.set_work_rainbow.return_value = {"status":"confirmed", "execution_confirmed":True}
        result = self.protocol.start()
        self.assertEqual(result["light"]["status"], "confirmed")
        self.assertIn("подтверждён", result["light"]["message"])
