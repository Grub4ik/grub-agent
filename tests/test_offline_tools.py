import unittest
from unittest.mock import patch

from grub.tools import web_search, play_youtube_video


class OfflineToolTests(unittest.TestCase):
    def test_web_search_reports_network_unavailable(self):
        with patch("grub.tools.web_search._run_search", side_effect=RuntimeError("Веб-поиск недоступен")):
            with self.assertRaisesRegex(RuntimeError, "Веб-поиск недоступен"):
                web_search("test query")

    def test_youtube_does_not_open_browser_after_network_failure(self):
        with (
            patch("grub.tools.youtube._search_youtube_ytdlp", side_effect=RuntimeError("unreachable")),
            patch("grub.tools.youtube._search_youtube_web", side_effect=RuntimeError("unreachable")),
            patch("grub.tools.youtube.webbrowser.open") as browser,
        ):
            with self.assertRaisesRegex(RuntimeError, "Поиск YouTube недоступен"):
                play_youtube_video("test video")
        browser.assert_not_called()
