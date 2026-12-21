import subprocess
import unittest
from unittest.mock import Mock, patch

from grub.tools.work_desktop import open_work_desktop


class WorkDesktopTests(unittest.TestCase):
    def test_only_verified_route_launches(self):
        for profiles, calls, allowed in [
            ([], [FileNotFoundError()], False),
            ([False], [Mock()], False),
            ([True], [Mock(), subprocess.TimeoutExpired("curl", 6)], False),
            ([True], [Mock(), Mock(stdout="502")], False),
            ([True, False], [Mock(), Mock(stdout="204")], False),
            ([True, True], [Mock(), Mock(stdout="204")], True),
        ]:
            with (
                self.subTest(profiles=profiles, allowed=allowed),
                patch("grub.tools.work_desktop._kar_selected", side_effect=profiles),
                patch("grub.tools.work_desktop.subprocess.run", side_effect=calls),
                patch("grub.tools.work_desktop.subprocess.Popen") as launch,
            ):
                result = open_work_desktop()
                self.assertEqual(result["status"], "launch_requested" if allowed else "blocked")
                self.assertEqual(launch.called, allowed)
