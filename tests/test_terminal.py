import os
import pty
import select
import signal
import subprocess
import sys
import termios
import unittest
from unittest.mock import Mock, patch

from grub.terminal import quiet_terminal


class TerminalTests(unittest.TestCase):
    def setUp(self):
        self.master, self.slave = pty.openpty()
        self.stream = os.fdopen(os.dup(self.slave), "r")
        self.original = termios.tcgetattr(self.slave)

    def tearDown(self):
        self.stream.close()
        os.close(self.master)
        os.close(self.slave)

    def test_f8_not_echoed_and_settings_restored(self):
        with quiet_terminal(self.stream):
            muted = termios.tcgetattr(self.slave)
            self.assertFalse(muted[3] & termios.ECHO)
            self.assertEqual(muted[3] & (termios.ICANON | termios.ISIG), self.original[3] & (termios.ICANON | termios.ISIG))
            os.write(self.master, b"\x1b[19~" * 10)
            self.assertFalse(select.select([self.master], [], [], .05)[0])
        self.assertEqual(termios.tcgetattr(self.slave), self.original)

    def test_other_keys_still_delivered_without_flushing_input(self):
        with quiet_terminal(self.stream):
            os.write(self.master, b"hello\n")
            self.assertTrue(select.select([self.slave], [], [], .3)[0])
            self.assertEqual(os.read(self.slave, 100), b"hello\n")
        self.assertEqual(termios.tcgetattr(self.slave), self.original)

    def test_restore_on_exception_and_keyboard_interrupt(self):
        for exc in (RuntimeError, KeyboardInterrupt):
            with self.assertRaises(exc):
                with quiet_terminal(self.stream):
                    raise exc()
            self.assertEqual(termios.tcgetattr(self.slave), self.original)

    def test_sigterm_restores_terminal_in_real_child(self):
        code = 'from grub.terminal import quiet_terminal; import time\nwith quiet_terminal():\n print("ready",flush=True)\n time.sleep(20)'
        process = subprocess.Popen([sys.executable, "-u", "-c", code], stdin=self.slave, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            self.assertTrue(select.select([process.stdout], [], [], 3)[0])
            self.assertEqual(process.stdout.readline().strip(), b"ready")
            self.assertFalse(termios.tcgetattr(self.slave)[3] & termios.ECHO)
            process.send_signal(signal.SIGTERM)
            process.wait(timeout=3)
            self.assertEqual(termios.tcgetattr(self.slave), self.original)
        finally:
            if process.poll() is None:
                process.kill(); process.wait()
            process.stdout.close(); process.stderr.close()

    def test_noninteractive_stream_untouched(self):
        with patch("grub.terminal.termios.tcsetattr") as setter:
            with quiet_terminal(Mock(isatty=lambda: False)):
                pass
        setter.assert_not_called()
