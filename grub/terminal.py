"""Temporarily mute terminal echo without consuming or grabbing any keys."""

from __future__ import annotations

import atexit
from contextlib import contextmanager
import logging
import signal
import sys
import termios
import threading

_LOG = logging.getLogger("grub.keyboard")


@contextmanager
def quiet_terminal(stream=None):
    """Preserve canonical input and ISIG; restore echo before fallback or exit."""
    stream = sys.stdin if stream is None else stream
    if not stream.isatty():
        yield
        return
    try:
        fd = stream.fileno()
        original = termios.tcgetattr(fd)
        muted = list(original)
        muted[3] &= ~(termios.ECHO | termios.ECHONL)
        termios.tcsetattr(fd, termios.TCSANOW, muted)
    except (OSError, ValueError, termios.error):
        _LOG.warning("Cannot disable terminal echo; F8 escape sequences may be visible.", exc_info=True)
        yield
        return

    restored = False
    def restore():
        nonlocal restored
        if restored:
            return
        try:
            termios.tcsetattr(fd, termios.TCSANOW, original)
            restored = True
        except (OSError, termios.error):
            _LOG.warning("Could not restore terminal echo (TTY may have disconnected).", exc_info=True)

    def terminate(signum, _frame):
        restore()
        raise SystemExit(128 + signum)

    handlers = {}
    atexit.register(restore)
    try:
        if threading.current_thread() is threading.main_thread():
            for signum in (signal.SIGTERM, signal.SIGHUP):
                handlers[signum] = signal.getsignal(signum)
                signal.signal(signum, terminate)
        yield
    finally:
        restore()
        atexit.unregister(restore)
        for signum, handler in handlers.items():
            signal.signal(signum, handler)
