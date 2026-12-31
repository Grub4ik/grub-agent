"""Bounded, declarative RGB scenes for SmartLED DYNAMIC mode.

The model supplies data only.  This module never evaluates Python, imports
model output, or gives the scene access to the filesystem, network, or tools.
"""
from __future__ import annotations

import logging
import math
import threading
import time

from .smartled_bluetooth import BluetoothError, ProtocolError


SCHEMA = {
    "type": "object",
    "properties": {
        "steps": {
            "type": "array",
            "minItems": 1,
            "maxItems": 32,
            "description": "Ordered color steps for the whole analog RGB strip.",
            "items": {
                "type": "object",
                "properties": {
                    "color": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 0, "maximum": 255},
                        "minItems": 3,
                        "maxItems": 3,
                    },
                    "hold_ms": {"type": "integer", "minimum": 50, "maximum": 600000},
                    "transition_ms": {"type": "integer", "minimum": 0, "maximum": 600000},
                    "easing": {
                        "type": "string",
                        "enum": ["linear", "smooth", "ease_in", "ease_out", "ease_in_out"],
                    },
                },
                "required": ["color"],
                "additionalProperties": False,
            },
        },
        "repeat": {
            "type": "integer",
            "minimum": 1,
            "maximum": 100,
            "default": 1,
            "description": "Number of complete passes through steps.",
        },
        "duration_seconds": {
            "type": "number",
            "minimum": 1,
            "maximum": 3600,
            "default": 1800,
            "description": "Hard run time; omitted means 1800 seconds (30 minutes). When set, the scene repeats until this time.",
        },
        "brightness": {
            "type": "integer",
            "minimum": 0,
            "maximum": 100,
            "default": 100,
            "description": "Global brightness multiplier applied to every RGB frame.",
        },
    },
    "required": ["steps"],
    "additionalProperties": False,
}

_LOG = logging.getLogger("grub.smartled.effects")
FPS = 60
_FRAME_INTERVAL = 1.0 / FPS
DEFAULT_DURATION_SECONDS = 1800


def _eased(value: float, name: str) -> float:
    """Return a bounded interpolation factor for the declared easing name."""
    value = min(1.0, max(0.0, value))
    if name == "smooth":
        return value * value * (3.0 - 2.0 * value)
    if name == "ease_in":
        return value * value
    if name == "ease_out":
        return 1.0 - (1.0 - value) * (1.0 - value)
    if name == "ease_in_out":
        return 2.0 * value * value if value < 0.5 else 1.0 - ((-2.0 * value + 2.0) ** 2) / 2.0
    return value


def _rgb(value) -> tuple[int, int, int]:
    """Validate and normalize one RGB triplet without coercing bad values."""
    if not isinstance(value, list) or len(value) != 3 or any(type(channel) is not int or not 0 <= channel <= 255 for channel in value):
        raise ValueError("Every effect color must contain exactly three integers from 0 to 255")
    return tuple(value)


def _scene_values(steps, repeat=1, duration_seconds=DEFAULT_DURATION_SECONDS, brightness=100):
    """Validate values that are also described by the JSON Schema.

    This second check protects direct Python callers that bypass ToolExecutor.
    """
    if not isinstance(steps, list) or not 1 <= len(steps) <= 32:
        raise ValueError("Effect must contain between 1 and 32 steps")
    if type(repeat) is not int or not 1 <= repeat <= 100:
        raise ValueError("Effect repeat must be an integer from 1 to 100")
    if type(brightness) is not int or not 0 <= brightness <= 100:
        raise ValueError("Effect brightness must be an integer from 0 to 100")
    if duration_seconds is not None and (
        isinstance(duration_seconds, bool)
        or not isinstance(duration_seconds, (int, float))
        or not math.isfinite(duration_seconds)
        or not 1 <= duration_seconds <= 3600
    ):
        raise ValueError("Effect duration must be between 1 and 3600 seconds")
    normalized = []
    for step in steps:
        if not isinstance(step, dict):
            raise ValueError("Effect steps must be objects")
        unknown = set(step) - {"color", "hold_ms", "transition_ms", "easing"}
        if unknown:
            raise ValueError("Effect step contains unknown fields")
        color = _rgb(step.get("color"))
        hold_ms = step.get("hold_ms", 1000)
        transition_ms = step.get("transition_ms", 0)
        easing = step.get("easing", "smooth")
        if type(hold_ms) is not int or not 50 <= hold_ms <= 600000:
            raise ValueError("Effect hold_ms must be an integer from 50 to 600000")
        if type(transition_ms) is not int or not 0 <= transition_ms <= 600000:
            raise ValueError("Effect transition_ms must be an integer from 0 to 600000")
        if easing not in {"linear", "smooth", "ease_in", "ease_out", "ease_in_out"}:
            raise ValueError("Unknown effect easing")
        normalized.append((color, hold_ms / 1000.0, transition_ms / 1000.0, easing))
    return normalized, repeat, duration_seconds, brightness / 100.0


class EffectController:
    """Play one validated RGB scene using one serialized Bluetooth session."""

    def __init__(self, transport):
        self.transport = transport
        self.lock = threading.Lock()
        self.worker = None
        self.stop_event = threading.Event()
        self.started = threading.Event()
        self.error = None
        self.off_confirmed = False

    @property
    def is_running(self):
        with self.lock:
            return self.worker is not None and self.worker.is_alive()

    def start(self, steps, repeat=1, duration_seconds=DEFAULT_DURATION_SECONDS, brightness=100):
        scene, repeat, duration_seconds, brightness = _scene_values(steps, repeat, duration_seconds, brightness)
        self.stop()
        with self.lock:
            self.error = None
            self.off_confirmed = False
            self.stop_event = threading.Event()
            self.started = threading.Event()
            self.worker = threading.Thread(
                target=self._run,
                args=(scene, repeat, duration_seconds, brightness),
                name="smartled-effect",
                daemon=True,
            )
            self.worker.start()
        if not self.started.wait(10):
            self.stop_event.set()
            self.worker.join(timeout=8)
            raise BluetoothError("SmartLED effect did not start in time")
        if self.error:
            error = self.error
            try:
                self.stop()
            except BluetoothError:
                pass
            raise BluetoothError(error)
        if not self.is_running:
            # A very short, valid finite scene may complete between the
            # startup event and this check.  Report completion, not a startup
            # failure, because its safe black shutdown was already attempted.
            return {
                "status": "completed",
                "mode": "dynamic_effect",
                "transport": "bluetooth_spp",
                "steps": len(scene),
                "repeat": repeat,
                "duration_seconds": duration_seconds,
                "execution_confirmed": self.off_confirmed,
            }
        return {
            "status": "running",
            "mode": "dynamic_effect",
            "transport": "bluetooth_spp",
            "fps_limit": FPS,
            "steps": len(scene),
            "repeat": repeat,
            "duration_seconds": duration_seconds,
            "frames_acknowledged": False,
            "message": f"RGB-сцена запущена на {duration_seconds:g} секунд; подтверждается только команда DYNAMIC, не каждый кадр.",
        }

    def _frame(self, color, brightness):
        return tuple(min(255, max(0, round(channel * brightness))) for channel in color)

    def _send_for(self, color, seconds, brightness, deadline):
        end = time.monotonic() + seconds
        while not self.stop_event.is_set() and time.monotonic() < end:
            if deadline is not None and time.monotonic() >= deadline:
                return
            if self.transport.send_rgb(self._frame(color, brightness), self.stop_event):
                self.started.set()
            self.stop_event.wait(_FRAME_INTERVAL)

    def _transition(self, start, target, seconds, easing, brightness, deadline):
        if seconds <= 0:
            return
        end = time.monotonic() + seconds
        while not self.stop_event.is_set():
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                return
            position = min(1.0, max(0.0, (now - (end - seconds)) / seconds))
            factor = _eased(position, easing)
            color = tuple(round(a + (b - a) * factor) for a, b in zip(start, target))
            if self.transport.send_rgb(self._frame(color, brightness), self.stop_event):
                self.started.set()
            if position >= 1.0:
                return
            self.stop_event.wait(_FRAME_INTERVAL)

    def _run(self, scene, repeat, duration, brightness):
        touched = False
        try:
            self.transport.connect()
            touched = True
            if self.stop_event.is_set():
                return
            if self.transport.command("MODE DYNAMIC") != "OK":
                raise ProtocolError("MODE DYNAMIC was not acknowledged")
            deadline = time.monotonic() + duration if duration is not None else None
            previous = scene[0][0]
            pass_index = 0
            while not self.stop_event.is_set() and (
                (deadline is not None and time.monotonic() < deadline)
                or (deadline is None and pass_index < repeat)
            ):
                for index, (target, hold, transition, easing) in enumerate(scene):
                    if self.stop_event.is_set() or (deadline is not None and time.monotonic() >= deadline):
                        return
                    if pass_index or index:
                        self._transition(previous, target, transition, easing, brightness, deadline)
                    self._send_for(target, hold, brightness, deadline)
                    previous = target
                pass_index += 1
        except Exception as exc:
            self.error = "SmartLED effect failed: " + str(exc)
            _LOG.error("%s", self.error)
            self.stop_event.set()
        finally:
            self.stop_event.set()
            if touched:
                try:
                    if not self.transport.connected:
                        raise BluetoothError("Connection lost; safe effect shutdown cannot be confirmed")
                    if self.transport.command("MODE STATIC 0 0 0") != "OK":
                        raise ProtocolError("Black STATIC was not acknowledged")
                    self.off_confirmed = True
                except Exception as exc:
                    message = "Effect shutdown unconfirmed; disconnect may leave red STATIC: " + str(exc)
                    if self.error is None:
                        self.error = message
                    _LOG.error("%s", message)
                finally:
                    self.transport.close()
            self.started.set()

    def stop(self):
        with self.lock:
            worker = self.worker
            if worker is None:
                return {"status": "already_stopped", "off_confirmed": self.off_confirmed}
            self.stop_event.set()
        worker.join(timeout=8)
        if worker.is_alive():
            raise BluetoothError("SmartLED effect stop is pending; refusing to overlap workers")
        with self.lock:
            self.worker = None
        if self.error:
            error = self.error
            self.error = None
            raise BluetoothError(error)
        return {"status": "stopped", "off_confirmed": self.off_confirmed}
