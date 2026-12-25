"""Thread-safe console logging, request correlation and secret redaction."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field
from functools import wraps
import logging
import re
import threading
import traceback
from uuid import uuid4


@dataclass
class RequestLogContext:
    request_id: str = field(default_factory=lambda: uuid4().hex[:8])
    private: threading.Event = field(default_factory=threading.Event)
    secrets: set[str] = field(default_factory=set)
    lock: threading.Lock = field(default_factory=threading.Lock)


_CONTEXT: ContextVar[RequestLogContext | None] = ContextVar("grub_log_context", default=None)
logging.getLogger("grub").addHandler(logging.NullHandler())

_SECRET_KEY = re.compile(r"password|passwd|passphrase|token|secret|api.?key|authorization|cookie|credential|пароль|токен", re.I)
_CREDENTIALS = re.compile(r"\b((?:https?|socks5?h?)://)[^\s/@]+(?::[^\s/@]*)?@", re.I)
_ASSIGNMENT = re.compile(
    r'''((?:["']?(?:password|passwd|passphrase|[\w-]*token|[\w-]*secret|api[_-]?key|authorization|cookie|credential|пароль|токен)["']?)\s*[:=]\s*)(["'])(.*?)\2|((?:password|passwd|token|secret|api[_-]?key|пароль|токен)\s*(?:[:=]|это|is)?\s+|(?:password|passwd|token|secret|api[_-]?key)\s*[:=]\s*)([^\s,;]+)''',
    re.I,
)


def redact_text(value: str) -> str:
    context = _CONTEXT.get()
    if context is not None:
        with context.lock:
            secrets = sorted(context.secrets, key=len, reverse=True)
        for secret in secrets:
            value = value.replace(secret, "<redacted>")
    value = _CREDENTIALS.sub(r"\1<redacted>@", value)
    value = _ASSIGNMENT.sub(lambda m: (m[1] + '"<redacted>"') if m[1] else m[4] + "<redacted>", value)
    value = re.sub(r"\bBearer\s+[^\s,'\";]+", "Bearer <redacted>", value, flags=re.I)
    value = re.sub(r"\b(?:sk-[\w-]{12,}|gh[pousr]_[\w]{12,}|AIza[\w-]{20,})", "<redacted>", value)
    return value


def safe_arguments(value, *, private: bool = False):
    """Mask sensitive keys before formatting; never serialize memory arguments."""
    if isinstance(value, dict):
        masked = {}
        for key, item in value.items():
            if _SECRET_KEY.search(str(key)):
                context = _CONTEXT.get()
                if context is not None and isinstance(item, str) and item:
                    with context.lock:
                        context.secrets.add(item)
                masked[key] = "<redacted>"
            else:
                masked[key] = safe_arguments(item)
        return "<private memory arguments>" if private else masked
    if isinstance(value, (list, tuple)):
        return [safe_arguments(item) for item in value]
    return redact_text(value) if isinstance(value, str) else value


def mark_private() -> None:
    context = _CONTEXT.get()
    if context is not None:
        context.private.set()


def private_request() -> bool:
    context = _CONTEXT.get()
    return context is not None and context.private.is_set()


def log_dialogue(component: str, text: str) -> None:
    logging.getLogger(component).info("%s", "<private memory content omitted>" if private_request() else text)


@contextmanager
def request_context():
    """A mutable, shared logging context; no application state lives here."""
    if _CONTEXT.get() is not None:
        yield
        return
    token = _CONTEXT.set(RequestLogContext())
    try:
        yield
    finally:
        _CONTEXT.reset(token)


def logged_request(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        owns_context = _CONTEXT.get() is None
        with request_context():
            try:
                return function(*args, **kwargs)
            except Exception as exc:
                if owns_context:
                    logging.getLogger("grub.request").error("Request failed (%s)", type(exc).__name__, exc_info=True)
                raise
    return wrapped


def bind_log_context(function):
    """Copy correlation/privacy into an existing worker; no new thread is made."""
    context = copy_context()
    return lambda *args, **kwargs: context.run(function, *args, **kwargs)


class SafeFormatter(logging.Formatter):
    def __init__(self, debug: bool = False):
        self.debug = debug
        suffix = " [request=%(request_id)s thread=%(threadName)s]" if debug else ""
        super().__init__("%(asctime)s %(levelname)-7s [%(name)s]" + suffix + " %(message)s", "%H:%M:%S")

    def formatException(self, exc_info):
        if private_request():
            # Preserve call locations, never exception values or source literals.
            frames = traceback.extract_tb(exc_info[2])
            return "Traceback (private values omitted):\n" + "\n".join(
                f'  File "{frame.filename}", line {frame.lineno}, in {frame.name}' for frame in frames
            ) + f"\n{exc_info[0].__name__}: <private>"
        return redact_text(super().formatException(exc_info))

    def format(self, record):
        # Work on a copy: handlers must not change records seen by other handlers.
        record = logging.makeLogRecord(record.__dict__)
        context = _CONTEXT.get()
        record.request_id = context.request_id if context else "-"
        if private_request() and isinstance(record.args, tuple):
            record.args = tuple(type(arg).__name__ if isinstance(arg, BaseException) else arg for arg in record.args)
        record.msg = redact_text(record.getMessage()).replace("\x1b", r"\x1b").replace("\n", r"\n").replace("\r", r"\r")
        record.args = ()
        record.exc_text = None
        if self.debug and record.stack_info:
            record.stack_info = "<private stack>" if private_request() else redact_text(record.stack_info)
        if not self.debug:
            record.exc_info = None
            record.stack_info = None
        return super().format(record)


def configure_logging(debug: bool = False, *, stream=None) -> None:
    """Configure one locked StreamHandler; keep noisy dependencies at WARNING."""
    handler = logging.StreamHandler(stream)
    handler.setFormatter(SafeFormatter(debug))
    handler.addFilter(lambda record: record.name.startswith("grub") or record.levelno >= logging.WARNING)
    logging.basicConfig(level=logging.WARNING, handlers=[handler], force=True)
    logging.getLogger("grub").setLevel(logging.DEBUG if debug else logging.INFO)
