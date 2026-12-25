"""Disposable DDGS process; no assistant, model, or audio imports.

The parent owns the overall deadline and terminates this process on expiry.
The small engine adapter relies on DDGS 9.16.1, pinned in requirements.txt.
"""

from __future__ import annotations

import json
import re
import sys
from threading import Lock
from typing import Any, Callable

from ddgs.ddgs import DDGS
from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException


class GuardedDDGS(DDGS):
    """Keep DDGS engine selection, but stop contacting blocked services."""

    def __init__(self, *, blocked: set[str], emit: Callable[[dict[str, Any]], None], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.blocked = set(blocked)
        self.emit = emit
        self.block_lock = Lock()

    def _mark_blocked(self, name: str) -> None:
        with self.block_lock:
            if name not in self.blocked:
                self.blocked.add(name)
                self.emit({"blocked": name})

    def _guard_request(self, engine: Any) -> None:
        request = engine.http_client.request

        def guarded(*args: Any, **kwargs: Any) -> Any:
            with self.block_lock:
                if engine.name in self.blocked:
                    raise RatelimitException("Search service is blocked")
            try:
                response = request(*args, **kwargs)
            except RatelimitException:
                self._mark_blocked(engine.name)
                raise
            title = re.search(r"<title[^>]*>(.*?)</title>", response.text, re.I | re.S)
            page_title = title.group(1).casefold() if title else ""
            challenge = any(word in page_title for word in ("captcha", "startpage blocked", "request refused"))
            challenge = challenge or 'id="challenge-form"' in response.text or 'id="anomaly-form"' in response.text
            if response.status_code in {403, 429} or challenge or (
                engine.name == "duckduckgo" and response.status_code == 202
            ):
                self._mark_blocked(engine.name)
                raise RatelimitException("Search service requires verification or refused the request")
            return response

        engine.http_client.request = guarded

    def _get_engines(self, category: str, backend: str) -> list[Any]:
        engines = super()._get_engines(category, backend)
        with self.block_lock:
            engines = [engine for engine in engines if engine.name not in self.blocked]
        if not engines:
            raise RatelimitException("All selected search services are on cooldown")
        for engine in engines:
            self._guard_request(engine)
        return engines


def main() -> None:
    """Read one JSON request; emit block events and one JSON result to stdout."""
    output_lock = Lock()

    def emit(event: dict[str, Any]) -> None:
        with output_lock:
            print(json.dumps(event, ensure_ascii=False), flush=True)

    request = json.load(sys.stdin)
    client = GuardedDDGS(
        proxy=request["proxy"], timeout=request["timeout"],
        blocked=set(request["blocked"]), emit=emit,
    )
    try:
        items = client.text(
            request["query"], region="ru-ru", safesearch="on",
            max_results=12, backend=request["backend"],
        )
        # Bound IPC output; destination validation and ranking remain in web_search.
        rows = [
            {key: value[:4096] if isinstance(value, str) else None
             for key, value in item.items() if key in {"title", "href", "url", "body", "snippet"}}
            for item in items[:12] if isinstance(item, dict)
        ]
        emit({"items": rows})
    except RatelimitException:
        emit({"error": "blocked"})
    except TimeoutException:
        emit({"error": "timeout"})
    except (DDGSException, OSError) as exc:
        # DDGS may swallow a service's rate-limit exception before failing.
        if client.blocked - set(request["blocked"]):
            emit({"error": "blocked"})
        else:
            emit({"error": "empty" if str(exc) == "No results found." else "network"})
    except Exception:
        emit({"error": "internal"})


if __name__ == "__main__":
    main()
