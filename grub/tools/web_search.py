"""Read-only web metasearch with DDGS and locally ranked results."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
from threading import Lock
from time import monotonic
from urllib.parse import parse_qs, urlsplit
from urllib.request import getproxies
from typing import Any


WEB_SEARCH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "minLength": 2,
            "maxLength": 200,
            "description": (
                "Search terms that preserve the person's/product's/game's exact name as spoken or written by the user. "
                "Do not replace a similar-sounding name with a better-known one. Include relevant topic words."
            ),
        }
    },
    "required": ["query"],
    "additionalProperties": False,
}

_TIMEOUT_SECONDS = 12
_BLOCK_COOLDOWN_SECONDS = 300
_SEARCH_BACKENDS = {"auto", "yahoo", "brave", "duckduckgo", "startpage", "mojeek", "wikipedia", "grokipedia"}
_BLOCKED_UNTIL: dict[str, float] = {}
_BLOCK_LOCK = Lock()
_WORKER_COMMAND = (sys.executable, "-m", "grub.search_worker")
_ROOT = Path(__file__).resolve().parents[2]
_FETCH_RESULTS = 12
_MAX_RESULTS = 6
_MAX_FIELD_LENGTH = 1_200
_QUERY_STOP_WORDS = {
    "кто", "что", "такой", "такая", "такое", "это", "про", "расскажи", "найди", "информация",
    "известные", "песни", "песня", "трек", "треков", "пожалуйста", "the", "a", "an", "who", "is",
    "what", "about", "tell", "me", "known", "songs", "song", "music", "information",
}


def _unwrap_result_url(raw_url: str) -> str | None:
    """Extract a destination URL from DuckDuckGo's redirect link and reject non-web URLs."""
    parsed = urlsplit(raw_url)
    if parsed.hostname and (parsed.hostname == "duckduckgo.com" or parsed.hostname.endswith(".duckduckgo.com")):
        destination = parse_qs(parsed.query).get("uddg", [None])[0]
        if destination:
            raw_url = destination
            parsed = urlsplit(raw_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return None
    return raw_url


def _tokens(text: str) -> set[str]:
    """Return normalized query/content words, excluding common request filler."""
    return {
        token
        for token in re.findall(r"[\w]+", text.casefold())
        if len(token) > 1 and token not in _QUERY_STOP_WORDS
    }


def _rank_results(query: str, results: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Move results containing the user's exact terms above loosely related results."""
    query_tokens = _tokens(query)
    ranked: list[tuple[float, int, dict[str, Any]]] = []
    for position, item in enumerate(results):
        title_tokens = _tokens(item["title"])
        snippet_tokens = _tokens(item["snippet"])
        title_matches = sorted(query_tokens & title_tokens)
        snippet_matches = sorted(query_tokens & snippet_tokens)
        score = 5 * len(title_matches) + 2 * len(snippet_matches) - position * 0.05
        ranked.append((score, position, {**item, "matched_query_terms": title_matches + snippet_matches}))
    ranked.sort(key=lambda entry: (-entry[0], entry[1]))
    return [item for _score, _position, item in ranked]


def _run_search(query: str, backend: str, deadline: float) -> list[dict[str, Any]]:
    """Run DDGS with a killable deadline and retain service cooldown events."""
    with _BLOCK_LOCK:
        now = monotonic()
        for name in list(_BLOCKED_UNTIL):
            if _BLOCKED_UNTIL[name] <= now:
                del _BLOCKED_UNTIL[name]
        blocked = list(_BLOCKED_UNTIL)
    logging.getLogger("grub.search").debug("Search backend=%s cooldown_services=%s", backend, blocked)
    if backend in blocked:
        raise RuntimeError("Поисковик временно заблокировал запросы. Подождите до 5 минут или выберите другой GRUB_SEARCH_BACKEND.")
    proxies = getproxies()
    payload = {
        "query": query, "backend": backend, "blocked": blocked,
        "proxy": proxies.get("https") or proxies.get("all") or proxies.get("http"),
        "timeout": _TIMEOUT_SECONDS,
    }
    if monotonic() >= deadline:
        raise RuntimeError("Веб-поиск недоступен: истекло общее время ожидания (12 секунд).")
    timed_out = False
    try:
        with subprocess.Popen(
            _WORKER_COMMAND, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, encoding="utf-8", cwd=_ROOT,
        ) as process:
            try:
                output, _ = process.communicate(
                    json.dumps(payload), timeout=max(0.001, deadline - monotonic()),
                )
            except subprocess.TimeoutExpired:
                timed_out = True
                process.kill()
                output, _ = process.communicate()
            except BaseException:
                process.kill()
                process.communicate()
                raise
    except OSError as exc:
        raise RuntimeError("Веб-поиск недоступен: не удалось запустить процесс DDGS.") from exc

    result: dict[str, Any] = {}
    for line in output.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        name = event.get("blocked")
        if isinstance(name, str) and name in _SEARCH_BACKENDS:
            with _BLOCK_LOCK:
                _BLOCKED_UNTIL[name] = monotonic() + _BLOCK_COOLDOWN_SECONDS
        if "items" in event or "error" in event:
            result = event
    if timed_out or monotonic() >= deadline or result.get("error") == "timeout":
        raise RuntimeError("Веб-поиск недоступен: истекло общее время ожидания (12 секунд).")
    if result.get("error") == "blocked":
        raise RuntimeError("Поисковики временно ограничили запросы или требуют CAPTCHA. Повторных запросов к заблокированным сервисам не будет в течение 5 минут.")
    if result.get("error") == "empty":
        return []
    if process.returncode or "items" not in result:
        raise RuntimeError("Веб-поиск недоступен. Проверьте интернет или прокси и установку ddgs из requirements.txt.")
    return result["items"]


def web_search(query: str) -> dict[str, Any]:
    """Search the public web and return relevant titles, snippets, and source URLs."""
    deadline = monotonic() + _TIMEOUT_SECONDS
    query = query.strip()
    if len(query) > 200:
        raise ValueError("Search query cannot exceed 200 characters.")
    # Remove phrase-search quotes, preserving apostrophes in names and technical punctuation.
    query = query.translate(str.maketrans("", "", '\"«»“”„‟＂')).strip()
    if len(query) < 2:
        raise ValueError("Search query must contain at least 2 characters after removing quotes.")

    backend = os.environ.get("GRUB_SEARCH_BACKEND", "yahoo").strip().lower()
    if backend not in _SEARCH_BACKENDS:
        raise ValueError("Unknown GRUB_SEARCH_BACKEND; choose " + ", ".join(sorted(_SEARCH_BACKENDS)))
    items = _run_search(query, backend, deadline)

    results: list[dict[str, str]] = []
    for item in items[:_FETCH_RESULTS]:
        if not isinstance(item, dict):
            continue
        raw_url = item.get("href") or item.get("url")
        if not isinstance(raw_url, str):
            continue
        try:
            result_url = _unwrap_result_url(raw_url)
        except ValueError:
            continue
        title = item.get("title")
        snippet = item.get("body") or item.get("snippet") or ""
        if not result_url or not isinstance(title, str) or not title.strip():
            continue
        results.append({
            "title": re.sub(r"\s+", " ", title).strip()[:_MAX_FIELD_LENGTH],
            "url": result_url,
            "snippet": re.sub(r"\s+", " ", snippet).strip()[:_MAX_FIELD_LENGTH] if isinstance(snippet, str) else "",
        })

    logging.getLogger("grub.search").debug("Search backend=%s raw_results=%d valid_results=%d", backend, len(items), len(results))
    if not results:
        raise RuntimeError("Веб-поиск не вернул подходящих результатов. Попробуйте уточнить запрос.")

    ranked = _rank_results(query, results)[:_MAX_RESULTS]
    if monotonic() >= deadline:
        raise RuntimeError("Веб-поиск недоступен: истекло общее время ожидания (12 секунд).")
    return {
        "query": query,
        "provider": "DDGS",
        "results": ranked,
    }
