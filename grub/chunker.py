"""Incrementally split text into sentences and bounded phrases."""

from __future__ import annotations

import re


_SENTENCE_END = re.compile(r"""[.!?…]+["'»”’\)\]]*(?=\s)""")
_PHRASE_END = re.compile(r"[,;:](?=\s)|(?<=\s)[—–](?=\s)")
_WHITESPACE = re.compile(r"\s+")
_ABBREVIATION = re.compile(
    r"\b(?:[А-ЯЁA-Z]\.)*[А-ЯЁA-Z]\.$",
)
_SHORT_FORMS = re.compile(
    r"\b(?:г|ул|д|им|рис|стр|см|напр|проф|тов|mr|mrs|ms|dr|prof|vs|e\.g|i\.e)\.$",
    re.IGNORECASE,
)
_COMPOUND = re.compile(r"(?<!\w)и\s+т\.\s*[дп](?=\.|$)", re.IGNORECASE)
_COMPOUND_PREFIX = re.compile(r"(?<!\w)т\.$", re.IGNORECASE)
_OPTIONAL_END = re.compile(r"(?:\b(?:etc|руб|коп)\.|\bт\.\s*[дп]\.)$", re.IGNORECASE)
_CLOSING = "\"'»”’)]"


class SentenceChunker:
    """Retain whitespace so joining emitted pieces reproduces the input.

    Boundary whitespace belongs to the next piece. A trailing punctuation
    run stays buffered until its right context arrives, or until flush().
    """

    def __init__(self) -> None:
        self._buffer = ""

    def feed(self, fragment: str) -> list[str]:
        """Append text and return the sentences or phrases ready so far."""
        self._buffer += fragment
        ready = []
        while boundary := self._next_boundary():
            ready.append(self._buffer[:boundary])
            self._buffer = self._buffer[boundary:]
        return ready

    def flush(self) -> list[str]:
        """Return the remaining text, if any, and reset the buffer."""
        remaining, self._buffer = self._buffer, ""
        return [remaining] if remaining else []

    def _next_boundary(self) -> int:
        text = self._buffer
        # Ignore leading whitespace when counting the length of a phrase.
        offset = len(text) - len(text.lstrip())
        if offset == len(text):
            return 0
        soft, target = offset + 150, offset + 250

        boundaries = []
        waiting_for_context = False
        for match in _SENTENCE_END.finditer(text):
            end = match.end()
            if end > target:
                break
            punctuation = match.group().rstrip(_CLOSING)
            if punctuation == ".":
                prefix = text[:end].rstrip(_CLOSING)
                if _COMPOUND_PREFIX.search(prefix) or _SHORT_FORMS.search(prefix) or _ABBREVIATION.search(prefix):
                    continue
                if _OPTIONAL_END.search(prefix):
                    following = text[end:].lstrip()
                    if not following:
                        waiting_for_context = True
                        break
                    if following[0].islower():
                        continue
            boundaries.append(end)
            break
        for match in _PHRASE_END.finditer(text, soft):
            if match.end() <= target:
                boundaries.append(match.end())
            break
        if boundaries:
            return min(boundaries)
        if waiting_for_context or len(text) <= target:
            return 0

        compound_spans = [match.span() for match in _COMPOUND.finditer(text)]
        last_space = 0
        for match in _WHITESPACE.finditer(text, offset):
            boundary = match.start()
            if any(start < boundary < end for start, end in compound_spans):
                continue
            if _COMPOUND_PREFIX.search(text[:boundary]):
                continue
            if boundary > target:
                # A single unbroken term may exceed the target.
                return last_space or boundary
            last_space = boundary
        return last_space
