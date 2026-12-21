"""Rhythmbox playlists over MPRIS; no shell, audio files, or player database edits."""
from __future__ import annotations

import json
import re
import subprocess
import time
from difflib import SequenceMatcher
from typing import Any

PLAY_PLAYLIST_SCHEMA = {
    "type": "object", "properties": {
        "name": {"type": "string", "minLength": 1, "maxLength": 200,
                 "description": "Exact playlist name requested by the user. Omit for Work. Never substitute a suggested name without user confirmation."}
    }, "additionalProperties": False,
}
STOP_MUSIC_SCHEMA = {"type": "object", "properties": {}, "additionalProperties": False}


def normalized(text: str) -> str:
    return " ".join(text.casefold().strip().split())


class RhythmboxPlayer:
    """Small synchronous MPRIS adapter. All calls have bounded timeouts."""
    SERVICE = "org.mpris.MediaPlayer2.rhythmbox"
    PATH = "/org/mpris/MediaPlayer2"
    PLAYER = "org.mpris.MediaPlayer2.Player"
    PLAYLISTS = "org.mpris.MediaPlayer2.Playlists"

    def _bus(self, *args: str) -> Any:
        try:
            result = subprocess.run(
                ["busctl", "--user", "--json=short", "--auto-start=no", "--timeout=3", *args],
                capture_output=True, text=True, timeout=4, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"Не удалось связаться с Rhythmbox: {exc}") from exc
        if result.returncode:
            raise RuntimeError(f"Ошибка D-Bus Rhythmbox: {result.stderr.strip()[:400]}")
        if not result.stdout.strip():
            return None
        try:
            return json.loads(result.stdout)["data"]
        except (ValueError, KeyError, TypeError) as exc:
            raise RuntimeError("Некорректный ответ busctl.") from exc

    def running(self) -> bool:
        data = self._bus("call", "org.freedesktop.DBus", "/org/freedesktop/DBus",
                         "org.freedesktop.DBus", "NameHasOwner", "s", self.SERVICE)
        return bool(data[0])

    def ensure_started(self) -> None:
        if self.running():
            return
        try:
            process = subprocess.Popen(["rhythmbox"], stdin=subprocess.DEVNULL,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                       start_new_session=True)
        except OSError as exc:
            raise RuntimeError(f"Не удалось запустить Rhythmbox: {exc}") from exc
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            process.poll()
            if self.running():
                return
            time.sleep(0.2)
        raise RuntimeError("Rhythmbox не предоставил интерфейс MPRIS за 10 секунд. Проверьте плагин MPRIS.")

    def property(self, interface: str, name: str) -> Any:
        return self._bus("get-property", self.SERVICE, self.PATH, interface, name)

    def call(self, interface: str, method: str, *args: str) -> Any:
        return self._bus("call", self.SERVICE, self.PATH, interface, method, *args)

    def playlists(self) -> list[tuple[str, str]]:
        self.ensure_started()
        count = self.property(self.PLAYLISTS, "PlaylistCount")
        if not isinstance(count, int) or count > 10000:
            raise RuntimeError("Некорректное или слишком большое число плейлистов.")
        orderings = self.property(self.PLAYLISTS, "Orderings")
        rows = self.call(self.PLAYLISTS, "GetPlaylists", "uusb", "0", str(count), orderings[0], "false")
        return [(row[0], row[1]) for row in rows[0] if row[1].strip()]

    def play(self, playlist_id: str) -> str:
        active = self.property(self.PLAYLISTS, "ActivePlaylist")
        same = active[0] and active[1][0] == playlist_id
        if same and self.property(self.PLAYER, "PlaybackStatus") == "Playing":
            return "already_playing"
        if same:
            self.call(self.PLAYER, "Play")
        else:
            self.call(self.PLAYLISTS, "ActivatePlaylist", "o", playlist_id)
        # A successful method return alone is not evidence of audible playback.
        for _ in range(10):
            active = self.property(self.PLAYLISTS, "ActivePlaylist")
            if active[0] and active[1][0] == playlist_id and self.property(self.PLAYER, "PlaybackStatus") == "Playing":
                return "playing"
            time.sleep(0.1)
        raise RuntimeError("Команда отправлена, но воспроизведение выбранного плейлиста не подтверждено.")

    def stop(self) -> None:
        if self.running():
            self.call(self.PLAYER, "Stop")
            if self.property(self.PLAYER, "PlaybackStatus") == "Playing":
                raise RuntimeError("Rhythmbox не подтвердил остановку музыки.")

    def owner(self) -> str | None:
        if not self.running():
            return None
        data = self._bus("call", "org.freedesktop.DBus", "/org/freedesktop/DBus",
                         "org.freedesktop.DBus", "GetNameOwner", "s", self.SERVICE)
        return data[0]

    def stop_playlist(self, owner: str, playlist_id: str) -> bool:
        """Stop only the recorded player instance if its source still matches."""
        if self.owner() != owner:
            return False
        active = self._bus("get-property", owner, self.PATH, self.PLAYLISTS, "ActivePlaylist")
        if not active[0] or active[1][0] != playlist_id:
            return False
        if self._bus("get-property", owner, self.PATH, self.PLAYER, "PlaybackStatus") == "Stopped":
            return False
        self._bus("call", owner, self.PATH, self.PLAYER, "Stop")
        if self._bus("get-property", owner, self.PATH, self.PLAYER, "PlaybackStatus") == "Playing":
            raise RuntimeError("Rhythmbox не подтвердил остановку музыки.")
        return True


class PlaylistTools:
    """In-session suggestions; confirmation comes from user text, never tool arguments."""
    def __init__(self, player: RhythmboxPlayer | None = None) -> None:
        self.player = player if player is not None else RhythmboxPlayer()
        self.pending: list[str] = []
        self._cancelled: list[str] = []
        self._user_text = ""
        self.work_active = False
        self._work_playback: tuple[str, str] | None = None

    def begin_turn(self, text: str) -> str | None:
        """Consume the previous question once. A different request cancels it."""
        candidates, self.pending = self.pending, []
        self._cancelled = candidates
        self._user_text = normalized(text)
        answer = re.sub(r"[.!?]+$", "", self._user_text).strip()
        choice = None
        if len(candidates) == 1 and answer in {"да", "ага", "угу", "давай", "подтверждаю", "да включи", "yes", "yes please"}:
            choice = candidates[0]
        for index, name in enumerate(candidates, 1):
            if answer in {normalized(name), str(index), f"номер {index}"}:
                choice = name
        if choice:
            self._cancelled = []
        return choice

    def play_playlist(self, name: str = "Work") -> dict[str, Any]:
        if not isinstance(name, str) or not name.strip() or len(name) > 200:
            raise ValueError("Название плейлиста должно содержать от 1 до 200 символов.")
        if self.pending:
            return self._question()
        if normalized(name) in {normalized(item) for item in self._cancelled} and normalized(name) not in self._user_text:
            raise RuntimeError("Предыдущее предложение отменено новым запросом пользователя.")
        return self._play_named(name, suggest=True)

    def play_work_playlist(self) -> dict[str, Any]:
        return self._play_named("Work", suggest=False)

    def _play_named(self, name: str, *, suggest: bool) -> dict[str, Any]:
        playlists = self.player.playlists()
        exact = [(pid, title) for pid, title in playlists if normalized(title) == normalized(name)]
        if len(exact) > 1:
            raise RuntimeError("В Rhythmbox несколько плейлистов с одинаковым названием. Переименуйте один из них.")
        if exact:
            pid, title = exact[0]
            owner = self.player.owner() if self.work_active else None
            status = self.player.play(pid)
            if owner is not None and status == "playing":
                self._work_playback = (owner, pid)
            return {"status": status, "playlist": title,
                    "message": f"Плейлист {title} уже играет." if status == "already_playing" else f"Включён плейлист {title}."}
        if not suggest:
            return {"status": "not_found", "message": f"Плейлист {name} не найден в Rhythmbox."}
        scores = sorted(((SequenceMatcher(None, normalized(name), normalized(title)).ratio(), title)
                         for _, title in playlists), reverse=True)
        self.pending = list(dict.fromkeys(title for score, title in scores if score >= 0.55))[:3]
        if self.pending:
            return self._question()
        return {"status": "not_found", "message": f"Плейлист {name} не найден в Rhythmbox. Музыку не переключал."}

    def _question(self) -> dict[str, Any]:
        if len(self.pending) == 1:
            message = f"Ты имел в виду плейлист {self.pending[0]}? Подтверди, чтобы включить его."
        else:
            options = "; ".join(f"{i}. {name}" for i, name in enumerate(self.pending, 1))
            message = f"Нашёл похожие плейлисты: {options}. Назови нужный плейлист или его номер."
        return {"status": "confirmation_required", "suggestions": list(self.pending), "message": message}

    def stop_music(self) -> dict[str, Any]:
        self.pending = []
        self.player.stop()
        self._work_playback = None
        return {"status": "stopped", "message": "Музыка остановлена."}

    def stop_work_music(self) -> bool:
        stopped = self._work_playback is not None and self.player.stop_playlist(*self._work_playback)
        self._work_playback = None
        self.work_active = False
        return stopped
