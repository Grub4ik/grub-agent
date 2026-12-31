"""Fixed SmartLED and Rhythmbox preset for the current Grub session."""

from typing import Any

from .playlists import PlaylistTools
from .smartled import SmartLEDTools
from .work_desktop import open_work_desktop

WORK_PROTOCOL_SCHEMA = {"type": "object", "properties": {}, "additionalProperties": False}


class WorkProtocol:
    def __init__(self, smartled: SmartLEDTools, playlists: PlaylistTools) -> None:
        self.smartled = smartled
        self.playlists = playlists

    def start(self) -> dict[str, Any]:
        self.playlists.work_active = True
        try:
            music = self.playlists.play_work_playlist()
        except (RuntimeError, OSError) as exc:
            music = {"status": "error", "message": f"Не удалось включить Work. {exc}"}

        try:
            rainbow = self.smartled.set_work_rainbow()
            if rainbow["status"] == "not_found":
                light = {"status": "not_found", "message": "Лента SmartLED не найдена."}
            else:
                confirmed = rainbow.get("execution_confirmed") is True
                light = {
                    "status": "confirmed" if confirmed else "sent_unconfirmed",
                    "message": "Режим радуги подтверждён лентой." if confirmed else "Отправил команду радуги, выполнение не подтверждено.",
                }
        except (RuntimeError, OSError) as exc:
            light = {"status": "error", "message": f"Не удалось подтвердить команду для ленты. {exc}"}

        desktop = open_work_desktop()
        return {
            "music": music, "light": light, "desktop": desktop,
            "message": f"{music['message']} {light['message']} {desktop['message']}",
        }

    def stop(self) -> dict[str, Any]:
        try:
            stopped = self.playlists.stop_work_music()
        except (RuntimeError, OSError) as exc:
            return {"status": "error", "message": f"Не удалось завершить рабочий протокол. {exc}"}
        message = ("Рабочий протокол завершён. Музыка остановлена." if stopped else
                   "Рабочий протокол завершён. Текущее воспроизведение оставил как есть.")
        return {"status": "stopped", "music_stopped": stopped, "message": message}
