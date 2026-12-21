"""Open the user's ChatGPT launcher only after checking its Hiddify route."""

import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path


def _kar_selected() -> bool:
    db = Path.home() / ".local/share/hiddify/db.sqlite"
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=1)) as connection:
        rows = connection.execute("SELECT name FROM profile_entries WHERE active = 1").fetchall()
    return len(rows) == 1 and str(rows[0][0]).strip().casefold() == "karvpn subscription"


def open_work_desktop() -> dict[str, str]:
    reason = "Не удалось открыть Hiddify."
    try:
        desktop = Path.home() / ".local/share/applications/hiddify.desktop"
        subprocess.run(["gio", "launch", str(desktop)], check=True, timeout=5,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        reason = "Не удалось проверить выбранный профиль Hiddify."
        if not _kar_selected():
            return {"status": "blocked", "message": "KarVPN не выбран. ChatGPT не запускал."}

        reason = "Проверка соединения через Hiddify не прошла."
        # -q ignores curlrc. An empty no-proxy list prevents environment bypass.
        probe = subprocess.run([
            "curl", "-q", "--silent", "--proxy", "http://127.0.0.1:10809", "--noproxy", "",
            "--max-time", "5", "--output", "/dev/null", "--write-out", "%{http_code}",
            "https://www.gstatic.com/generate_204",
        ], check=True, capture_output=True, text=True, timeout=6)
        if probe.stdout != "204":
            return {"status": "blocked", "message": f"{reason} ChatGPT не запускал."}

        reason = "Не удалось проверить профиль Hiddify после проверки связи."
        if not _kar_selected():
            return {"status": "blocked", "message": "Профиль Hiddify изменился. ChatGPT не запускал."}
    except (OSError, subprocess.SubprocessError, sqlite3.Error):
        return {"status": "blocked", "message": f"{reason} ChatGPT не запускал."}

    try:
        subprocess.Popen([str(Path.home() / ".local/bin/chatgpt-hiddify")],
                         start_new_session=True, stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        return {"status": "error", "message": "Не удалось запустить ChatGPT Desktop."}
    return {"status": "launch_requested", "message": "Соединение проверено. Запускаю ChatGPT."}
