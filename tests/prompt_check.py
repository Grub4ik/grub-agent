"""Opt-in real-Ollama prompt comparison; all tool handlers are local stubs.

Run manually, not through unittest discovery. No profile, browser, microphone,
player or Bluetooth device is accessed. JSON results go to stdout.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main
from grub.agent import AgentCore, ToolExecutor, ToolRegistry
from grub.llm import OllamaClient


def definitions(source):
    """Read explicit registry metadata without starting the application."""
    tree = ast.parse(source)
    result = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "registry" and node.func.attr == "register"):
            fields = {item.arg: item.value for item in node.keywords}
            if "name" not in fields or not isinstance(fields["name"], ast.Constant):
                continue
            # Only a named schema constant from main's imports is accepted.
            schema = fields["parameters"]
            if not isinstance(schema, ast.Name):
                raise ValueError("Expected a named schema constant")
            result.append((ast.literal_eval(fields["name"]),
                           ast.literal_eval(fields["description"]),
                           getattr(main, schema.id)))
        if isinstance(node, ast.For) and isinstance(node.iter, ast.Tuple):
            for row in node.iter.elts:
                if (isinstance(row, ast.Tuple) and len(row.elts) == 4
                        and isinstance(row.elts[0], ast.Constant)
                        and str(row.elts[0].value).startswith("smartled_")):
                    result.append((ast.literal_eval(row.elts[0]), ast.literal_eval(row.elts[1]),
                                   main.SMARTLED_EMPTY_SCHEMA))
    return result


def prompt(source):
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "SYSTEM_PROMPT" for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError("SYSTEM_PROMPT not found")


def handler(name, calls, failure):
    def stub(**arguments):
        calls.append({"name": name, "arguments": arguments})
        if name == "web_search":
            if failure:
                raise RuntimeError("Test search unavailable")
            return {"query": arguments["query"], "provider": "TEST", "results": [{
                "title": "Test evidence", "url": "https://example.org/evidence",
                "snippet": "Synthetic test evidence: the current popular meme is Лунный кот. "
                           "Python is a programming language. Tomorrow's test holiday is День фонарей.",
            }]}
        if name == "get_current_time":
            return {"datetime": "2030-12-30T12:00:00+07:00", "timezone": "+07"}
        if name == "smartled_start_effect":
            return {"status": "running", "duration_seconds": arguments.get("duration_seconds", 1800),
                    "message": "Тест: сцена запущена на 1800 секунд."}
        if name == "smartled_set_static":
            return {"status": "confirmed", "execution_confirmed": True, "requested_rgb": arguments}
        if name == "youtube_play_video":
            return {"status": "opened", "message": "Тест: страница видео открыта, воспроизведение не проверено."}
        if name == "memory_update":
            return {"status": "updated", "message": "Тест: факт сохранён."}
        return {"status": "test_stub", "message": "No external action performed."}
    return stub


def run(label, assistant_path, main_path, client):
    system = prompt(assistant_path.read_text())
    schemas = definitions(main_path.read_text())
    cases = [
        ("stable", "Объясни, что такое Python, простыми словами.", set(), False),
        ("current", "Какой сейчас самый популярный мем в интернете?", {"web_search"}, False),
        ("date", "Какой праздник завтра?", {"get_current_time", "web_search"}, False),
        ("color", "Включи красный статический свет на ленте.", {"smartled_set_static"}, False),
        ("scene", "Включи на ленте тёплую новогоднюю сцену на 30 минут.", {"smartled_start_effect"}, False),
        ("replace", "Стоп, вместо этой сцены включи красный статический свет на ленте.", {"smartled_set_static"}, False),
        ("youtube", "Открой на YouTube видео про новогодний камин.", {"youtube_play_video"}, False),
        ("memory", "Запомни: мой любимый цвет — бирюзовый.", {"memory_update"}, False),
        ("failure", "Найди в интернете актуальные новости.", {"web_search"}, True),
    ]
    client.system_prompt = system
    for name, user, expected, failure in cases:
        calls = []
        registry = ToolRegistry()
        for tool, description, parameters in schemas:
            registry.register(tool, description, parameters, handler(tool, calls, failure), "read")
        agent = AgentCore(client, registry, ToolExecutor(registry))
        client.metrics.clear()
        start = time.perf_counter()
        try:
            response = agent.run(user)
            actual = {call["name"] for call in calls}
            ok = bool(response.text) and (expected <= actual if expected else not actual)
            if name == "current":
                ok = ok and "лунный кот" in (response.text or "").lower()
            if name in {"color", "replace"}:
                ok = ok and any(call == {"name": "smartled_set_static", "arguments": {"r": 255, "g": 0, "b": 0}} for call in calls)
            if name == "scene":
                ok = ok and any(call["name"] == "smartled_start_effect" and call["arguments"].get("duration_seconds", 1800) == 1800 for call in calls)
            if name == "failure":
                ok = ok and any(not result.success for result in response.tool_results)
            print(json.dumps({"variant": label, "case": name, "ok": ok, "calls": calls,
                              "tool_errors": [result.error for result in response.tool_results if not result.success],
                              "answer": response.text, "metrics": client.metrics,
                              "seconds": round(time.perf_counter() - start, 3)}, ensure_ascii=False), flush=True)
        except Exception as exc:
            print(json.dumps({"variant": label, "case": name, "ok": False, "error": str(exc)}, ensure_ascii=False), flush=True)


class MeasuredClient(OllamaClient):
    def __init__(self):
        super().__init__()
        self.metrics = []

    def _request(self, method, path, payload=None):
        if payload is not None and path == "/api/chat":
            payload["options"].update(seed=42, temperature=0)
        result = super()._request(method, path, payload)
        if path == "/api/chat":
            self.metrics.append({"input": result.get("prompt_eval_count"),
                                 "output": result.get("eval_count"), "reason": result.get("done_reason")})
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, required=True,
                        help="Directory containing the saved assistant.py and main.py")
    args = parser.parse_args()
    client = MeasuredClient()
    try:
        run("before", args.baseline_dir / "assistant.py", args.baseline_dir / "main.py", client)
        root = Path(main.__file__).parent
        run("after", root / "grub" / "assistant.py", root / "main.py", client)
    finally:
        client.close()
