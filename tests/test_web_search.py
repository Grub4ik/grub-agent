import importlib
import json
import io
import os
import subprocess
import sys
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ddgs.ddgs import DDGS
from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException
import grub.search_worker as worker
from grub.search_worker import GuardedDDGS

search = importlib.import_module("grub.tools.web_search")


class WebSearchTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"GRUB_SEARCH_BACKEND": "auto"})
        self.env.start()
        search._BLOCKED_UNTIL.clear()

    def tearDown(self):
        self.env.stop()
        search._BLOCKED_UNTIL.clear()

    def test_adapter_filters_and_ranks_without_changing_query(self):
        items = [
            {"title": "Unrelated", "href": "https://example.com/other", "body": "Other"},
            {"title": "Python docs", "href": "https://docs.python.org/", "body": " Python  documentation "},
            {"title": "Unsafe", "href": "javascript:alert(1)", "body": ""},
            {"title": "Relative Brave", "href": "/go/v1/abc", "body": ""},
            {"title": "", "href": "https://example.com", "body": "empty"},
            {"title": "Malformed", "href": "http://[", "body": ""},
            {"title": "Redirect", "href": "https://duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2F", "body": "link"},
            {"title": "Unsafe redirect", "href": "https://duckduckgo.com/l/?uddg=file%3A%2F%2F%2Fetc%2Fpasswd"},
        ]
        with patch.object(search, "_run_search", return_value=items) as client:
            result = search.web_search(" Python docs ")
        self.assertEqual(client.call_args.args[:2], ("Python docs", "auto"))
        self.assertEqual(result["query"], "Python docs")
        self.assertEqual(result["provider"], "DDGS")
        self.assertEqual(result["results"][0]["url"], "https://docs.python.org/")
        self.assertEqual(result["results"][0]["snippet"], "Python documentation")
        self.assertEqual(len(result["results"]), 3)
        self.assertEqual(items[1]["body"], " Python  documentation ")

    def test_query_and_backend_limits_before_process_start(self):
        for value in ("", "x", "x" * 201):
            with patch.object(search, "_run_search") as client, self.assertRaises(ValueError):
                search.web_search(value)
            client.assert_not_called()
        with patch.dict(os.environ, {"GRUB_SEARCH_BACKEND": "not-an-engine"}), patch.object(search, "_run_search") as client:
            with self.assertRaisesRegex(ValueError, "GRUB_SEARCH_BACKEND"):
                search.web_search("query")
            client.assert_not_called()

    def test_phrase_quotes_removed_but_names_and_technical_punctuation_preserved(self):
        items = [{"title": "Result", "href": "https://example.org", "body": "Snippet"}]
        for value, expected in (
            ('"Doom demands a banana split" meme origin', 'Doom demands a banana split meme origin'),
            ('«Python» “3.12” „.NET‟ ＂C++＂ C# 192.168.0.42 O\'Connor O’Connor',
             "Python 3.12 .NET C++ C# 192.168.0.42 O'Connor O’Connor"),
        ):
            with self.subTest(value=value), patch.object(search, "_run_search", return_value=items) as client:
                result = search.web_search(value)
                self.assertEqual(client.call_args.args[0], expected)
                self.assertEqual(result["query"], expected)

    def test_quote_only_query_rejected_without_network_request(self):
        with patch.object(search, "_run_search") as client:
            with self.assertRaises(ValueError):
                search.web_search('"«»“”"')
            client.assert_not_called()

    def test_backend_configuration(self):
        with patch.dict(os.environ, {"GRUB_SEARCH_BACKEND": " Yahoo "}), patch.object(search, "_run_search", return_value=[]) as client:
            with self.assertRaises(RuntimeError):
                search.web_search("query")
        self.assertEqual(client.call_args.args[:2], ("query", "yahoo"))

    def test_default_backend_is_yahoo(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(search, "_run_search", return_value=[]) as client:
            with self.assertRaises(RuntimeError):
                search.web_search("query")
        self.assertEqual(client.call_args.args[1], "yahoo")

    def test_deadline_includes_result_processing(self):
        with patch.object(search, "monotonic", side_effect=[0, 13]), patch.object(search, "_run_search", return_value=[
            {"title": "Result", "href": "https://example.org", "body": "Snippet"}
        ]):
            with self.assertRaisesRegex(RuntimeError, "время ожидания"):
                search.web_search("query")

    def test_result_count_and_field_limits(self):
        items = [{"title": "x"*1500, "href": f"https://example.org/{i}", "body": "y"*1500} for i in range(20)]
        with patch.object(search, "_run_search", return_value=items):
            result = search.web_search("query")
        self.assertEqual(len(result["results"]), 6)
        self.assertTrue(all(len(item["title"]) == 1200 and len(item["snippet"]) == 1200
                            for item in result["results"]))

    def test_empty_results(self):
        with patch.object(search, "_run_search", return_value=[]):
            with self.assertRaisesRegex(RuntimeError, "не вернул"):
                search.web_search("query")

    def test_worker_request_and_cooldown_without_retries(self):
        output = '\n'.join(map(json.dumps, [{"blocked": "brave"}, {"items": []}]))
        with patch.object(search.subprocess, "Popen") as popen, patch.object(search, "getproxies", return_value={"https": "http://127.0.0.1:1234"}):
            process = popen.return_value.__enter__.return_value
            process.communicate.return_value = (output, None)
            process.returncode = 0
            search._run_search("query", "auto", search.monotonic()+12)
            payload = json.loads(process.communicate.call_args.args[0])
            self.assertEqual(payload["proxy"], "http://127.0.0.1:1234")
            self.assertEqual(payload["backend"], "auto")
            self.assertIn("brave", search._BLOCKED_UNTIL)
            self.assertLessEqual(process.communicate.call_args.kwargs["timeout"], 12)
            search._run_search("query", "auto", search.monotonic()+12)
            self.assertIn("brave", json.loads(process.communicate.call_args.args[0])["blocked"])
            calls = popen.call_count
            with self.assertRaisesRegex(RuntimeError, "заблокировал"):
                search._run_search("query", "brave", search.monotonic()+12)
            self.assertEqual(popen.call_count, calls)

    def test_worker_errors_not_retried(self):
        for error, text in (("blocked", "ограничили"), ("timeout", "время ожидания"), ("network", "недоступен")):
            with self.subTest(error=error), patch.object(search.subprocess, "Popen") as popen:
                process = popen.return_value.__enter__.return_value
                process.communicate.return_value = (json.dumps({"error": error}), None)
                process.returncode = 0
                with self.assertRaisesRegex(RuntimeError, text):
                    search._run_search("query", "auto", search.monotonic()+12)
                popen.assert_called_once()
                process.communicate.assert_called_once()

    def test_cooldown_expires(self):
        search._BLOCKED_UNTIL["yahoo"] = search.monotonic()-1
        with patch.object(search.subprocess, "Popen") as popen:
            process = popen.return_value.__enter__.return_value
            process.communicate.return_value = ('{"items": []}', None)
            process.returncode = 0
            search._run_search("query", "yahoo", search.monotonic()+12)
        self.assertNotIn("yahoo", json.loads(process.communicate.call_args.args[0])["blocked"])

    def test_real_hung_process_is_killed_and_block_events_retained(self):
        command = (sys.executable, "-u", "-c", 'import time; print(\'{"blocked":"brave"}\',flush=True); time.sleep(30)')
        processes = []
        original = subprocess.Popen
        def start(*args, **kwargs):
            process = original(*args, **kwargs)
            processes.append(process)
            return process
        started = time.monotonic()
        with patch.object(search, "_WORKER_COMMAND", command), patch.object(search.subprocess, "Popen", side_effect=start):
            with self.assertRaisesRegex(RuntimeError, "время ожидания"):
                search._run_search("query", "auto", search.monotonic()+0.3)
        self.assertLess(time.monotonic()-started, 2)
        self.assertIsNotNone(processes[0].poll())
        self.assertIn("brave", search._BLOCKED_UNTIL)

    def test_invalid_worker_output_and_launch_failure(self):
        with patch.object(search.subprocess, "Popen") as popen:
            process = popen.return_value.__enter__.return_value
            process.communicate.return_value = ('not json\n[]', None)
            process.returncode = 1
            with self.assertRaisesRegex(RuntimeError, "недоступен"):
                search._run_search("query", "auto", search.monotonic()+12)
        with patch.object(search.subprocess, "Popen", side_effect=OSError("failed")):
            with self.assertRaisesRegex(RuntimeError, "процесс"):
                search._run_search("query", "auto", search.monotonic()+12)

    def test_youtube_fallback_accepts_adapter_results_and_provider(self):
        youtube = importlib.import_module("grub.tools.youtube")
        payload = {"query": "Python tutorial YouTube", "provider": "DDGS",
                   "results": [{"title": "Python tutorial", "url": "https://www.youtube.com/watch?v=abcdefghijk", "snippet": "Learn Python"}]}
        with patch.object(youtube, "web_search", return_value=payload):
            result = youtube._search_youtube_web("Python tutorial")
        self.assertIsNotNone(result)
        self.assertEqual(result["provider"], "DDGS")
        self.assertEqual(result["id"], "abcdefghijk")


class SearchServiceGuardTests(unittest.TestCase):
    def engine(self, name="yahoo", status=200, text="<html>results</html>"):
        return SimpleNamespace(name=name, http_client=SimpleNamespace(
            request=Mock(return_value=SimpleNamespace(status_code=status, text=text))))

    def test_blocked_engine_excluded_from_auto_and_explicit_backend(self):
        emit = Mock()
        client = GuardedDDGS(blocked={"brave"}, emit=emit)
        with patch.object(DDGS, "_get_engines", return_value=[self.engine("brave"), self.engine("yahoo")]):
            self.assertEqual([e.name for e in client._get_engines("text", "auto")], ["yahoo"])
        with patch.object(DDGS, "_get_engines", return_value=[self.engine("brave")]):
            with self.assertRaises(RatelimitException):
                client._get_engines("text", "brave")

    def test_block_response_prevents_next_http_request_to_service(self):
        for name, status, text in (("yahoo", 403, ""), ("brave", 429, ""),
                                   ("duckduckgo", 202, ""),
                                   ("startpage", 200, "<title>Startpage Blocked</title>"),
                                   ("duckduckgo", 200, '<form id="challenge-form">')):
            with self.subTest(name=name, status=status):
                engine = self.engine(name, status, text)
                request = engine.http_client.request
                emit = Mock()
                client = GuardedDDGS(blocked=set(), emit=emit)
                client._guard_request(engine)
                for _ in range(2):
                    with self.assertRaises(RatelimitException):
                        engine.http_client.request("GET", "https://example.org")
                request.assert_called_once()
                emit.assert_called_once_with({"blocked": name})

    def test_success_and_network_error_do_not_trigger_block(self):
        engine = self.engine()
        emit = Mock()
        client = GuardedDDGS(blocked=set(), emit=emit)
        request = engine.http_client.request
        client._guard_request(engine)
        self.assertEqual(engine.http_client.request("GET", "url").status_code, 200)
        request.side_effect = TimeoutException("timeout")
        with self.assertRaises(TimeoutException):
            engine.http_client.request("GET", "url")
        emit.assert_not_called()

    def test_worker_api_options_and_output(self):
        request = {"query": "query", "proxy": None, "backend": "yahoo", "blocked": [], "timeout": 12}
        output = io.StringIO()
        with patch.object(worker, "GuardedDDGS") as client, patch.object(worker.sys, "stdin", io.StringIO(json.dumps(request))), patch.object(worker.sys, "stdout", output):
            client.return_value.text.return_value = [{"title": "Result", "href": "https://example.org"}]
            worker.main()
        client.return_value.text.assert_called_once_with(
            "query", region="ru-ru", safesearch="on", max_results=12, backend="yahoo",
        )
        self.assertEqual(json.loads(output.getvalue())["items"][0]["href"], "https://example.org")

    def test_worker_classifies_errors_without_leaking_details(self):
        request = {"query": "query", "proxy": None, "backend": "yahoo", "blocked": [], "timeout": 12}
        for exc, code in ((RatelimitException("limited"), "blocked"), (TimeoutException("timeout"), "timeout"),
                          (DDGSException("No results found."), "empty"), (OSError("secret proxy address"), "network"),
                          (ValueError("unexpected"), "internal")):
            output = io.StringIO()
            with self.subTest(code=code), patch.object(worker, "GuardedDDGS") as client, patch.object(worker.sys, "stdin", io.StringIO(json.dumps(request))), patch.object(worker.sys, "stdout", output):
                client.return_value.text.side_effect = exc
                client.return_value.blocked = set()
                worker.main()
            self.assertEqual(json.loads(output.getvalue()), {"error": code})

    def test_library_rate_limit_is_recorded(self):
        engine = self.engine()
        engine.http_client.request.side_effect = RatelimitException("limited")
        emit = Mock()
        client = GuardedDDGS(blocked=set(), emit=emit)
        client._guard_request(engine)
        with self.assertRaises(RatelimitException):
            engine.http_client.request("GET", "url")
        emit.assert_called_once_with({"blocked": "yahoo"})
