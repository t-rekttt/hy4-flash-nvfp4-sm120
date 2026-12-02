# SPDX-License-Identifier: Apache-2.0
"""Tests for response validation and persistent connection use in the prefill screen."""

from __future__ import annotations

import json
import time
import unittest
from unittest.mock import patch

from benchmarks.swa_prefill import ChatCompletionsClient


class FakeResponse:
    def __init__(self, body: bytes, status: int = 200, will_close: bool = False):
        self.body = body
        self.status = status
        self.will_close = will_close

    def read(self) -> bytes:
        return self.body


class FakeConnection:
    instances: list["FakeConnection"] = []
    responses: list[FakeResponse] = []
    request_error: Exception | None = None

    def __init__(self, host, port=None, timeout=None):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.connected = False
        self.request_targets: list[str] = []
        self.request_headers: list[dict[str, str]] = []
        self.close_calls = 0
        type(self).instances.append(self)

    def connect(self):
        self.connected = True

    def request(self, method, target, body=None, headers=None):
        if self.request_error is not None:
            raise self.request_error
        self.request_targets.append(target)
        self.request_headers.append(dict(headers or {}))

    def getresponse(self):
        if not type(self).responses:
            raise AssertionError(
                "unexpected extra request: no FakeResponse queued to return"
            )
        return type(self).responses.pop(0)

    def close(self):
        self.close_calls += 1
        self.connected = False


class SwaPrefillTests(unittest.TestCase):
    def setUp(self):
        FakeConnection.instances = []
        FakeConnection.responses = []
        FakeConnection.request_error = None
        self.connection_patcher = patch(
            "benchmarks.swa_prefill.http.client.HTTPConnection", FakeConnection
        )
        self.connection_patcher.start()
        self.addCleanup(self.connection_patcher.stop)

    def client(self, api_key=None) -> ChatCompletionsClient:
        return ChatCompletionsClient(
            "http://localhost:8000/v1/chat/completions?trace=1",
            timeout=10,
            api_key=api_key,
        )

    def test_reuses_one_connection_and_preserves_request_target(self):
        body = json.dumps({"usage": {"prompt_tokens": 12}}).encode()
        FakeConnection.responses = [FakeResponse(body), FakeResponse(body)]
        client = self.client()
        client.connect()
        first = client.request({"messages": []})
        second = client.request({"messages": []})

        self.assertEqual(len(FakeConnection.instances), 1)
        connection = FakeConnection.instances[0]
        self.assertTrue(connection.connected)
        self.assertEqual(connection.request_targets, [
            "/v1/chat/completions?trace=1",
            "/v1/chat/completions?trace=1",
        ])
        self.assertEqual(first[1], 12)
        self.assertEqual(second[1], 12)
        client.close()
        self.assertEqual(connection.close_calls, 1)

    def test_adds_the_api_key_as_a_bearer_header(self):
        FakeConnection.responses = [
            FakeResponse(b'{"usage":{"prompt_tokens":12}}')
        ]
        client = self.client(api_key="test-key")
        client.connect()
        client.request({"messages": []})
        self.assertEqual(
            FakeConnection.instances[0].request_headers[0]["Authorization"],
            "Bearer test-key",
        )

    def test_request_timer_stops_before_json_parsing(self):
        FakeConnection.responses = [
            FakeResponse(b'{"usage":{"prompt_tokens":12}}')
        ]
        client = self.client()
        client.connect()
        events = []
        real_json_loads = json.loads

        def fake_perf_counter():
            events.append("timer")
            return 1.0 if events.count("timer") == 1 else 3.0

        def tracked_json_loads(data):
            events.append("parse")
            return real_json_loads(data)

        with patch("benchmarks.swa_prefill.time.perf_counter", fake_perf_counter):
            with patch("benchmarks.swa_prefill.json.loads", tracked_json_loads):
                _, _, elapsed = client.request({"messages": []})

        self.assertEqual(events, ["timer", "timer", "parse"])
        self.assertEqual(elapsed, 2.0)
        self.assertEqual(FakeConnection.instances[0].close_calls, 0)

    def test_fake_connection_reports_an_unexpected_extra_request(self):
        connection = FakeConnection("localhost", 8000, timeout=10)
        with self.assertRaisesRegex(AssertionError, "unexpected extra request"):
            connection.getresponse()

    def test_rejects_malformed_url_ports_without_traceback(self):
        for url in ("http://localhost:abc/", "http://localhost:99999/", "http://localhost:/path"):
            with self.subTest(url=url):
                with self.assertRaisesRegex(SystemExit, "--url is invalid"):
                    ChatCompletionsClient(url, timeout=10)

    def test_reports_invalid_json_as_a_concise_request_failure(self):
        FakeConnection.responses = [FakeResponse(b"<html>proxy error</html>")]
        client = self.client()
        client.connect()
        with self.assertRaisesRegex(SystemExit, "request failed"):
            client.request({"messages": []})
        self.assertEqual(FakeConnection.instances[0].close_calls, 1)

    def test_reports_http_error_status_and_response_detail(self):
        FakeConnection.responses = [
            FakeResponse(b'{"error":"overloaded"}', status=503)
        ]
        client = self.client()
        client.connect()
        with self.assertRaisesRegex(SystemExit, 'HTTP status 503: {"error":"overloaded"}'):
            client.request({"messages": []})
        self.assertEqual(FakeConnection.instances[0].close_calls, 1)

    def test_rejects_redirect_responses(self):
        FakeConnection.responses = [FakeResponse(b"redirected", status=302)]
        client = self.client()
        client.connect()
        with self.assertRaisesRegex(SystemExit, "HTTP status 302"):
            client.request({"messages": []})
        self.assertEqual(FakeConnection.instances[0].close_calls, 1)

    def test_rejects_server_closing_connection_between_samples(self):
        FakeConnection.responses = [
            FakeResponse(b'{"usage":{"prompt_tokens":12}}', will_close=True)
        ]
        client = self.client()
        client.connect()
        with self.assertRaisesRegex(SystemExit, "closed the keep-alive connection"):
            client.request({"messages": []})
        self.assertEqual(FakeConnection.instances[0].close_calls, 1)

    def test_rejects_non_object_json_response(self):
        FakeConnection.responses = [FakeResponse(b"[]")]
        client = self.client()
        client.connect()
        with self.assertRaisesRegex(SystemExit, "JSON object"):
            client.request({"messages": []})
        self.assertEqual(FakeConnection.instances[0].close_calls, 1)

    def test_rejects_missing_or_null_usage(self):
        for body in (b"{}", b'{"usage": null}', b'{"usage": []}'):
            with self.subTest(body=body):
                FakeConnection.responses = [FakeResponse(body)]
                client = self.client()
                client.connect()
                with self.assertRaisesRegex(SystemExit, "usage object"):
                    client.request({"messages": []})
                self.assertEqual(FakeConnection.instances[-1].close_calls, 1)

    def test_reports_connection_reset_without_traceback(self):
        FakeConnection.request_error = ConnectionResetError("peer reset")
        client = self.client()
        client.connect()
        with self.assertRaisesRegex(SystemExit, "request failed"):
            client.request({"messages": []})
        self.assertEqual(FakeConnection.instances[0].close_calls, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
