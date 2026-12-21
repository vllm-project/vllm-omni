# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Single-request loopback receiver for native Cosmos3 action callbacks."""

import json
import math
import secrets
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread


class ActionReceiver:
    def __init__(self, on_action: Callable[[int, list[float]], None]):
        self.port = 0
        self.channel = {"version": 1, "token": secrets.token_hex(16)}
        self.on_action = on_action
        self.rows: list[list[float]] = []
        self.step = 0

    def accept(self, event: dict) -> None:
        actions = event.get("actions")
        step = event.get("step")
        start = len(self.rows)
        if (
            event.get("type") != "partial"
            or type(event.get("action_stream_version")) is not int
            or event["action_stream_version"] != 1
            or event.get("policy_profile") != "libero10_native_nonstream_v1"
            or event.get("total_steps") != 10
            or type(step) is not int
            or not self.step < step <= 10
            or not isinstance(actions, list)
            or not 0 < len(actions) <= 16 - start
            or event.get("action_indices") != list(range(start, start + len(actions)))
            or not all(type(i) is int for i in event["action_indices"])
        ):
            raise ValueError("Invalid or out-of-order Cosmos3 callback")
        for row in actions:
            if (
                not isinstance(row, list)
                or len(row) != 10
                or not all(type(x) in (int, float) and math.isfinite(x) for x in row)
            ):
                raise ValueError("Expected a finite 10D action")
        self.step = step
        for row in actions:
            self.on_action(len(self.rows), row.copy())
            self.rows.append(row)

    def verify(self, job: dict) -> None:
        if job.get("status") != "completed" or len(self.rows) != 16 or self.rows != job["action"]["data"]:
            raise RuntimeError("Incomplete stream or mismatch with the final action chunk")


@contextmanager
def receive_actions(port: int, on_action: Callable[[int, list[float]], None]) -> Iterator[ActionReceiver]:
    receiver = ActionReceiver(on_action)
    path = f"/internal/action_events/{receiver.channel['token']}"

    class _Handler(BaseHTTPRequestHandler):
        timeout = 1

        def do_POST(self):  # noqa: N802
            if self.path != path:
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 16384:
                    raise ValueError("Invalid body size")
                event = json.loads(self.rfile.read(size))
                if not isinstance(event, dict):
                    raise ValueError("Expected a callback object")
                receiver.accept(event)
            except (ValueError, OverflowError):
                self.send_error(400)
                return
            self.send_response(204)
            self.end_headers()

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", port), _Handler) as server:
        receiver.port = server.server_port
        thread = Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            yield receiver
        finally:
            server.shutdown()
            thread.join()
