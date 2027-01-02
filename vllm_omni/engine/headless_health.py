# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Opt-in readiness probe for a headless stage launcher."""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import msgspec
import zmq
from vllm.logger import init_logger

logger = init_logger(__name__)


class HeadlessHealthServer:
    """Report ready only when the head can route to every local replica."""

    def __init__(
        self,
        *,
        host: str,
        port: int,
        master_address: str,
        master_port: int,
        stage_id: int,
        replica_count: int,
    ) -> None:
        self._master_address = master_address
        self._master_port = master_port
        self._stage_id = stage_id
        self._replica_count = replica_count
        self._replicas: list[int] = []
        self._deployment_id: str | None = None
        self._stopping = False
        self._lock = threading.Lock()
        probe = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path != "/health":
                    self.send_error(404)
                    return
                ready = probe.is_ready()
                body = b'{"ready":true}' if ready else b'{"ready":false}'
                self.send_response(200 if ready else 503)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                # Kubernetes probes should not produce one log per request.
                pass

        self._server = ThreadingHTTPServer((host, port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, name="headless-health", daemon=True)

    def start(self) -> None:
        self._thread.start()
        logger.info("[Headless] Readiness probe listening on %s", self._server.server_address)

    @property
    def address(self) -> tuple[str, int]:
        """Return the bound host and port, including an assigned port for tests."""
        host, port = self._server.server_address[:2]
        return str(host), int(port)

    def add_replica(self, replica_id: int, deployment_id: str) -> None:
        with self._lock:
            if not deployment_id or (self._deployment_id is not None and self._deployment_id != deployment_id):
                raise RuntimeError("Headless readiness requires registrations from the same head deployment")
            if replica_id in self._replicas:
                raise RuntimeError(f"Headless readiness received duplicate replica id {replica_id}")
            self._deployment_id = deployment_id
            self._replicas.append(replica_id)

    def mark_stopping(self) -> None:
        with self._lock:
            self._stopping = True

    def close(self) -> None:
        self.mark_stopping()
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()

    def is_ready(self) -> bool:
        with self._lock:
            if self._stopping or len(self._replicas) != self._replica_count:
                return False
            payload = {
                "query": "replica_readiness",
                "stage_id": self._stage_id,
                "replica_ids": list(self._replicas),
                "deployment_id": self._deployment_id,
            }
        # Each HTTP request owns its socket. ZMQ sockets cannot cross threads.
        with zmq.Context() as ctx, ctx.socket(zmq.DEALER) as sock:
            sock.linger = 0
            try:
                sock.connect(f"tcp://{self._master_address}:{self._master_port}")
                sock.send(msgspec.msgpack.encode(payload))
                if not sock.poll(1000):
                    return False
                response = msgspec.msgpack.decode(sock.recv())
            except (zmq.ZMQError, msgspec.DecodeError):
                return False
        with self._lock:
            return not self._stopping and isinstance(response, dict) and response.get("ready") is True
