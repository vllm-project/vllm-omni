# SPDX-License-Identifier: Apache-2.0 AND OpenMDW-1.1
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""HTTP policy protocol shared by the native and remote inference services."""

import datetime
import json
import logging
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from PIL import Image

from vllm_omni.entrypoints.cosmos3.action_policy_common import decode_policy_image

log = logging.getLogger(__name__)


class ActionPolicyHTTPServer(ThreadingHTTPServer):
    """Initialize request IDs before the first connection, avoiding a thread race."""

    def __init__(self, address: tuple[str, int], service: Any) -> None:
        self.service = service
        self._req_id_lock = threading.Lock()
        self._req_id = 0
        super().__init__(address, ActionPolicyHandler)


def _save_failed_request_dump(
    *,
    dump_root: Path,
    request_id: int,
    request_json: dict[str, Any],
    error: str,
) -> None:
    """
    Dump request + error even if inference fails.
    Best-effort: will try to decode and save observation image if present.
    """
    ts = datetime.datetime.now(tz=datetime.timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ")
    out_dir = dump_root / f"{ts}_req{request_id:06d}_ERROR"
    out_dir.mkdir(parents=True, exist_ok=False)

    request_json_copy = {k: v for k, v in request_json.items() if k != "image"}
    if "image" in request_json:
        request_json_copy["image"] = "<attempted to save as observation.png>"
    (out_dir / "request.json").write_text(json.dumps(request_json_copy, indent=2), encoding="utf-8")
    (out_dir / "error.txt").write_text(error, encoding="utf-8")

    try:
        image_b64 = request_json.get("image")
        if isinstance(image_b64, str):
            obs_hwc = decode_policy_image(image_b64)
            Image.fromarray(obs_hwc).save(out_dir / "observation.png")
    except Exception:
        return


class ActionPolicyHandler(BaseHTTPRequestHandler):
    server: ActionPolicyHTTPServer

    def _start_stream(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store, no-transform")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

    def _write_stream_event(self, payload: dict[str, Any]) -> bool:
        try:
            self.wfile.write(json.dumps(payload, separators=(",", ":")).encode("utf-8") + b"\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            return False
        return True

    def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")

        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            return

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/info":
            service = getattr(self.server, "service")  # type: ignore[attr-defined]
            try:
                self._send_json(200, service.get_info())
            except Exception as exc:
                log.exception("Could not retrieve policy backend information")
                self._send_json(503, {"error": str(exc)})
        elif self.path == "/":
            service = getattr(self.server, "service")
            health = getattr(service, "check_health", lambda: True)()
            self._send_json(200 if health else 503, {"status": "ok" if health else "unavailable"})
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path not in ("/", "/predict", "/predict_batch", "/predict_stream", "/predict_batch_stream", "/warmup"):
            self._send_json(404, {"error": "Not found"})
            return

        content_type = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            self._send_json(415, {"error": "Content-Type must be application/json"})
            return

        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length"})
            return

        if length <= 0:
            self._send_json(400, {"error": "Content-Length must be positive"})
            return
        body = self.rfile.read(length)
        try:
            req = json.loads(body.decode("utf-8"))
        except Exception as e:
            self._send_json(400, {"error": f"Invalid JSON: {e}"})
            return

        if not isinstance(req, dict):
            self._send_json(400, {"error": "JSON body must be an object"})
            return

        service = getattr(self.server, "service")  # type: ignore[attr-defined]
        if self.path == "/warmup":
            warmup = getattr(service, "warmup", None)
            if warmup is None:
                self._send_json(404, {"error": "This service does not support synthetic warmup"})
                return
            try:
                self._send_json(200, warmup(req))
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        req_id_lock: threading.Lock | None = getattr(self.server, "_req_id_lock", None)  # type: ignore[attr-defined]
        if req_id_lock is None:
            req_id_lock = threading.Lock()
            setattr(self.server, "_req_id_lock", req_id_lock)  # type: ignore[attr-defined]
            setattr(self.server, "_req_id", 0)  # type: ignore[attr-defined]
        with req_id_lock:
            next_id = int(getattr(self.server, "_req_id")) + 1  # type: ignore[attr-defined]
            setattr(self.server, "_req_id", next_id)  # type: ignore[attr-defined]
        req["request_id"] = next_id

        log.info(
            f"[action-server] HTTP request_id={next_id} from={self.client_address[0]}:{self.client_address[1]} "
            f"path={self.path} bytes={length}"
        )

        is_batch = self.path in ("/predict_batch", "/predict_batch_stream")
        is_stream = self.path in ("/predict_stream", "/predict_batch_stream")
        if is_stream and not getattr(service, "supports_streaming", True):
            self._send_json(400, {"error": "The remote policy backend supports nonstream requests only."})
            return
        stream_open = True

        def publish(event: dict[str, Any]) -> None:
            nonlocal stream_open
            if stream_open:
                event["request_id"] = next_id
                stream_open = self._write_stream_event(event)

        if is_stream:
            self._start_stream()
        try:
            out = service.predict_distributed(req, is_batch=is_batch, on_actions_ready=publish if is_stream else None)
        except Exception as e:
            err = str(e)
            traceback.print_exc()

            payload: dict[str, Any] = (
                {"actions": [], "error": err}
                if is_batch
                else {"action": [], "error": err, "request_id": req.get("request_id")}
            )
            log.error(f"[action-server] request_id={req.get('request_id')} ERROR: {err}")

            if service.cfg.dump_dir is not None:
                try:
                    dump_root = Path(service.cfg.dump_dir)
                    dump_root.mkdir(parents=True, exist_ok=True)
                    _save_failed_request_dump(
                        dump_root=dump_root,
                        request_id=int(req.get("request_id") or 0),
                        request_json=req,
                        error=err,
                    )
                except Exception:
                    pass

            if is_stream:
                publish({"type": "error", "error": err})
            else:
                status = 400 if service.cfg.http_400_on_error else 200
                self._send_json(status, payload)
            return

        if is_stream:
            publish({"type": "final", **out})
        else:
            self._send_json(200, out)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return
