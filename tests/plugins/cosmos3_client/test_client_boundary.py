# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""The base wheel works without simulation, evaluation or worker packages."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import vllm_omni_cosmos3_client
from vllm_omni_cosmos3_client.client import _OrderedActionBuffer

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_base_import_and_cli_without_simulator_or_worker(tmp_path):
    plugin = Path(vllm_omni_cosmos3_client.__file__).resolve().parent.parent
    script = """
import importlib.abc
import sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'libero', 'mujoco', 'robosuite', 'llvmlite', 'numba', 'torch', 'vllm', 'vllm_omni'}:
            raise AssertionError('unexpected dependency: ' + fullname)
sys.meta_path.insert(0, Block())
from vllm_omni_cosmos3_client import ActionEnvironmentClient
from vllm_omni_cosmos3_client.__main__ import main
assert ActionEnvironmentClient('http://localhost:1', 'libero', '', 256, 1).timeout == 1
"""
    subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(plugin)},
        check=True,
        capture_output=True,
        timeout=30,
    )


def test_reorder_and_missing_actions():
    buffer = _OrderedActionBuffer(3, "sample")
    buffer.add(2, [2.0])
    assert buffer.queue.empty()
    buffer.add(0, [0.0])
    assert buffer.queue.get_nowait() == [0.0]
    with pytest.raises(RuntimeError, match="missing action index 1"):
        buffer.close()


def test_duplicates_are_rejected():
    buffer = _OrderedActionBuffer(2, "sample")
    buffer.add(0, [0.0])
    with pytest.raises(RuntimeError, match="duplicate"):
        buffer.add(0, [0.0])


@pytest.mark.parametrize("with_final", [True, False])
def test_streaming_http_uses_ordered_actions_and_requires_final(with_final):
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    import numpy as np
    from vllm_omni_cosmos3_client.client import ActionEnvironmentClient, _StreamingActionRequest

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            assert self.path == "/predict_stream"
            events = [
                {"type": "partial", "action_indices": [1], "actions": [[2.0] * 10]},
                {"type": "partial", "action_indices": [0], "actions": [[1.0] * 10]},
            ]
            if with_final:
                events.append({"type": "final", "action": [[1.0] * 10, [2.0] * 10]})
            body = b"".join(json.dumps(event).encode() + b"\n" for event in events)
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = ActionEnvironmentClient(f"http://127.0.0.1:{server.server_port}", "libero", "pick", 8, 5)
        client.action_chunk_size = 2
        request = _StreamingActionRequest(client, np.zeros((8, 8, 3), dtype=np.uint8), 2)
        assert request.next_action() == [1.0] * 10
        assert request.next_action() == [2.0] * 10
        if with_final:
            assert request.finish()["action"] == [[1.0] * 10, [2.0] * 10]
        else:
            with pytest.raises(RuntimeError, match="without a final event"):
                request.finish()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_client_import_without_linux_proc_or_resource(tmp_path):
    plugin = Path(vllm_omni_cosmos3_client.__file__).resolve().parent.parent
    script = """
import importlib.abc
import pathlib
import sys
class BlockResource(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'resource':
            raise ModuleNotFoundError('resource is unavailable')
sys.meta_path.insert(0, BlockResource())
original = pathlib.Path.read_text
def read(path, *args, **kwargs):
    if str(path).startswith('/proc/'):
        raise FileNotFoundError(str(path))
    return original(path, *args, **kwargs)
pathlib.Path.read_text = read
from vllm_omni_cosmos3_client import ActionEnvironmentClient
from vllm_omni_cosmos3_client.timeline import TIMELINE
client = ActionEnvironmentClient('http://localhost:1', 'libero', '', 8, 1)
with client.span('portable'):
    pass
assert TIMELINE.clock_domain.startswith('process:')
"""
    subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(plugin), "COSMOS3_DIAG_THREAD_CPU": "1"},
        check=True,
        capture_output=True,
        timeout=30,
    )


@pytest.mark.parametrize("compressed", [False, True])
def test_chunked_stream_delivers_partial_before_final(compressed):
    import json
    import threading
    import zlib
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    import numpy as np
    from vllm_omni_cosmos3_client.client import ActionEnvironmentClient, _StreamingActionRequest

    release = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Transfer-Encoding", "chunked")
            if compressed:
                self.send_header("Content-Encoding", "gzip")
            self.end_headers()
            encoder = zlib.compressobj(wbits=31) if compressed else None

            def send(event):
                data = json.dumps(event).encode() + b"\n"
                if encoder is not None:
                    data = encoder.compress(data) + encoder.flush(zlib.Z_SYNC_FLUSH)
                self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                self.wfile.flush()

            send({"type": "partial", "action_indices": [0], "actions": [[1.0] * 10]})
            assert release.wait(timeout=10)
            send({"type": "final", "action": [[1.0] * 10]})
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = ActionEnvironmentClient(f"http://127.0.0.1:{server.server_port}", "libero", "pick", 8, 5)
        client.action_chunk_size = 1
        request = _StreamingActionRequest(client, np.zeros((8, 8, 3), dtype=np.uint8), 1)
        assert request.next_action() == [1.0] * 10
        assert not release.is_set()
        release.set()
        assert request.finish()["action"] == [[1.0] * 10]
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_installed_mode_uses_the_installed_package():
    if os.environ.get("COSMOS3_TEST_INSTALLED_CLIENT") == "1":
        source = Path(__file__).resolve().parents[3] / "plugins/cosmos3_client"
        loaded = Path(vllm_omni_cosmos3_client.__file__).resolve()
        assert not loaded.is_relative_to(source), loaded
