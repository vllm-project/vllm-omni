# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""End-to-end HTTP API test for weight transfer.

Starts a vllm-omni server with ``--weight-transfer-config`` (the flag is
inherited from upstream vLLM ``EngineArgs``) and verifies the control plane:
the four-phase endpoints are reachable, the real IPC init handshake reaches
the stage worker, and invalid or missing payloads are rejected instead of
being silently swallowed.

The data plane (real weight payloads changing generation output) is covered
by ``test_weight_transfer_changes_output.py`` in-process, which can build
valid CUDA IPC payloads from the live model.
"""

from __future__ import annotations

import json
import os
import subprocess
import time

import pytest
import requests

from tests.helpers.mark import hardware_test

MODEL = "tiny-random/Qwen-Image"
SERVER_PORT = 8123
SERVER_STARTUP_TIMEOUT = 300  # seconds

# Same handshake payload IPCTrainerWeightTransferEngine.trainer_init ships.
IPC_INIT_INFO = {"packed": False}


@pytest.fixture(scope="module", params=["0", "1"], ids=["normal", "dev"])
def server(tmp_path_factory, request):
    """Start vllm-omni server with weight transfer enabled."""
    cmd = [
        "python",
        "-m",
        "vllm_omni.entrypoints.openai.api_server",
        "--model",
        MODEL,
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "1058",
        "--max-num-seqs",
        "1",
        "--gpu-memory-utilization",
        "0.5",
        "--enforce-eager",
        "--disable-log-stats",
        "--port",
        str(SERVER_PORT),
        "--weight-transfer-config",
        json.dumps({"backend": "ipc"}),
    ]

    # The negative cases log worker tracebacks. An unread stdout pipe can
    # fill up and block the server in the middle of the next request.
    log_path = tmp_path_factory.mktemp("weight-transfer") / "server.log"
    with log_path.open("wb") as log:
        proc = subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "VLLM_SERVER_DEV_MODE": request.param}
        )

    base_url = f"http://localhost:{SERVER_PORT}"

    # Wait for server to be ready
    print(f"\n[Fixture] Starting server on {base_url}...")
    for i in range(SERVER_STARTUP_TIMEOUT):
        if proc.poll() is not None:
            output = log_path.read_text(errors="replace")
            pytest.fail(f"Server exited early (code {proc.returncode}):\n{output[-4000:]}")
        try:
            resp = requests.get(f"{base_url}/health", timeout=2)
            if resp.status_code == 200:
                print(f"[Fixture] Server ready after {i}s")
                break
        except requests.exceptions.RequestException:
            pass
        time.sleep(1)
    else:
        proc.terminate()
        proc.wait()
        pytest.fail(f"Server failed to start within {SERVER_STARTUP_TIMEOUT}s")

    yield base_url

    # Cleanup
    print("\n[Fixture] Stopping server...")
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


@pytest.mark.core_model
@pytest.mark.diffusion
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_init_handshake_reaches_engine(server: str):
    """The trainer-side IPC handshake payload reaches the stage worker."""
    resp = requests.post(
        f"{server}/init_weight_transfer_engine",
        json={"init_info": IPC_INIT_INFO},
        timeout=60,
    )
    assert resp.status_code == 200, f"Init handshake failed: {resp.status_code} {resp.text}"
    assert "error" not in resp.json()


@pytest.mark.core_model
@pytest.mark.diffusion
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_invalid_init_payload_rejected(server: str):
    """A hand-crafted payload with wrong fields must fail, not no-op.

    The IPC init info accepts ``packed`` only; the backend is chosen
    server-side via ``weight_transfer_config``. This guards the regression
    where any dict was accepted and errors were swallowed.
    """
    resp = requests.post(
        f"{server}/init_weight_transfer_engine",
        json={"init_info": {"backend": "ipc"}},
        timeout=60,
    )
    assert resp.status_code >= 400, f"Invalid init_info should be rejected, got {resp.status_code}: {resp.text}"


@pytest.mark.core_model
@pytest.mark.diffusion
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_missing_fields_rejected(server: str):
    """Missing init_info / update_info must return 400."""
    resp = requests.post(f"{server}/init_weight_transfer_engine", json={}, timeout=10)
    assert resp.status_code == 400, f"Expected 400 for missing init_info, got {resp.status_code}"

    resp = requests.post(f"{server}/update_weights", json={}, timeout=10)
    assert resp.status_code == 400, f"Expected 400 for missing update_info, got {resp.status_code}"


@pytest.mark.core_model
@pytest.mark.diffusion
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_update_before_start_rejected(server: str):
    """Protocol violations must surface as errors, not silent success.

    update_weights without a matching start_weight_update is rejected by the
    worker state machine; the orchestrator forwards that failure to HTTP.
    """
    resp = requests.post(
        f"{server}/update_weights",
        json={"update_info": {"names": ["some.weight"], "dtype_names": ["float32"], "shapes": [[1]]}},
        timeout=60,
    )
    assert resp.status_code >= 400, (
        f"update_weights before start_weight_update should fail, got {resp.status_code}: {resp.text}"
    )


@pytest.mark.core_model
@pytest.mark.diffusion
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_finish_reports_acknowledged_version(server: str):
    requests.post(
        f"{server}/init_weight_transfer_engine", json={"init_info": IPC_INIT_INFO}, timeout=60
    ).raise_for_status()
    requests.post(f"{server}/start_weight_update", timeout=60).raise_for_status()
    legacy = requests.post(f"{server}/finish_weight_update", json={"weight_version": "v0"}, timeout=60)
    legacy.raise_for_status()
    assert legacy.json() == {"message": "Weight update finished"}
    requests.post(f"{server}/start_weight_update", json={"update_id": "legacy"}, timeout=60).raise_for_status()
    legacy_finish = requests.post(f"{server}/finish_weight_update", timeout=60)
    legacy_finish.raise_for_status()
    assert legacy_finish.json() == {"message": "Weight update finished"}
    for update_id, version in (("A", "v1"), ("B", "v2")):
        requests.post(
            f"{server}/start_weight_update",
            json={"update_id": update_id, "require_update_id_on_finish": True},
            timeout=60,
        ).raise_for_status()
        if update_id == "B":
            empty_retry = requests.post(f"{server}/finish_weight_update", timeout=60)
            assert empty_retry.status_code == 409
            untagged = requests.post(f"{server}/finish_weight_update", json={"weight_version": "v0"}, timeout=60)
            assert untagged.status_code == 409
            stale = requests.post(
                f"{server}/finish_weight_update", json={"update_id": "A", "weight_version": "v1"}, timeout=60
            )
            assert stale.status_code == 409
        response = requests.post(
            f"{server}/finish_weight_update", json={"update_id": update_id, "weight_version": version}, timeout=60
        )
        response.raise_for_status()
        assert response.json()["weight_version"] == version
    failed = requests.post(
        f"{server}/finish_weight_update", json={"update_id": "B", "weight_version": "v2"}, timeout=60
    )
    assert failed.status_code == 409


@pytest.mark.core_model
@pytest.mark.diffusion
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_delayed_abort_preserves_next_update(server: str):
    def post(method, **body):
        response = requests.post(f"{server}/{method}", json=body, timeout=60)
        response.raise_for_status()
        return response.json()

    post("init_weight_transfer_engine", init_info=IPC_INIT_INFO)
    post("start_weight_update", update_id="A")
    post("finish_weight_update")
    post("start_weight_update", update_id="B")
    assert post("abort_weight_update", update_id="A") == {"aborted": False}
    assert post("abort_weight_update", update_id="B") == {"aborted": True}
    assert post("abort_weight_update", update_id="B") == {"aborted": False}


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
