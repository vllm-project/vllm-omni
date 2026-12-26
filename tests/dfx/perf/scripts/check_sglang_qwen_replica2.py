# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Start a two-GPU Qwen3-Omni server and send two identical Seed-TTS prompts with different salts.

Use the SGLang-Omni environment with adapters/manual_patches/sglang-omni-qwen3-cache-salt.patch
applied to its source. From the PR checkout, run in a two-device reservation:

    python -m tests.dfx.perf.scripts.check_sglang_qwen_replica2 \
        --dataset-root /path/to/seed-tts-eval/snapshot --output-dir /path/to/smoke

This functional check records registered replicas and returned audio. Per-replica
dispatch and positive KV cache hits require additional backend instrumentation.
"""

import argparse
import base64
import hashlib
import io
import json
import time
import uuid
import wave
from importlib.metadata import version
from pathlib import Path

import requests
import yaml

from tests.dfx.perf.scripts.resolve_comparison_config import ROOT, resolve_comparison_config
from tests.dfx.perf.scripts.sglang_omni_server import SglangOmniServer, sglang_server_entries


def wait_for_health(session: requests.Session, base_url: str, timeout: float) -> dict:
    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            response = session.get(base_url + "/health", timeout=min(15, remaining))
        except (requests.ConnectionError, requests.Timeout):
            pass
        else:
            if response.status_code != 503 or response.json().get("status") != "starting":
                response.raise_for_status()
                return response.json()
        time.sleep(max(0, min(2, deadline - time.monotonic())))
    raise TimeoutError("Qwen3-Omni did not finish warming up")


def check(
    session: requests.Session, base_url: str, case: dict, dataset_root: Path, output_dir: Path, devices: list[str]
) -> None:
    (params,) = case["benchmark_params"]
    source = params["dataset_source"]
    manifest = dataset_root / source["manifest"]
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != source["sha256"]:
        raise ValueError("Seed-TTS manifest differs from the shared workload")
    utterance_id, _, _, target = manifest.read_text().splitlines()[0].split("|")

    health = wait_for_health(session, base_url, float(case["server_params"]["env"]["SGLANG_OMNI_WARMUP_TIMEOUT"]))
    replicas = sorted(stage for stage in health["stages"] if stage.startswith("code2wav@"))
    if replicas != ["code2wav@r0", "code2wav@r1"]:
        raise ValueError(f"Expected two registered Code2Wav replicas, got {replicas}")
    response = session.get(base_url + "/openapi.json", timeout=15)
    response.raise_for_status()
    schema = response.json()["components"]["schemas"]["ChatCompletionRequest"]
    if "cache_salt" not in schema["properties"]:
        raise ValueError("This server does not declare chat cache_salt")

    payload = {
        "model": case["server_params"]["model"],
        "messages": [
            {"role": "system", "content": params["seed_tts_system_prompt"]},
            {"role": "user", "content": target},
        ],
        "temperature": params["temperature"],
        **params["extra_body"],
        "max_tokens": 96,
        "stream": False,
    }
    observations = []
    for index in range(2):
        salt = uuid.uuid4().hex
        response = session.post(base_url + params["endpoint"], json={**payload, "cache_salt": salt}, timeout=240)
        response.raise_for_status()
        result = response.json()
        message = result["choices"][0]["message"]
        audio = base64.b64decode(message["audio"]["data"], validate=True)
        with wave.open(io.BytesIO(audio)) as wav:
            frames = wav.getnframes()
            pcm = wav.readframes(frames)
            if wav.getsampwidth() != 2 or len(pcm) != frames * wav.getnchannels() * 2 or not any(pcm):
                raise ValueError(f"Request {index + 1} returned incomplete or silent PCM16 audio")
            duration = frames / wav.getframerate()
        (output_dir / f"audio-{index + 1}.wav").write_bytes(audio)
        observations.append({"response_id": result["id"], "cache_salt": salt, "audio_seconds": duration})
    report = {
        "kind": "functional_smoke",
        "utterance_id": utterance_id,
        "dataset_revision": source["revision"],
        "registered_replicas": replicas,
        "packages": {name: version(name) for name in ("sglang-omni", "sglang", "torch")},
        "devices": devices,
        "requests": observations,
    }
    (output_dir / "smoke.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    import torch

    if torch.accelerator.device_count() != 2:
        parser.error("run within a two-device reservation")
    devices = [torch.get_device_module().get_device_name(i) for i in range(2)]
    (case,) = resolve_comparison_config(ROOT / "tests/dfx/perf/adapters/qwen3_omni_seed_tts_replica2.json")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    serve_args = case["server_params"]["serve_args"]
    deploy = yaml.safe_load((ROOT / serve_args["config"]).read_text())
    deploy["stages"]["thinker"]["engine"]["disable_radix_cache"] = False
    effective = (args.output_dir / "replica2-prefix.yaml").resolve()
    effective.write_text(yaml.safe_dump(deploy, sort_keys=False))
    serve_args["config"] = str(effective)
    ((entry, _),) = sglang_server_entries([case])
    with requests.Session() as session, SglangOmniServer(entry) as server:
        session.trust_env = False
        check(session, f"http://{server.host}:{server.port}", case, args.dataset_root, args.output_dir, devices)
