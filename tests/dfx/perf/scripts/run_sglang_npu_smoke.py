# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Run one unscored MiniCPM-o Seed-TTS request on the two visible Ascend devices."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import signal
import subprocess
import sys
import sysconfig
import time
import wave
from contextlib import suppress
from importlib import metadata
from pathlib import Path

from tests.dfx.perf.scripts import resolve_comparison_config as resolver
from tests.dfx.perf.scripts.experiment_metadata import file_fingerprint
from tests.dfx.perf.scripts.sglang_omni_server import _open_port

ROWS = resolver.ROOT / "vllm_omni/benchmarks/data_modules/seed_tts_rows.py"
sys.path.insert(0, str(ROWS.parent))
try:
    from seed_tts_rows import SEED_TTS_DEFAULT_OMNI_SYSTEM_PROMPT, SEED_TTS_OUTPUT_LEN, _load_meta_rows
finally:
    sys.path.pop(0)

ADAPTER = Path("tests/dfx/perf/adapters/minicpmo_seed_tts_h100.json")
DEPLOY = resolver.ROOT / "tests/dfx/perf/deploy/sgl_minicpmo_seed_tts_ascend.yaml"
DATASET = "zhaochenyang20/seed-tts-eval"
DATASET_REVISION = "8f5e1aa2a35d42f42e940074c1983358b9491f89"
MANIFEST_SHA256 = "7cd29f701743e6c7033edbca764ddc0b979de8c4f4907eff5e5454682114661f"
MANIFEST_COUNT = 1088
INSTALLATION = Path("/opt/comparison-npu-installation.json")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def workflow(snapshot: Path) -> tuple[str, dict]:
    (expected,) = resolver.resolve_comparison_config(ADAPTER, repo_root=resolver.ROOT)
    (saved,) = json.loads((snapshot / "resolved.json").read_bytes())
    expected["server_params"]["serve_args"]["config"] = str((snapshot / "target-deploy.yaml").resolve())
    if saved != expected:
        raise ValueError("Frozen workload differs from the shared MiniCPM-o resolver output")
    (params,) = saved["benchmark_params"]
    evidence = params["result_metadata"]["comparison_config"]
    files = {
        "source.json": evidence["source"],
        "adapter.json": evidence["adapter"],
        "source-deploy.yaml": evidence["source_deploy"],
        "target-deploy.yaml": evidence["target_deploy"],
        **{f"source-deploy-base-{i}.yaml": f for i, f in enumerate(evidence["source_deploy_bases"])},
    }
    for name, entry in files.items():
        if sha256((snapshot / name).read_bytes()) != entry["sha256"]:
            raise ValueError(f"Frozen comparison file differs: {name}")
    return saved["server_params"]["model"], params


def pinned_snapshot(repo: str, revision: str, kind: str, include: str | None = None) -> Path:
    if len(revision) != 40 or set(revision) - set("0123456789abcdef"):
        raise ValueError(f"Expected a full immutable {kind} revision")
    home = Path(os.environ.get("HF_HOME", Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")) / "huggingface"))
    cache = Path(os.environ.get("HF_HUB_CACHE", home / "hub")).expanduser().resolve()
    command = ["hf", "download", repo, "--revision", revision, "--repo-type", kind, "--cache-dir", str(cache)]
    if include:
        command += ["--include", include]
    subprocess.run(command, check=True, timeout=180 if kind == "dataset" else 1800)
    path = cache / (f"{kind}s--" + repo.replace("/", "--")) / "snapshots" / revision
    if not path.is_dir():
        raise ValueError(f"HF CLI did not materialize the pinned {kind} snapshot: {path}")
    return path


def request_payload(model: str, params: dict) -> tuple[dict, dict]:
    import pybase64 as base64

    if not (
        params["dataset_path"] == DATASET
        and params["seed_tts_revision"] == DATASET_REVISION
        and params["disable_shuffle"]
        and params["no_oversample"]
        and params["seed_tts_chat_ref_audio_field"] == "audio.ref_audio"
        and params["seed_tts_locale"] == "en"
        and params["endpoint"] == "/v1/chat/completions"
    ):
        raise ValueError("MiniCPM smoke requires the ordered English Seed-TTS chat workload")
    root = pinned_snapshot(DATASET, DATASET_REVISION, "dataset", "en/meta.lst")
    manifest = root / "en/meta.lst"
    if sha256(manifest.read_bytes()) != MANIFEST_SHA256:
        raise ValueError("Seed-TTS manifest checksum differs from the pinned English dataset")
    rows = _load_meta_rows(manifest)
    if len(rows) != MANIFEST_COUNT:
        raise ValueError("Seed-TTS manifest utterance count changed")
    row = rows[0]
    pinned_snapshot(DATASET, DATASET_REVISION, "dataset", f"en/{row.prompt_wav_rel}")
    reference = manifest.parent / row.prompt_wav_rel
    wav = reference.read_bytes()
    output_len = params.get("output_len", SEED_TTS_OUTPUT_LEN)
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": SEED_TTS_DEFAULT_OMNI_SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "text", "text": row.target_text}]},
        ],
        "temperature": params.get("temperature", 0.0),
        "max_tokens": output_len,
        "max_new_tokens": output_len,
        "task_type": "Base",
        "language": "English",
        "ref_text": row.ref_text,
        "stream": False,
        **params["extra_body"],
        "audio": {"format": "wav", "ref_audio": "data:audio/wav;base64," + base64.b64encode(wav).decode("ascii")},
    }
    return payload, {
        "repo": params["dataset_path"],
        "revision": params["seed_tts_revision"],
        "manifest": file_fingerprint(manifest),
        "utterance_id": row.utterance_id,
        "manifest_count": len(rows),
        "reference": file_fingerprint(reference),
    }


def environment(lock_path: Path, image: str) -> dict:
    lock = json.loads(lock_path.read_bytes())
    installed = json.loads(INSTALLATION.read_bytes())
    digest = lock["image_digest"]
    algorithm, _, value = digest.partition(":")
    if algorithm != "sha256" or len(value) != 64 or set(value) - set("0123456789abcdef"):
        raise ValueError("Expected an immutable NPU image digest")
    if lock["image_reference"] != image or not image.endswith("@" + digest):
        raise ValueError("Worker image differs from the build lock")
    if any(installed.get(key) != val for key, val in lock.items() if key not in {"image_reference", "image_digest"}):
        raise ValueError("Image installation differs from the source lock")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=resolver.ROOT, text=True).strip()
    if lock["build_id"] != os.environ["BUILDKITE_BUILD_ID"] or lock["runner_commit"] != commit:
        raise ValueError("Image lock belongs to a different build or checkout")
    packages = {name: metadata.version(name) for name in ("torch", "torch-npu", "sglang", "sglang-omni")}
    if any(installed["installed_packages"][key] != version for key, version in packages.items()):
        raise ValueError("Worker packages differ from the installed NPU stack")
    return {"image_lock": lock, "installation": file_fingerprint(INSTALLATION), "runtime_packages": packages}


def inventory(output_dir: Path) -> dict:
    import torch
    import torch_npu  # noqa: F401 - registers torch.npu

    count = torch.npu.device_count()
    if count != 2 or not torch.npu.is_available():
        raise RuntimeError(f"Ascend deployment requires exactly two visible NPU devices, found {count}")
    info = subprocess.check_output(["npu-smi", "info"], timeout=30)
    (output_dir / "npu-smi.txt").write_bytes(info)
    return {
        "visible_devices": [{"index": i, "name": torch.npu.get_device_name(i)} for i in range(count)],
        "visibility_env": {k: os.environ.get(k) for k in ("ASCEND_RT_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES")},
        "npu_smi": file_fingerprint(output_dir / "npu-smi.txt"),
    }


def check_audio(response: bytes, output_dir: Path) -> dict:
    import pybase64 as base64

    message = json.loads(response)["choices"][0]["message"]
    data = base64.b64decode(message["audio"]["data"], validate=True)
    with wave.open(io.BytesIO(data), "rb") as wav:
        frames = wav.getnframes()
        channels = wav.getnchannels()
        rate = wav.getframerate()
        width = wav.getsampwidth()
        pcm = wav.readframes(frames)
    if not frames or rate <= 0 or width != 2 or len(pcm) != frames * channels * width or not any(pcm):
        raise ValueError("Expected a complete, non-silent PCM16 waveform")
    (output_dir / "output.wav").write_bytes(data)
    return {"frames": frames, "sample_rate_hz": rate, "channels": channels, "sha256": sha256(data)}


def stop_server(proc: subprocess.Popen) -> None:
    with suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            proc.poll()
            os.killpg(proc.pid, 0)
            time.sleep(0.1)
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait(timeout=5)


def serve_once(model: str, checkpoint: Path, request: Path, output: Path, report: dict) -> None:
    port = str(_open_port())
    base = "http://127.0.0.1:" + port
    command = [
        str(Path(sysconfig.get_path("scripts")) / "sgl-omni"),
        "serve",
        "--config",
        str(output / "ascend-deploy.yaml"),
        "--model-path",
        str(checkpoint),
        "--model-name",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        port,
        "--skip-server-warmup",
    ]
    report["server_command"] = command
    with (output / "server.log").open("wb") as log:
        proc = subprocess.Popen(
            command,
            start_new_session=True,
            stdout=log,
            stderr=subprocess.STDOUT,
            env={**os.environ, "HF_HUB_OFFLINE": "1"},
        )
        try:
            deadline = time.monotonic() + 1800
            curl = ["curl", "--noproxy", "*", "--silent"]
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"SGLang-Omni exited during startup: {proc.returncode}")
                health = subprocess.run([*curl, "--fail", "--max-time", "3", base + "/health"], capture_output=True)
                if health.returncode == 0 and json.loads(health.stdout).get("status") == "healthy":
                    break
                time.sleep(2)
            else:
                raise TimeoutError("SGLang-Omni did not report healthy within 1800s")
            response = subprocess.check_output(
                [
                    *curl,
                    "--show-error",
                    "--max-time",
                    "180",
                    "-H",
                    "Content-Type: application/json",
                    "--write-out",
                    "\n%{http_code}",
                    "--data-binary",
                    "@" + str(request),
                    base + "/v1/chat/completions",
                ]
            )
            response, status = response.rsplit(b"\n", 1)
            report["http_status"] = int(status)
            report["response_sha256"] = sha256(response)
            if status != b"200":
                (output / "response-error.txt").write_bytes(response)
                raise RuntimeError(f"Chat request returned HTTP {int(status)}")
            report["audio"] = check_audio(response, output)
        finally:
            stop_server(proc)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolved-dir", type=Path, required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--image-lock", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(exist_ok=False, parents=True)
    report: dict = {"kind": "npu_speech_smoke", "status": "failed", "platform": "ascend"}
    try:
        model, params = workflow(args.resolved_dir)
        target = output / "ascend-deploy.yaml"
        target.write_bytes(DEPLOY.read_bytes())
        report.update(
            {
                "shared_workload": file_fingerprint(args.resolved_dir / "resolved.json"),
                "shared_cuda_comparison_config": params["result_metadata"]["comparison_config"],
                "executed_ascend_deploy": file_fingerprint(target),
                "runner_files": [file_fingerprint(__file__), file_fingerprint(ROWS)],
                "smoke_overrides": {
                    "num_prompts": 1,
                    "max_concurrency": 1,
                    "num_warmups": 0,
                    "stream": False,
                    "wer": False,
                    "sim": False,
                    "utmos": False,
                },
                "model": model,
                "model_revision": args.model_revision,
            }
        )
        report["environment"] = environment(args.image_lock, args.image)
        report["hardware"] = inventory(output)
        payload, report["input"] = request_payload(model, params)
        request = output / "request.json"
        request.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
        report["request"] = file_fingerprint(request)
        checkpoint = pinned_snapshot(model, args.model_revision, "model")
        report["checkpoint_config"] = file_fingerprint(checkpoint / "config.json")
        serve_once(model, checkpoint, request, output, report)
        report["status"] = "passed"
    except (Exception, SystemExit, KeyboardInterrupt) as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        (output / "smoke.json").write_text(json.dumps(report, indent=2) + "\n")


def _terminate(signum: int, _frame: object) -> None:
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _terminate)
    main()
