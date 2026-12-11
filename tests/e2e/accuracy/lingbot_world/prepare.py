# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Prepare candidate inputs and isolated native quality evaluators."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import regex as re

from tests.e2e.accuracy.lingbot_world.opencv_provider import PROVIDER, validate_opencv_provider_record
from vllm_omni.benchmarks.realtime_video.eval import read_json, sha256, verify_environment, write_json
from vllm_omni.benchmarks.realtime_video.metrics import RegressionError

ROOT = Path(__file__).resolve().parents[4]


def inference_runtime_metadata(platform: str) -> dict:
    if platform not in ("cuda", "rocm", "npu"):
        raise RegressionError(f"Unsupported platform: {platform}")
    names = ("vllm", "torch") + (("torch-npu", "vllm-ascend") if platform == "npu" else ())
    return {"packages": {name: importlib.metadata.version(name) for name in names}}


def select_cuda_devices(available: int, mask: str | None, *, dies: int, reserved_cards: int) -> str:
    """Use every allocated GPU without changing its existing visibility mapping."""
    for value in (available, dies, reserved_cards):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise RegressionError("CUDA allocation counts must be positive integers")
    if available != reserved_cards or dies != reserved_cards:
        raise RegressionError(f"Expected {reserved_cards} reserved GPUs, found {available}; requested {dies} dies")
    identifiers = mask.split(",") if mask is not None else [str(index) for index in range(available)]
    identifiers = [identifier.strip() for identifier in identifiers]
    if len(identifiers) != available or len(set(identifiers)) != available or not all(identifiers):
        raise RegressionError("CUDA visibility does not match the scheduler allocation")
    return ",".join(identifiers[:dies])


def prepare_cuda_allocation(settings: dict, output: Path) -> str:
    if settings["platform"] != "cuda":
        raise RegressionError("CUDA allocation preparation requires a CUDA profile")
    import torch

    reserved = settings.get("reserved_cards", settings["cards"])
    visible = select_cuda_devices(
        torch.accelerator.device_count(),
        os.environ.get("CUDA_VISIBLE_DEVICES"),
        dies=settings["dies"],
        reserved_cards=reserved,
    )
    write_json(
        output,
        {
            "reserved_cards": reserved,
            "visible_dies": settings["dies"],
            "visible_devices": visible,
            "devices": [
                {"name": torch.cuda.get_device_name(index), "uuid": str(torch.cuda.get_device_properties(index).uuid)}
                for index in range(reserved)
            ],
        },
    )
    return visible


def check_rocm_allocation(settings: dict, output: Path) -> None:
    """Verify the scheduler's complete ROCm allocation without remapping devices."""
    from vllm_omni.platforms import current_omni_platform as platform

    if (
        not platform.is_rocm()
        or platform.get_device_count() != settings["dies"]
        or settings["cards"] != settings["dies"]
    ):
        raise RegressionError("ROCm capture requires the requested MI300 allocation")
    names = [platform.get_device_name(index) for index in range(settings["dies"])]
    if not all("MI300" in name or "MI325" in name for name in names):
        raise RegressionError(f"Unexpected devices on the MI300 capture queue: {names}")
    write_json(output, {"platform": "rocm", "reserved_cards": settings["cards"], "devices": names})


def select_npu_devices(available: int, mask: str | None, *, dies: int, reserved_cards: int) -> str:
    """Use every allocated NPU while preserving CANN runtime ordinals."""
    for value in (available, dies, reserved_cards):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise RegressionError("NPU allocation counts must be positive integers")
    if available != reserved_cards or dies != reserved_cards:
        raise RegressionError(f"Expected {reserved_cards} reserved NPUs, found {available}; requested {dies} dies")
    identifiers = mask.split(",") if mask is not None else [str(index) for index in range(available)]
    identifiers = [identifier.strip() for identifier in identifiers]
    if (
        len(identifiers) != available
        or any(re.fullmatch(r"0|[1-9][0-9]*", identifier) is None for identifier in identifiers)
        or len(set(identifiers)) != available
    ):
        raise RegressionError("NPU visibility does not match the scheduler allocation")
    return ",".join(identifiers[:dies])


def prepare_npu_allocation(settings: dict, output: Path) -> str:
    if settings["platform"] != "npu":
        raise RegressionError("NPU allocation preparation requires an NPU profile")
    from vllm_omni.platforms import current_omni_platform as platform

    if platform.device_type != "npu":
        raise RegressionError("NPU allocation preparation requires the Ascend runtime")
    reserved = settings.get("reserved_cards", settings["cards"])
    available = platform.get_device_count()
    original = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    visible = select_npu_devices(available, original, dies=settings["dies"], reserved_cards=reserved)
    runtime_ids = original.split(",") if original is not None else [str(i) for i in range(available)]
    write_json(
        output,
        {
            "platform": "npu",
            "reserved_cards": reserved,
            "visible_dies": settings["dies"],
            "visible_devices": visible,
            # These are CANN runtime identifiers, not physical UUIDs.
            "devices": [
                {
                    "runtime_id": identifier.strip(),
                    "name": platform.get_device_name(index),
                    "total_bytes": platform.get_device_total_memory(index),
                }
                for index, identifier in enumerate(runtime_ids)
            ],
        },
    )
    return visible


def evaluator_requirements(root: Path, backend: str) -> Path:
    locks = {"cuda": "video-quality.txt", "rocm": "video-quality-rocm.txt"}
    return root / "requirements" / locks[backend]


def evaluator_cache_key(root: Path = ROOT, backend: str = "cuda") -> str:
    files = (
        root / "vllm_omni/benchmarks/realtime_video/evaluators.lock.json",
        evaluator_requirements(root, backend),
        root / "tests/e2e/accuracy/lingbot_world/opencv_provider.py",
        root / "tests/e2e/accuracy/lingbot_world/prepare.py",
    )
    return hashlib.sha256(b"\0".join(path.read_bytes() for path in files)).hexdigest()[:16]


def checkout(path: Path, url: str, revision: str, *, submodules: bool = False) -> None:
    if not (path / ".git").exists():
        path.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", str(path)], check=True)
        subprocess.run(["git", "-C", str(path), "remote", "add", "origin", url], check=True)
        # Avoid the HTTP/2 stream cancellations observed during pinned reference fetches.
        subprocess.run(
            ["git", "-c", "http.version=HTTP/1.1", "-C", str(path), "fetch", "--depth=1", "origin", revision],
            check=True,
            timeout=600,
        )
        subprocess.run(["git", "-C", str(path), "checkout", "--detach", "FETCH_HEAD"], check=True)
    actual = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if actual != revision:
        raise RegressionError(f"Existing checkout is at {actual}, expected {revision}: {path}")
    if submodules:
        subprocess.run(
            ["git", "-C", str(path), "submodule", "update", "--init", "--recursive"], check=True, timeout=1200
        )


def verify_source_imports() -> None:
    """Exercise the candidate entrypoint before downloading or loading weights."""
    from tests.e2e.accuracy.lingbot_world.runner import server_environment

    print(f"Checking candidate serving imports: {ROOT}", flush=True)
    try:
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from pathlib import Path; import vllm_omni; "
                "assert Path(vllm_omni.__file__).resolve().parent == Path(sys.argv[1]) / 'vllm_omni'; "
                "import vllm_omni.diffusion.models.lingbot_world.pipeline; "
                "from vllm_omni.entrypoints.cli.main import main; "
                "sys.argv = ['vllm', 'serve', '--omni', '--help']; main()",
                str(ROOT),
            ],
            cwd=ROOT,
            env={**os.environ, **server_environment(ROOT)},
            check=True,
            timeout=180,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise RegressionError(f"candidate serving import preflight failed: {ROOT}") from error


def _prepare_evaluators(root: Path, backend: str = "cuda") -> Path:
    requirements = evaluator_requirements(ROOT, backend)
    key = evaluator_cache_key(ROOT, backend)
    ready = root / "environment-ready"
    if ready.exists() and ready.read_text().strip() != key:
        raise RegressionError(
            "Evaluator locks changed; use a fresh evaluator root instead of mutating a live environment"
        )
    lock = read_json(ROOT / "vllm_omni/benchmarks/realtime_video/evaluators.lock.json")
    for name, repository in lock["repositories"].items():
        checkout(root / name, repository["url"], repository["revision"], submodules=name in {"wbench", "vbench"})
    cached_weights = os.environ.get("LINGBOT_EVALUATOR_CACHE")
    for relative, digest in lock["files"].items():
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            cached = Path(cached_weights) / relative if cached_weights else None
            # A private staging path cannot truncate or unlink another job's
            # unfinished download, even when its lock lives on another host.
            with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temporary:
                partial = Path(temporary) / destination.name
                if cached is not None and cached.is_file():
                    shutil.copyfile(cached, partial)
                else:
                    with (
                        urllib.request.urlopen(lock["urls"][relative], timeout=300) as response,
                        partial.open("wb") as handle,
                    ):
                        shutil.copyfileobj(response, handle)
                if sha256(partial) != digest:
                    raise RegressionError(f"Downloaded asset checksum mismatch: {relative}")
                partial.replace(destination)
        if sha256(destination) != digest:
            raise RegressionError(f"Evaluator cache checksum mismatch: {relative}")
    venv = root / "venv"
    if not ready.exists():
        # Only incomplete provisioning can be repaired. Once returned to a
        # scorer, this interpreter is immutable even when jobs share a cache.
        if not (venv / "bin/python").exists():
            subprocess.run(["uv", "venv", "--python", "3.12", str(venv)], check=True)
        subprocess.run(
            [
                "uv",
                "pip",
                "sync",
                "--python",
                str(venv / "bin/python"),
                "--extra-index-url",
                "https://download.pytorch.org/whl/" + {"rocm": "rocm6.1", "cuda": "cu124"}[backend],
                "--index-strategy",
                "unsafe-best-match",
                str(requirements),
            ],
            check=True,
            timeout=1800,
        )
    python = (venv / "bin/python").absolute()
    packages = verify_environment(python, requirements)
    version = packages.get(PROVIDER)
    if not version or version != packages.get("opencv-python"):
        raise RegressionError("Evaluator OpenCV distributions must have matching pinned versions")
    if not ready.exists():
        # Both distributions satisfy upstream dependencies but overwrite cv2.
        # Select one owner after sync, before making this interpreter immutable.
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                str(python),
                "--index-url",
                "https://pypi.org/simple",
                "--no-deps",
                "--only-binary",
                ":all:",
                "--reinstall-package",
                PROVIDER,
                f"{PROVIDER}=={version}",
            ],
            check=True,
            timeout=300,
        )
    try:
        probe = subprocess.run(
            [
                str(python),
                "-I",
                str(ROOT / "tests/e2e/accuracy/lingbot_world/opencv_provider.py"),
                "--expected-version",
                version,
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        )
    except subprocess.CalledProcessError as error:
        raise RegressionError(
            f"Canonical OpenCV provider verification failed: {(error.stderr or '')[-4000:]}"
        ) from error
    provider = validate_opencv_provider_record(json.loads(probe.stdout), expected_version=version, python=str(python))
    provider_path = root / "opencv-provider.json"
    if ready.exists():
        if not provider_path.is_file() or read_json(provider_path) != provider:
            raise RegressionError("OpenCV provider changed; use a fresh evaluator root")
    else:
        write_json(provider_path, provider)
    # Import the actual scoring stack before taking a GPU evaluator slot.
    # HPSv3 imports training helpers even during inference, so its dependencies
    # are not discovered by importing WBench's lazy evaluator alone.
    subprocess.run(
        [
            str(venv / "bin/python"),
            "-c",
            "import sys; sys.path[:0] = sys.argv[1:]; "
            "import clip, pyiqa; "
            "from vbench import VBench; "
            "from src.metrics.video_quality.evaluator import VideoQualityEvaluator; "
            "from hpsv3.inference import HPSv3RewardInferencer",
            str(root / "vbench"),
            str(root / "wbench"),
            str(root / "wbench/third_party/HPSv3"),
        ],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        check=True,
        timeout=180,
    )
    ready.write_text(key + "\n")
    return venv / "bin/python"


def prepare_evaluators(root: Path, backend: str = "cuda") -> Path:
    from filelock import FileLock

    root.parent.mkdir(parents=True, exist_ok=True)
    # CUDA and NPU evaluation jobs can share an HF cache on the same host.
    with FileLock(str(root) + ".lock", timeout=7200):
        return _prepare_evaluators(root, backend)


def prepare_capture(settings):
    """Prepare one candidate recording, without a regression acceptance gate."""
    from tests.e2e.accuracy.lingbot_world.runner import collect_measurements

    output = settings["output"]
    if settings["platform"] == "rocm":
        check_rocm_allocation(settings, output / "allocation.json")
    else:
        prepare = prepare_npu_allocation if settings["platform"] == "npu" else prepare_cuda_allocation
        visible = prepare(settings, output / "allocation.json")
        variable = "ASCEND_RT_VISIBLE_DEVICES" if settings["platform"] == "npu" else "CUDA_VISIBLE_DEVICES"
        os.environ[variable] = visible
    runtime = inference_runtime_metadata(settings["platform"])
    verify_source_imports()
    model = os.environ.get("LINGBOT_MODEL_PATH")
    if model is None:
        lock = read_json(ROOT / "tests/e2e/accuracy/lingbot_world/assets.lock.json")
        model = (
            subprocess.check_output(
                ["hf", "download", lock["model_id"], "--revision", lock["model_revision"], "--quiet"],
                text=True,
                timeout=7200,
                env={**os.environ, "HF_HUB_OFFLINE": "0"},
            )
            .strip()
            .splitlines()[-1]
        )
    os.environ["LINGBOT_MODEL_PATH"] = str(Path(model).resolve())
    write_json(output / "model.json", {"model_path": os.environ["LINGBOT_MODEL_PATH"], "inference_runtime": runtime})
    return collect_measurements(settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("capture", "evaluators", "measure"))
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--root", type=Path, help="Evaluator cache (measure defaults to a lock-specific HF_HOME cache)")
    parser.add_argument("--evaluator-backend", choices=("cuda", "rocm"), default="cuda")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--generation", type=Path, help="Directory containing a downloaded generation.json")
    args = parser.parse_args()
    if args.stage == "evaluators":
        if args.root is None:
            parser.error("--root is required for evaluators")
        print(prepare_evaluators(args.root.resolve(), args.evaluator_backend))
        return
    if args.profile is None or args.output is None:
        parser.error(f"{args.stage} requires --profile and --output")
    from tests.e2e.accuracy.lingbot_world.runner import load_settings, measurement_data

    settings = load_settings(args.profile, args.output, generation=args.generation)
    if args.stage == "measure":
        if args.generation is None:
            parser.error("measure requires --generation")
        from vllm_omni.benchmarks.realtime_video.eval import SUITES, evaluate_saved

        capture, _ = measurement_data(settings)
        backend = args.evaluator_backend
        root = (
            args.root
            or Path(os.environ.get("HF_HOME", "/tmp")) / f"lingbot-evaluators-{evaluator_cache_key(ROOT, backend)}"
        )
        root = root.resolve()
        evaluator = prepare_evaluators(root, backend)
        if backend == "rocm":
            # PyTorch exposes HIP devices through its cuda API. Exercise the selected wheel on this worker.
            subprocess.run(
                [
                    str(evaluator),
                    "-I",
                    "-c",
                    "import torch, sys; "
                    "sys.exit('ROCm evaluator requires HIP') if not torch.version.hip else None; "
                    "print(torch.cuda.get_device_name(0), torch.ones(1, device='cuda').item(), flush=True)",
                ],
                check=True,
                timeout=120,
            )
        failures = []
        for suite in SUITES:
            result = evaluate_saved(
                capture / "generation.json",
                suite=suite,
                output_dir=settings["output"] / suite,
                evaluator_root=root,
                evaluator_python=evaluator,
                evaluator_requirements=evaluator_requirements(ROOT, backend),
            )
            if not result["passed"]:
                failures.append(suite)
        if failures:
            raise SystemExit(f"Missing or invalid accuracy measurements: {', '.join(failures)}")
        return
    report = prepare_capture(settings)
    if not report["complete"]:
        raise SystemExit("Accuracy generation incomplete; preserved data remain available to independent tests")


if __name__ == "__main__":
    main()
