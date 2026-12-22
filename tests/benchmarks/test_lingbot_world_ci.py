# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CI wiring and failure propagation, without substituting model inference."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import pytest

from tests.e2e.accuracy.lingbot_world.runner import server_arguments, server_environment
from vllm_omni.benchmarks.realtime_video.metrics import RegressionError

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
ROOT = Path(__file__).resolve().parents[2]
STEPWISE_DEPLOY = "vllm_omni/deploy/lingbot_world_v2_stepwise.yaml"


# AMD coverage lives in test_amd_cpu_timing.py with main's shared CPU runner.


@pytest.mark.parametrize(
    "platform,packages",
    [
        pytest.param("cuda", {"vllm": "0.35.0.dev1", "torch": "2.15.0+cu130"}, id="cuda"),
        pytest.param("rocm", {"vllm": "0.35.0", "torch": "2.13.0+rocm"}, id="rocm"),
        pytest.param(
            "npu",
            {"vllm": "0.35.0+empty", "torch": "2.11.0", "torch-npu": "2.11.0.post1", "vllm-ascend": "0.35.0rc1"},
            id="npu",
        ),
    ],
)
def test_capture_records_installed_package_versions(monkeypatch, platform, packages):
    from tests.e2e.accuracy.lingbot_world import prepare

    monkeypatch.setattr(prepare.importlib.metadata, "version", packages.__getitem__)
    assert prepare.inference_runtime_metadata(platform) == {"packages": packages}


def test_rocm_profile_reuses_cuda_capture_workload():
    profiles = ROOT / "tests/e2e/accuracy/lingbot_world/configs"
    cuda = json.loads((profiles / "cuda.json").read_text())
    rocm = json.loads((profiles / "rocm.json").read_text())
    recorded = ("precision_baseline", "score_floors")
    assert {key: value for key, value in rocm.items() if key not in recorded} == {
        **{key: value for key, value in cuda.items() if key not in recorded},
        "platform": "rocm",
        "hardware": "MI300",
        "lingbot_profile": "bf16_sp2",
    }
    # ROCm verdicts use ROCm-recorded values, never the CUDA ones.
    source = rocm["precision_baseline"]["source"]
    assert (source["generation_platform"], source["hardware"]) == ("rocm", "MI300")
    assert source["model_revision"] == rocm["model_revision"]
    for suite in ("wbench", "vbench"):
        assert rocm["score_floors"][suite].keys() == cuda["score_floors"][suite].keys()
        assert rocm["score_floors"][suite] != cuda["score_floors"][suite]


@pytest.mark.parametrize(
    "backend,count,device,accepted",
    [(True, 2, "MI300X", True), (True, 1, "MI325X", False), (False, 2, "H100", False), (True, 2, "MI250", False)],
)
def test_rocm_capture_checks_allocation_without_remapping(tmp_path, monkeypatch, backend, count, device, accepted):
    from tests.e2e.accuracy.lingbot_world.prepare import check_rocm_allocation
    from vllm_omni import platforms

    platform = SimpleNamespace(
        is_rocm=lambda: backend, get_device_count=lambda: count, get_device_name=lambda _: device
    )
    monkeypatch.setattr(platforms, "current_omni_platform", platform)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "GPU-a,GPU-b")
    path = tmp_path / "allocation.json"
    if accepted:
        check_rocm_allocation({"dies": 2, "cards": 2}, path)
        assert json.loads(path.read_text())["devices"] == [device, device]
    else:
        with pytest.raises(RegressionError):
            check_rocm_allocation({"dies": 2, "cards": 2}, path)
    assert os.environ["ROCR_VISIBLE_DEVICES"] == "GPU-a,GPU-b"


@pytest.mark.parametrize("failed_suite", [None, "wbench"])
def test_measure_capture_checks_all_three_reports(tmp_path, monkeypatch, failed_suite):
    from tests.e2e.accuracy.lingbot_world import prepare, runner
    from vllm_omni.benchmarks.realtime_video import eval as accuracy_eval

    capture, output = tmp_path / "generation", tmp_path / "measurement"
    profile = ROOT / "tests/e2e/accuracy/lingbot_world/configs/rocm.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare",
            "measure",
            "--profile",
            str(profile),
            "--output",
            str(output),
            "--generation",
            str(capture),
            "--root",
            str(tmp_path / "evaluator"),
        ],
    )
    monkeypatch.setattr(runner, "measurement_data", lambda settings: (settings["generation"], {}))
    monkeypatch.setattr(prepare, "prepare_evaluators", lambda root: root / "bin/python")
    calls = []

    def measure(path, *, suite, output_dir, **_):
        assert path == capture / "generation.json" and output_dir == output / suite
        calls.append(suite)
        return {"passed": suite != failed_suite}

    monkeypatch.setattr(accuracy_eval, "evaluate_saved", measure)
    if failed_suite:
        with pytest.raises(SystemExit, match=failed_suite):
            prepare.main()
    else:
        prepare.main()
    assert calls == ["precision", "wbench", "vbench"]


def test_capture_rejects_unsupported_platform():
    from tests.e2e.accuracy.lingbot_world.prepare import inference_runtime_metadata

    with pytest.raises(RegressionError, match="Unsupported platform: xpu"):
        inference_runtime_metadata("xpu")


class _DeviceProperties(NamedTuple):
    uuid: str


@pytest.mark.parametrize("device_env", ["CUDA_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES"])
@pytest.mark.parametrize("state", ["released", "leaked", "unavailable"])
def test_device_cleanup_is_a_blocking_single_probe(tmp_path, monkeypatch, mocker, device_env, state):
    from tests.e2e.accuracy.lingbot_world import runner
    from tests.helpers import clean

    queried = []

    @contextmanager
    def device(index):
        queried.append(index)
        yield

    def memory():
        if state == "unavailable":
            raise OSError("device disappeared")
        used = 4 if state == "leaked" and queried[-1] == 1 else 1
        return ((64 - used) * 2**30, 64 * 2**30)

    monkeypatch.setenv(device_env, "4,5")
    monkeypatch.setattr(clean.current_omni_platform, "device_control_env_var", device_env)
    mocker.patch.object(clean.current_omni_platform, "device", side_effect=device)
    mocker.patch.object(clean.current_omni_platform, "mem_get_info", side_effect=memory)
    monkeypatch.setattr(clean, "_whisper_vram_allowance", lambda: (0.0, None))
    wall = iter((100.0, 100.01))
    monkeypatch.setattr(
        clean,
        "time",
        SimpleNamespace(
            time=lambda: next(wall),
            monotonic=lambda: 100.0,
            sleep=lambda _: pytest.fail("post-cleanup assertion must not add another wait"),
        ),
    )
    report = tmp_path / "cleanup.json"
    if state == "released":
        runner.assert_device_cleanup(2, report)
    else:
        expected = OSError if state == "unavailable" else ValueError
        with pytest.raises(expected, match="device disappeared|Device Memory Timeout"):
            runner.assert_device_cleanup(2, report)
    result = json.loads(report.read_text())
    assert result["passed"] is (state == "released")
    assert result["logical_devices"] == [0, 1] and result["threshold_ratio"] == 0.05
    assert queried == ([0] if state == "unavailable" else [0, 1])


@pytest.mark.parametrize("dies", [0, True, 1.0])
def test_device_cleanup_cannot_accept_empty_or_invalid_device_populations(tmp_path, dies):
    from tests.e2e.accuracy.lingbot_world import runner

    report = tmp_path / "cleanup.json"
    with pytest.raises(RegressionError, match="positive integer die count"):
        runner.assert_device_cleanup(dies, report)
    assert json.loads(report.read_text())["passed"] is False


@pytest.mark.parametrize("timeout", [37, 1200])
def test_server_initialization_and_stage_deadlines_use_the_explicit_profile_budget(timeout):
    settings = {
        "deploy_config": STEPWISE_DEPLOY,
        "lingbot_profile": "sm90_sp2",
        "startup_timeout_s": timeout,
    }
    arguments = server_arguments(settings)
    assert dict(zip(arguments[::2], arguments[1::2])) == {
        "--deploy-config": str(ROOT / settings["deploy_config"]),
        "--stage-overrides": json.dumps({"0": {"lingbot_profile": "sm90_sp2"}}),
        "--init-timeout": str(timeout),
        "--stage-init-timeout": str(timeout),
    }


@pytest.mark.parametrize("mask", [None, "7,6", "GPU-0,GPU-1"])
def test_cuda_allocation_uses_both_reserved_devices(mask):
    from tests.e2e.accuracy.lingbot_world.prepare import select_cuda_devices

    assert select_cuda_devices(2, mask, dies=2, reserved_cards=2) == ("0,1" if mask is None else mask)


@pytest.mark.parametrize(
    "available,mask,dies,reserved",
    [(4, None, 2, 2), (1, None, 2, 2), (2, None, 4, 2), (2, "0", 2, 2), (2, "0,0", 2, 2)],
)
def test_cuda_allocation_rejects_incomplete_or_unused_devices(available, mask, dies, reserved):
    from tests.e2e.accuracy.lingbot_world.prepare import select_cuda_devices

    with pytest.raises(RegressionError):
        select_cuda_devices(available, mask, dies=dies, reserved_cards=reserved)


def test_cuda_allocation_records_both_used_devices(tmp_path, monkeypatch):
    import torch

    from tests.e2e.accuracy.lingbot_world.prepare import prepare_cuda_allocation

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7,6")
    monkeypatch.setattr(torch.accelerator, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "H100")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: _DeviceProperties(uuid=f"GPU-{index}"))
    output = tmp_path / "allocation.json"
    assert prepare_cuda_allocation({"platform": "cuda", "cards": 2, "dies": 2, "reserved_cards": 2}, output) == "7,6"
    evidence = json.loads(output.read_text())
    assert evidence["reserved_cards"] == evidence["visible_dies"] == 2
    assert [device["uuid"] for device in evidence["devices"]] == ["GPU-0", "GPU-1"]


@pytest.mark.parametrize("mask", [None, "7,6,5,4", "8,9,10,11"])
def test_npu_allocation_uses_all_four_reserved_devices(mask):
    from tests.e2e.accuracy.lingbot_world.prepare import select_npu_devices

    assert select_npu_devices(4, mask, dies=4, reserved_cards=4) == ("0,1,2,3" if mask is None else mask)


@pytest.mark.parametrize("available,mask", [(2, None), (8, None), (4, "0,1"), (4, "0,0,0,0"), (4, "-1,1,2,3")])
def test_npu_allocation_rejects_partial_or_ambiguous_devices(available, mask):
    from tests.e2e.accuracy.lingbot_world.prepare import select_npu_devices

    with pytest.raises(RegressionError):
        select_npu_devices(available, mask, dies=4, reserved_cards=4)


def test_reference_server_keeps_backend_import_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    backend = tmp_path / "cann"
    backend.mkdir()
    (backend / "compiler_backend.py").write_text('origin = "backend"\n')
    for name in ("reference", "candidate"):
        package = tmp_path / name / "vllm_omni"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text(f'origin = "{name}"\n')
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(tmp_path / "candidate"), str(backend))))
    result = subprocess.run(
        [sys.executable, "-c", "import vllm_omni, compiler_backend; print(vllm_omni.origin, compiler_backend.origin)"],
        cwd=tmp_path,
        env={**os.environ, **server_environment(tmp_path / "reference")},
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert result.stdout.strip() == "reference backend"


@pytest.mark.parametrize("role", ["reference", "candidate"])
def test_engine_switches_override_inherited_environment_before_import(tmp_path, monkeypatch, role):
    monkeypatch.setenv("VLLM_OMNI_AR_DIFFUSION_KV_GATHER", "1")
    monkeypatch.setenv("AR_DIFFUSION_KV_SCRATCH_BLOCKS_PER_BRANCH", "999")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os,runpy,sys; config=runpy.run_path(sys.argv[1]); "
            "print(config['contiguous_kv_gather_enabled']()); "
            "print(os.environ['AR_DIFFUSION_KV_SCRATCH_BLOCKS_PER_BRANCH'])",
            str(ROOT / "vllm_omni/experimental/ar_diffusion/kv_cache/config.py"),
        ],
        env={**os.environ, **server_environment(tmp_path / role)},
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert result.stdout.splitlines() == ["False", "0"]


def test_fixed_worker_threads_apply_before_torch_import(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "19")
    monkeypatch.setenv("MKL_NUM_THREADS", "23")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "29")
    env = server_environment(tmp_path / "reference", cpu_threads=1)
    assert all(env[name] == "1" for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"))
    result = subprocess.run(
        [sys.executable, "-c", "import torch; print(torch.get_num_threads())"],
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert result.stdout.strip() == "1"


@pytest.mark.parametrize("threads", [0, True])
def test_invalid_worker_thread_count_fails_before_launch(tmp_path: Path, threads):
    with pytest.raises(RegressionError, match="positive integer"):
        server_environment(tmp_path, cpu_threads=threads)


@pytest.mark.parametrize("platform", ["cuda", "npu", "rocm"])
def test_fixed_worker_threads_also_reach_precision_capture(tmp_path: Path, monkeypatch, platform):
    from tests.e2e.accuracy.lingbot_world import runner

    calls = []
    monkeypatch.setenv("VLLM_OMNI_AR_DIFFUSION_KV_GATHER", "1")
    monkeypatch.setenv("AR_DIFFUSION_KV_SCRATCH_BLOCKS_PER_BRANCH", "999")
    monkeypatch.setattr(runner.subprocess, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    runner._capture(
        tmp_path / "model",
        tmp_path / "precision.npz",
        {
            **runner.load_settings(runner.ROOT / f"tests/e2e/accuracy/lingbot_world/configs/{platform}.json", tmp_path),
            "cpu_threads_per_worker": 1,
        },
    )
    assert len(calls) == 1
    options = calls[0][1]
    assert options["cwd"] == runner.ROOT
    assert all(options["env"][name] == "1" for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"))
    assert options["env"]["VLLM_OMNI_AR_DIFFUSION_KV_GATHER"] == "0"
    assert options["env"]["AR_DIFFUSION_KV_SCRATCH_BLOCKS_PER_BRANCH"] == "0"


@pytest.mark.parametrize("change", [{"width": 640}, {"precision": "float16"}])
def test_precision_rejects_deployment_mismatch(tmp_path, change):
    from tests.e2e.accuracy.lingbot_world import runner

    settings = runner.load_settings(runner.ROOT / "tests/e2e/accuracy/lingbot_world/configs/cuda.json", tmp_path)
    with pytest.raises(runner.RegressionError, match="deployment"):
        runner._capture(tmp_path / "model", tmp_path / "precision.npz", {**settings, **change})


def test_precision_checks_effective_npu_stage_dtype(tmp_path):
    import yaml

    from tests.e2e.accuracy.lingbot_world import runner

    settings = runner.load_settings(ROOT / "tests/e2e/accuracy/lingbot_world/configs/npu.json", tmp_path)
    from vllm_omni.config.stage_config import resolve_deploy_yaml

    deploy = resolve_deploy_yaml(ROOT / STEPWISE_DEPLOY)
    deploy["platforms"]["npu"]["lingbot_profiles"]["a2_sp4"]["stages"][0]["dtype"] = "float16"
    path = tmp_path / "deployment.yaml"
    path.write_text(yaml.safe_dump(deploy))
    with pytest.raises(RegressionError, match="bfloat16 deployment"):
        runner._capture(tmp_path / "model", tmp_path / "precision.npz", {**settings, "deploy_config": str(path)})


def evaluator_repository(root: Path):
    directory = root / "tests/e2e/accuracy/lingbot_world"
    directory.mkdir(parents=True)
    evaluator_lock = root / "vllm_omni/benchmarks/realtime_video/evaluators.lock.json"
    evaluator_lock.parent.mkdir(parents=True)
    evaluator_lock.write_text('{"repositories": {}, "files": {}}')
    (directory / "opencv_provider.py").write_text("# canonical provider policy\n")
    (directory / "prepare.py").write_text("# evaluator provisioning\n")
    (root / "requirements").mkdir()
    (root / "requirements/video-quality.txt").write_text("example==1\n")
    (root / "requirements/video-quality-rocm.txt").write_text("example==1\n")


@pytest.mark.parametrize("broken", [False, True])
def test_source_import_preflight_uses_only_the_candidate(tmp_path, monkeypatch, broken):
    from tests.e2e.accuracy.lingbot_world import prepare

    package = tmp_path / "candidate" / "vllm_omni"
    cli = package / "entrypoints/cli"
    cli.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    model = package / "diffusion/models/lingbot_world"
    model.mkdir(parents=True)
    (model / "pipeline.py").write_text("")
    (cli / "main.py").write_text("raise ImportError('removed runtime API')\n" if broken else "def main(): pass\n")
    monkeypatch.setattr(prepare, "ROOT", tmp_path / "candidate")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "candidate"))
    if broken:
        with pytest.raises(RegressionError, match="candidate serving import preflight failed"):
            prepare.verify_source_imports()
    else:
        prepare.verify_source_imports()


def test_evaluator_cache_isolated_by_code_weights_and_dependencies(tmp_path: Path):
    from tests.e2e.accuracy.lingbot_world.prepare import evaluator_cache_key, evaluator_requirements

    evaluator_repository(tmp_path)
    initial = evaluator_cache_key(tmp_path)
    requirements = evaluator_requirements(tmp_path)
    requirements.write_text("example==2\n")
    assert evaluator_cache_key(tmp_path) != initial
    requirements.write_text("example==1\n")
    (tmp_path / "vllm_omni/benchmarks/realtime_video/evaluators.lock.json").write_text('{"revision": "different"}')
    assert evaluator_cache_key(tmp_path) != initial
    (tmp_path / "vllm_omni/benchmarks/realtime_video/evaluators.lock.json").write_text(
        '{"repositories": {}, "files": {}}'
    )
    (tmp_path / "tests/e2e/accuracy/lingbot_world/opencv_provider.py").write_text(
        "# changed canonical provider policy\n"
    )
    assert evaluator_cache_key(tmp_path) != initial
    (tmp_path / "tests/e2e/accuracy/lingbot_world/opencv_provider.py").write_text("# canonical provider policy\n")
    assert evaluator_cache_key(tmp_path) == initial
    (tmp_path / "tests/e2e/accuracy/lingbot_world/prepare.py").write_text("# changed evaluator provisioning\n")
    assert evaluator_cache_key(tmp_path) != initial


@pytest.mark.parametrize(
    ("hip", "lock", "index"), [(None, "video-quality.txt", "cu124"), ("6.1", "video-quality-rocm.txt", "rocm6.1")]
)
def test_evaluator_lock_and_wheels_follow_the_torch_build(tmp_path, monkeypatch, hip, lock, index):
    import torch

    from tests.e2e.accuracy.lingbot_world import prepare

    monkeypatch.setattr(torch.version, "hip", hip)
    assert prepare.evaluator_requirements(tmp_path) == tmp_path / "requirements" / lock
    assert prepare._evaluator_torch_index().endswith("/" + index)


def test_rocm_lock_differs_from_cuda_only_in_the_torch_stack():
    def pins(name):
        lines = (Path("requirements") / name).read_text().splitlines()
        return dict(line.split("==", 1) for line in lines if line and not line.startswith((" ", "#")))

    cuda, rocm = pins("video-quality.txt"), pins("video-quality-rocm.txt")
    torch_stack = {"torch", "torchvision", "triton", "pytorch-triton-rocm"}
    assert {
        name: version for name, version in cuda.items() if name not in torch_stack and not name.startswith("nvidia-")
    } == {name: version for name, version in rocm.items() if name not in torch_stack}
    assert (rocm["torch"], rocm["torchvision"], rocm["pytorch-triton-rocm"]) == (
        "2.4.0+rocm6.1",
        "0.19.0+rocm6.1",
        "3.0.0",
    )


@pytest.mark.parametrize("hip", [None, "6.1"])
def test_evaluator_environment_drops_the_host_rocm_stack_on_rocm(tmp_path, monkeypatch, hip):
    import torch

    from vllm_omni.benchmarks.realtime_video.eval import _evaluator_environment

    monkeypatch.setattr(torch.version, "hip", hip)
    host = {
        "HIP_FORCE_DEV_KERNARG": "1",
        "MIOPEN_DEBUG_CONV_GEMM": "0",
        "ROCM_PATH": "/host/rocm",
        "LD_LIBRARY_PATH": "/host/rocm/lib",
        "PYTHONPATH": "/host/rocm/share/amd_smi",
    }
    for name, value in {**host, "HIP_VISIBLE_DEVICES": "3", "CUDA_VISIBLE_DEVICES": "0"}.items():
        monkeypatch.setenv(name, value)
    with _evaluator_environment(tmp_path):
        for name in host:
            assert (name in os.environ) is (hip is None)
        assert os.environ["HIP_VISIBLE_DEVICES"] == "3" and os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    assert all(os.environ[name] == value for name, value in host.items())


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("valid", [False, True])
def test_evaluator_asset_staging_preserves_other_writers_and_rejects_corruption(tmp_path, monkeypatch, cached, valid):
    from io import BytesIO

    from tests.e2e.accuracy.lingbot_world import prepare

    repository = tmp_path / "repository"
    evaluator_repository(repository)
    relative = "wbench/weights/model.bin"
    expected = b"pinned asset"
    payload = expected if valid else b"corrupted asset"
    lock = repository / "vllm_omni/benchmarks/realtime_video/evaluators.lock.json"
    lock.write_text(
        json.dumps(
            {
                "repositories": {},
                "files": {relative: hashlib.sha256(expected).hexdigest()},
                "urls": {relative: "https://example.invalid/model.bin"},
            }
        )
    )
    monkeypatch.setattr(prepare, "ROOT", repository)
    root = tmp_path / "evaluator"
    destination = root / relative
    destination.parent.mkdir(parents=True)
    foreign_partial = destination.with_name(destination.name + ".partial")
    foreign_partial.write_bytes(b"another writer owns this download")
    # Reach the asset stage without invoking any environment provisioning.
    (root / "environment-ready").write_text(prepare.evaluator_cache_key(repository) + "\n")

    def stop_after_assets(*args):
        raise RuntimeError("asset stage completed")

    monkeypatch.setattr(prepare, "verify_environment", stop_after_assets)
    if cached:
        cache = tmp_path / "shared-cache"
        source = cache / relative
        source.parent.mkdir(parents=True)
        source.write_bytes(payload)
        monkeypatch.setenv("LINGBOT_EVALUATOR_CACHE", str(cache))
    else:
        monkeypatch.delenv("LINGBOT_EVALUATOR_CACHE", raising=False)
        monkeypatch.setattr(prepare.urllib.request, "urlopen", lambda *args, **kwargs: BytesIO(payload))
    error = RuntimeError if valid else RegressionError
    message = "asset stage completed" if valid else "Downloaded asset checksum mismatch"
    with pytest.raises(error, match=message):
        prepare.prepare_evaluators(root)
    assert foreign_partial.read_bytes() == b"another writer owns this download"
    assert destination.read_bytes() == expected if valid else not destination.exists()
    assert not list(destination.parent.glob(f".{destination.name}-*"))


def test_ready_evaluator_is_never_resynced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from tests.e2e.accuracy.lingbot_world import prepare

    repository = tmp_path / "repository"
    evaluator_repository(repository)
    monkeypatch.setattr(prepare, "ROOT", repository)
    monkeypatch.setattr(
        prepare,
        "verify_environment",
        lambda *args: {"opencv-python": "4.11.0.86", "opencv-python-headless": "4.11.0.86"},
    )
    calls = []

    def provision(command, **kwargs):
        calls.append(command)
        if command[:2] == ["uv", "venv"]:
            python = Path(command[-1]) / "bin/python"
            python.parent.mkdir(parents=True)
            python.touch()
        if len(command) > 2 and command[1] == "-I":
            return subprocess.CompletedProcess(
                command,
                0,
                stdout=json.dumps(
                    {
                        "schema_version": 1,
                        "provider": "opencv-python-headless",
                        "provider_version": "4.11.0.86",
                        "opencv_version": "4.11.0",
                        "opencv_build_sha256": "a" * 64,
                        "native_module_sha256": "b" * 64,
                        "module_path": str(tmp_path / "cv2/__init__.py"),
                        "python": command[0],
                        "verified_files": 2,
                    }
                ),
            )
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(prepare.subprocess, "run", provision)
    root = tmp_path / "cache"
    prepare._prepare_evaluators(root)
    prepare._prepare_evaluators(root)
    assert sum(command[:3] == ["uv", "pip", "sync"] for command in calls) == 1
    assert sum(command[:3] == ["uv", "pip", "install"] for command in calls) == 1
    prepare.evaluator_requirements(repository).write_text("example==2\n")
    with pytest.raises(RegressionError, match="fresh evaluator root"):
        prepare._prepare_evaluators(root)
    assert sum(command[:3] == ["uv", "pip", "sync"] for command in calls) == 1


def opencv_provider_installation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import binascii
    from importlib.metadata import PathDistribution
    from types import ModuleType

    from tests.e2e.accuracy.lingbot_world import opencv_provider

    site = tmp_path / "site"
    module = site / "cv2"
    module.mkdir(parents=True)
    expected = {"__init__.py": b"# headless loader\n", "cv2.abi3.so": b"headless native binary\n"}
    for name, value in expected.items():
        (module / name).write_bytes(value)
    info = site / "opencv_python_headless-4.11.0.86.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Name: opencv-python-headless\nVersion: 4.11.0.86\n")
    records = []
    for name, value in expected.items():
        digest = binascii.b2a_base64(hashlib.sha256(value).digest(), newline=False).decode().rstrip("=")
        digest = digest.replace("+", "-").replace("/", "_")
        records.append(f"cv2/{name},sha256={digest},{len(value)}")
    (info / "RECORD").write_text("\n".join(records) + "\n")
    distribution = PathDistribution(info)
    lookup = opencv_provider.metadata.distribution
    monkeypatch.setattr(
        opencv_provider.metadata,
        "distribution",
        lambda name: distribution if name == opencv_provider.PROVIDER else lookup(name),
    )
    cv2 = ModuleType("cv2")
    cv2.__dict__.update(
        __file__=str(module / "__init__.py"),
        __version__="4.11.0",
        getBuildInformation=lambda: "canonical headless build",
    )
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    return opencv_provider, module, info, cv2


def test_opencv_provider_verifies_imported_files_not_only_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    provider, module, _, _ = opencv_provider_installation(tmp_path, monkeypatch)
    result = provider.verify_opencv_provider("4.11.0.86")
    assert result["provider"] == "opencv-python-headless"
    assert result["provider_version"] == "4.11.0.86"
    assert result["module_path"] == str((module / "__init__.py").resolve())
    assert result["native_module_sha256"] == hashlib.sha256((module / "cv2.abi3.so").read_bytes()).hexdigest()
    assert result["verified_files"] == 2


@pytest.mark.parametrize("overwritten", ["__init__.py", "cv2.abi3.so"])
def test_opencv_provider_rejects_shared_namespace_overwrite(tmp_path, monkeypatch, overwritten):
    provider, module, _, _ = opencv_provider_installation(tmp_path, monkeypatch)
    (module / overwritten).write_bytes(b"GUI distribution overwrote this file; package versions stayed the same")
    with pytest.raises(ValueError, match="provider file mismatch"):
        provider.verify_opencv_provider("4.11.0.86")


def test_opencv_provider_rejects_import_from_another_location(tmp_path, monkeypatch):
    provider, _, _, cv2 = opencv_provider_installation(tmp_path, monkeypatch)
    cv2.__file__ = str(tmp_path / "other/cv2/__init__.py")
    with pytest.raises(ValueError, match="imported module"):
        provider.verify_opencv_provider("4.11.0.86")


def test_opencv_provider_requires_recorded_native_binary(tmp_path, monkeypatch):
    provider, _, info, _ = opencv_provider_installation(tmp_path, monkeypatch)
    record = info / "RECORD"
    record.write_text("\n".join(row for row in record.read_text().splitlines() if "cv2.abi3.so" not in row) + "\n")
    with pytest.raises(ValueError, match="native module"):
        provider.verify_opencv_provider("4.11.0.86")


def test_opencv_provider_rejects_wrong_pinned_version(tmp_path, monkeypatch):
    provider, _, _, _ = opencv_provider_installation(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="provider version"):
        provider.verify_opencv_provider("4.12.0.88")


@pytest.mark.parametrize("field,value", [("provider", "opencv-python"), ("verified_files", 0), ("python", "other")])
def test_opencv_provider_record_rejects_incompatible_interpreter_or_owner(tmp_path, monkeypatch, field, value):
    provider, _, _, _ = opencv_provider_installation(tmp_path, monkeypatch)
    record = provider.verify_opencv_provider("4.11.0.86")
    record[field] = value
    with pytest.raises(ValueError, match="OpenCV provider"):
        provider.validate_opencv_provider_record(record, expected_version="4.11.0.86", python=sys.executable)


@pytest.mark.parametrize("mutation", ["binary", "record"])
def test_ready_evaluator_rejects_changed_opencv_without_reinstall(tmp_path, monkeypatch, mutation):
    from tests.e2e.accuracy.lingbot_world import prepare

    repository = tmp_path / "repository"
    evaluator_repository(repository)
    monkeypatch.setattr(prepare, "ROOT", repository)
    monkeypatch.setattr(
        prepare,
        "verify_environment",
        lambda *args: {"opencv-python": "4.11.0.86", "opencv-python-headless": "4.11.0.86"},
    )
    root = tmp_path / "ready"
    python = root / "venv/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    (root / "environment-ready").write_text(prepare.evaluator_cache_key(repository) + "\n")
    provider = {
        "schema_version": 1,
        "provider": "opencv-python-headless",
        "provider_version": "4.11.0.86",
        "opencv_version": "4.11.0",
        "opencv_build_sha256": "a" * 64,
        "native_module_sha256": "b" * 64,
        "module_path": str(tmp_path / "cv2/__init__.py"),
        "python": str(python),
        "verified_files": 2,
    }
    stored = {**provider, "opencv_build_sha256": "c" * 64} if mutation == "record" else provider
    (root / "opencv-provider.json").write_text(json.dumps(stored))
    original = {p: p.read_bytes() for p in (root / "environment-ready", root / "opencv-provider.json")}
    calls = []

    def probe(command, **kwargs):
        calls.append(command)
        if len(command) > 2 and command[1] == "-I":
            if mutation == "binary":
                raise subprocess.CalledProcessError(1, command, stderr="OpenCV provider file mismatch: cv2/cv2.abi3.so")
            return subprocess.CompletedProcess(command, 0, stdout=json.dumps(provider))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(prepare.subprocess, "run", probe)
    with pytest.raises(RegressionError, match="OpenCV provider"):
        prepare._prepare_evaluators(root)
    assert not any(command[:2] == ["uv", "pip"] for command in calls)
    assert all(p.read_bytes() == value for p, value in original.items())


@pytest.mark.parametrize(("platform", "cards"), [("cuda", 2), ("npu", 4), ("rocm", 2)])
def test_accuracy_and_perf_use_the_same_actual_device_topology(platform, cards):
    from vllm_omni.config.stage_config import _apply_platform_overrides, load_deploy_config

    profile = json.loads((ROOT / f"tests/e2e/accuracy/lingbot_world/configs/{platform}.json").read_text())
    directory = ROOT / "tests/dfx/perf/tests"
    tests = json.loads((directory / "test_lingbot_world_realtime.json").read_text())
    if platform == "cuda":
        reference = tests[0]
        tests = [test for test in tests if test["test_name"].endswith("_usp2_fast_clean_kv")]
        (fast,) = tests
        assert fast["test_name"] != reference["test_name"]
        control = reference["benchmark_params"][0]
        candidate = fast["benchmark_params"][0]
        assert control["baseline"]["H100"] != candidate["baseline"]["H100"]
        assert control["name"] != candidate["name"]
        assert f"recipe={candidate['name']}" in candidate["metadata"]
        assert reference["server_params"]["serve_args"]["deploy-config"] == STEPWISE_DEPLOY
        assert reference["server_params"]["stage_overrides"] == {"0": {"lingbot_profile": "bf16_sp2"}}
        excluded = {"baseline", "name", "metadata", "result_record"}
        assert {k: v for k, v in candidate.items() if k not in excluded} == {
            k: v for k, v in control.items() if k not in excluded
        }
    entry = next(
        test
        for test in tests
        if any(
            platform in mark.get("hardware_marks", {}).get("res", {}) for mark in test["mark"] if isinstance(mark, dict)
        )
    )
    assert f"deploy_config={STEPWISE_DEPLOY}" in entry["benchmark_params"][0]["metadata"]
    assert entry["server_params"]["serve_args"]["deploy-config"] == profile["deploy_config"] == STEPWISE_DEPLOY
    assert profile["cards"] == profile["dies"] == profile.get("reserved_cards", cards) == cards
    args = server_arguments(profile)
    assert args[args.index("--deploy-config") + 1] == str(ROOT / STEPWISE_DEPLOY)
    overrides = json.loads(args[args.index("--stage-overrides") + 1])
    assert (
        overrides == entry["server_params"]["stage_overrides"] == {"0": {"lingbot_profile": profile["lingbot_profile"]}}
    )
    deploy = _apply_platform_overrides(
        load_deploy_config(ROOT / STEPWISE_DEPLOY),
        platform=platform,
        cli_overrides={"stage_0_lingbot_profile": profile["lingbot_profile"]},
    )
    (stage,) = deploy.stages
    (params,) = entry["benchmark_params"]
    assert deploy.dtype == "bfloat16"
    assert stage.devices == ",".join(map(str, range(cards)))
    parallel = stage.engine_extras["parallel_config"]
    assert parallel["sequence_parallel_size"] == parallel["ulysses_degree"] == cards
    assert parallel["tensor_parallel_size"] == parallel["ring_degree"] == 1
    model = stage.engine_extras["model_config"]
    assert model["ar_diffusion_height"] == profile["height"] == params["realtime_video_height"] == 480
    assert model["ar_diffusion_width"] == profile["width"] == params["realtime_video_width"] == 832
    assert model.get("lingbot_sp_fast_path", False) is (platform == "cuda")


@pytest.mark.parametrize(
    ("key", "cards", "compares_limits"),
    [("lingbot-npu-nightly-performance", 4, True), ("lingbot-npu-nightly-performance-a2-8npu", 8, False)],
)
def test_npu_nightly_perf_jobs_stage_only_the_eight_card_comparison(key, cards, compares_limits):
    import shlex

    import yaml

    pipeline = yaml.safe_load((ROOT / ".buildkite/npu/test-npu-nightly.yml").read_text())
    (step,) = [step for group in pipeline["steps"] for step in group.get("steps", []) if step.get("key") == key]
    assert step["mirror_hardwares"] == f"a2b3_npu_{cards}"
    assert step["artifact_paths"] == ["tests/dfx/perf/results/*.json"]
    # Both jobs run the same perf config on the same image, so they watch the same sources.
    assert step["source_file_dependencies"] == ["lingbot_world_perf", "ci_npu"]
    assert step["depends_on"] == "image-build-a2"
    assert not {"soft_fail", "continue_on_failure"} & step.keys()
    assert not any(token in command for command in step["commands"] for token in ("set +e", "||", "; true"))
    args = shlex.split(step["commands"][-1])
    assert args[:4] == ["pytest", "-s", "-v", "tests/dfx/perf/scripts/run_benchmark.py"]
    assert args[args.index("--test-config-file") + 1] == "tests/dfx/perf/tests/test_lingbot_world_realtime.json"
    assert args[args.index("-m") + 1] == f"full_model and diffusion and npu and A2 and cards_{cards}"
    assert ("--assert-baseline" in args) is compares_limits
    assert "--require-baseline" not in args


@pytest.mark.parametrize(
    ("key", "cards", "selector"),
    [
        ("lingbot-cuda-nightly-performance", 2, "not clean_kv"),
        ("lingbot-cuda-nightly-performance-2gpu-fast", 2, "usp2_fast_clean_kv"),
        ("lingbot-cuda-nightly-performance-4gpu-fast", 4, "usp4_fast_clean_kv"),
    ],
)
def test_cuda_nightly_perf_jobs_compare_limits_without_requiring_a_baseline(key, cards, selector):
    """Every H100 LingBot perf job compares its limits; a missing baseline warns instead of failing."""
    import shlex

    import yaml

    pipeline = yaml.safe_load((ROOT / ".buildkite/cuda/test-nightly.yml").read_text())
    (step,) = [step for group in pipeline["steps"] for step in group.get("steps", []) if step.get("key") == key]
    assert step["mirror_hardwares"] == f"h100_{cards}"
    assert step["artifact_paths"] == ["tests/dfx/perf/results/*.json"]
    assert not {"soft_fail", "continue_on_failure"} & step.keys()
    args = shlex.split(step["commands"][-1])
    assert args[:4] == ["pytest", "-s", "-v", "tests/dfx/perf/scripts/run_benchmark.py"]
    assert args[args.index("--test-config-file") + 1] == "tests/dfx/perf/tests/test_lingbot_world_realtime.json"
    assert args[args.index("-k") + 1] == selector
    assert args[args.index("-m") + 1] == f"full_model and diffusion and cuda and H100 and cards_{cards}"
    assert "--assert-baseline" in args
    assert "--require-baseline" not in args
