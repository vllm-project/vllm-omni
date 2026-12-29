# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The LingBot stepwise deploy config must keep serving on the AR-Diffusion path.

`WS /v1/realtime/video` only reaches the stepwise code when the stage selects the
AR-Diffusion runner and asks for streamed step execution, so those fields are
pinned here rather than left to drift.
"""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest
import yaml

from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.config.stage_config import _apply_platform_overrides, load_deploy_config

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_DEPLOY = "lingbot_world_v2_stepwise.yaml"


@pytest.fixture
def deploy():
    return load_deploy_config(get_deploy_config_path(_DEPLOY))


@pytest.fixture
def stage(deploy):
    assert deploy.dtype == "bfloat16"
    (stage,) = deploy.stages
    return stage


def test_stage_selects_the_ar_diffusion_engine_and_pipeline(stage) -> None:
    assert stage.model_class_name == "LingBotWorldCausalDMDPipeline"
    assert stage.engine_extras["engine_backend"] == "vllm_omni.experimental.ar_diffusion.engine.ARDiffusionEngine"


def test_stage_requests_streamed_step_execution_on_one_sequence(stage) -> None:
    assert stage.step_execution is True
    assert stage.engine_extras["streaming_output"] is True
    # AR-Diffusion binds one session per runner invocation; batching requests
    # would break that contract, so the runner rejects max_num_seqs > 1.
    assert stage.max_num_seqs == 1
    assert stage.default_sampling_params["num_inference_steps"] == 4


def test_stage_declares_the_fixed_ar_cache_geometry(stage) -> None:
    model_config = stage.engine_extras["model_config"]
    # The KV cache geometry is fixed at load time, so a served request must ask
    # for exactly this resolution.
    assert model_config["lingbot_reuse_last_step_kv"] is False
    assert model_config["ar_diffusion_height"] == 480
    assert model_config["ar_diffusion_width"] == 832
    assert model_config["ar_diffusion_kv_config"]["gpu_memory_fraction"] == 0.6


def test_load_keeps_single_device_eager_bf16(stage) -> None:
    model = stage.engine_extras["model_config"]
    assert stage.devices == "0"
    assert stage.enforce_eager is True
    assert stage.engine_extras.get("quantization_config") is None
    assert not model.get("lingbot_sp_fast_path")
    assert not model.get("lingbot_vae_decode_fast_path")
    assert model["ar_diffusion_kv_config"] == {"gpu_memory_fraction": 0.6, "warmup_cudagraph": True}


@pytest.mark.parametrize(
    "platform,profile,degree", [("cuda", "sm90_sp2", 2), ("cuda", "sm90_sp4", 4), ("npu", "a2_sp8", 8)]
)
@pytest.mark.parametrize(
    "checkpoint,multi_device",
    [
        pytest.param(None, False, id="missing"),
        pytest.param({"num_layers": 30, "num_attention_heads": 12, "ffn_dim": 8960}, False, id="1.3b"),
        pytest.param({"num_layers": 40, "num_attention_heads": 40, "ffn_dim": 13824}, True, id="14b"),
        pytest.param({"_class_name": "CausalLingBotWorldTransformer3DModel"}, True, id="14b-defaults"),
    ],
)
def test_auto_profile_checks_checkpoint_geometry(
    deploy, tmp_path, monkeypatch, platform, profile, degree, checkpoint, multi_device
):
    from vllm_omni.config import lingbot_world

    monkeypatch.setattr(lingbot_world, "_automatic_profile", lambda platform: profile)
    config = tmp_path / "transformer" / "config.json"
    config.parent.mkdir()
    if checkpoint is not None:
        config.write_text(json.dumps(checkpoint))
    (stage,) = _apply_platform_overrides(deploy, platform, cli_overrides={"model": str(tmp_path)}).stages
    if multi_device:
        assert stage.devices == ",".join(map(str, range(degree)))
        assert stage.engine_extras["parallel_config"]["ulysses_degree"] == degree
    else:
        assert stage.devices == "0"
        assert stage.enforce_eager is True
        assert stage.engine_extras.get("quantization_config") is None
        assert not stage.engine_extras["model_config"].get("lingbot_sp_fast_path")


@pytest.mark.parametrize("root_heads,stage_heads", [(40, 12), (12, 40)])
@pytest.mark.parametrize("source", ["stage", "platform", "nested", "subdir"])
def test_auto_profile_uses_worker_checkpoint(tmp_path, monkeypatch, root_heads, stage_heads, source):
    from vllm_omni.config import lingbot_world, resolve_omni_config
    from vllm_omni.engine.stage_init_utils import build_engine_args_dict_from_omni_stage_config
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
    monkeypatch.setattr(lingbot_world, "_compatible_cuda_count", lambda: 2)
    root = tmp_path / "root"
    worker = root / "worker" if source == "subdir" else tmp_path / "worker"
    for path, heads in ((root, root_heads), (worker, stage_heads)):
        (path / "transformer").mkdir(parents=True)
        (path / "transformer/config.json").write_text(json.dumps({"num_attention_heads": heads}))

    overlay: dict[str, object] = {"base_config": str(get_deploy_config_path(_DEPLOY))}
    if source == "subdir":
        overlay["stages"] = [{"stage_id": 0, "model_subdir": worker.name}]
    elif source == "stage":
        overlay["stages"] = [{"stage_id": 0, "model": str(worker)}]
    else:
        overlay["stages"] = [{"stage_id": 0, "model": str(root)}]
        settings: dict[str, object] = {"stage_id": 0, "model": str(worker)}
        if source == "nested":
            settings.update(model=str(root), engine_extras={"model": str(worker)})
        overlay["platforms"] = {"cuda": {"stages": [settings]}}
    deploy_path = tmp_path / "deploy.yaml"
    deploy_path.write_text(yaml.safe_dump(overlay, sort_keys=False))
    resolved = resolve_omni_config(
        str(root),
        trust_remote_code=False,
        deploy_config_path=str(deploy_path),
        cli_overrides={},
        stage_overrides=None,
        strategy_config_path=None,
    )
    stage = resolved.stage_by_id(0)
    args = build_engine_args_dict_from_omni_stage_config(stage, model=str(root))
    assert args["model"] == str(worker)
    fast = stage_heads == 40
    assert stage.runtime_config.devices == ("0,1" if fast else "0")
    assert args["enforce_eager"] is (not fast)
    assert args["model_config"].get("lingbot_sp_fast_path", False) is fast
    assert (args.get("quantization_config") is not None) is fast


@pytest.mark.parametrize("degree", [2, 4])
def test_stepwise_sm90_profiles_keep_full_clean_kv_and_camera_precision(deploy, degree) -> None:
    cli = {"stage_0_lingbot_profile": f"sm90_sp{degree}"}
    (stage,) = _apply_platform_overrides(deploy, "cuda", cli_overrides=cli).stages
    assert not cli
    model = stage.engine_extras["model_config"]
    assert stage.devices == ",".join(map(str, range(degree)))
    assert stage.enforce_eager is False
    assert stage.engine_extras["parallel_config"] == {
        "tensor_parallel_size": 1,
        "sequence_parallel_size": degree,
        "ulysses_degree": degree,
        "ring_degree": 1,
    }
    assert model["lingbot_sp_fast_path"] is True
    assert model["lingbot_vae_decode_fast_path"] == "fused"
    assert model["ar_diffusion_kv_config"]["warmup_cudagraph"] is True
    assert model["ar_diffusion_kv_config"]["superpage_tokens"] == 160
    assert stage.default_sampling_params["num_inference_steps"] == 4
    quant = stage.engine_extras["quantization_config"]
    assert quant["method"] == "fp8"
    assert set(quant["ignored_layers"]) == {
        *(f"transformer.blocks.{i}.cam_injector_layer{j}" for i in range(40) for j in (1, 2)),
        "transformer.c2ws_hidden_states_layer1",
        "transformer.c2ws_hidden_states_layer2",
    }


@pytest.mark.parametrize(
    ("platform", "visible", "degree"),
    [
        ("cuda", 1, 1),
        ("cuda", 2, 2),
        ("cuda", 4, 4),
        ("rocm", 2, 2),
        ("rocm", 4, 1),
        ("npu", 4, 4),
        ("npu", 8, 8),
        ("npu", 16, 1),
        ("cpu", 0, 1),
    ],
)
def test_auto_profile_uses_exact_supported_visible_counts(deploy, monkeypatch, platform, visible, degree):
    from vllm_omni.config import lingbot_world
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(lingbot_world, "_compatible_cuda_count", lambda: visible)
    monkeypatch.setattr(current_omni_platform, "get_device_count", lambda: visible)
    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu=SimpleNamespace(get_device_name=lambda device: "Ascend910B3"))
    )
    (stage,) = _apply_platform_overrides(deploy, platform).stages
    assert stage.devices == ",".join(map(str, range(degree)))
    assert stage.engine_extras.get("parallel_config", {}).get("sequence_parallel_size", 1) == degree


@pytest.mark.parametrize("last_device", ["Ascend910B2", "Ascend910_9391", None, RuntimeError("name unavailable")])
def test_npu_auto_requires_a2_on_all_visible_devices(deploy, monkeypatch, last_device):
    from vllm_omni.platforms import current_omni_platform

    queried = []

    def get_device_name(device):
        queried.append(device)
        if device != 3:
            return "Ascend910B3"
        if isinstance(last_device, RuntimeError):
            raise last_device
        return last_device

    monkeypatch.setattr(current_omni_platform, "get_device_count", lambda: 4)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu=SimpleNamespace(get_device_name=get_device_name)))
    (stage,) = _apply_platform_overrides(deploy, "npu").stages
    assert queried == [0, 1, 2, 3]
    assert stage.devices == ("0,1,2,3" if last_device == "Ascend910B2" else "0")


def test_explicit_a2_profile_does_not_probe_npu(deploy, monkeypatch):
    from vllm_omni.config import lingbot_world

    def unexpected():
        pytest.fail("Explicit A2 profile must not probe NPUs.")

    monkeypatch.setattr(lingbot_world, "_compatible_npu_count", unexpected)
    cli = {"stage_0_lingbot_profile": "a2_sp8"}
    (stage,) = _apply_platform_overrides(deploy, "npu", cli_overrides=cli).stages
    assert stage.devices == "0,1,2,3,4,5,6,7"


@pytest.mark.parametrize(
    "problem", [None, "mixed", "missing_sage", "missing_nvml", "unsupported_count", "nvml_error", "fa2"]
)
def test_cuda_auto_requires_all_sm90_devices_and_sage(deploy, monkeypatch, problem):
    from vllm.utils.import_utils import import_pynvml

    from vllm_omni.config import lingbot_world
    from vllm_omni.experimental.ar_diffusion.kv_cache import sage_sp2

    nvml = import_pynvml()

    class Inventory:
        def device_count(self):
            return 3 if problem == "unsupported_count" else 2

        def get_device_capability(self, device_id):
            if problem == "nvml_error" and device_id == 1:
                raise nvml.NVMLError(nvml.NVML_ERROR_GPU_IS_LOST)
            return (8, 0) if problem == "mixed" and device_id == 1 else (9, 0)

    probes = []

    def inventory():
        if problem == "missing_nvml":
            raise ImportError("libcuda.so.1")
        return Inventory()

    def check_sage():
        probes.append(True)
        if problem == "missing_sage":
            raise RuntimeError("missing Sage extensions or Gluon")

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(lingbot_world, "_nvml_cuda_platform", inventory)
    monkeypatch.setattr(sage_sp2, "_sage_ops", check_sage)
    monkeypatch.setattr(lingbot_world, "_paged_fa_version", lambda: 2 if problem == "fa2" else 3)
    (stage,) = _apply_platform_overrides(deploy, "cuda").stages
    assert stage.devices == ("0,1" if problem is None else "0")
    assert stage.enforce_eager is (problem is not None)
    assert len(probes) == (1 if problem in (None, "missing_sage", "fa2") else 0)


def test_cuda_auto_does_not_hide_unrelated_probe_errors(deploy, monkeypatch):
    from vllm_omni.config import lingbot_world

    def inventory():
        raise KeyError("not an NVML failure")

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(lingbot_world, "_nvml_cuda_platform", inventory)
    with pytest.raises(KeyError):
        _apply_platform_overrides(deploy, "cuda")


def _overlay(tmp_path, body: str):
    path = tmp_path / "overlay.yaml"
    path.write_text(f"base_config: {get_deploy_config_path(_DEPLOY)}\n{body}")
    return load_deploy_config(path)


@pytest.mark.parametrize(
    ("body", "devices", "degree"),
    [
        ('stages:\n  - stage_id: 0\n    devices: "1"\n', "1", 1),
        ('stages:\n  - stage_id: 0\n    devices: "0"\n', "0", 1),
        ("stages:\n  - stage_id: 0\n    parallel_config:\n      sequence_parallel_size: 1\n", "0", 1),
        ('platforms:\n  cuda:\n    stages:\n      - stage_id: 0\n        devices: "2,3"\n', "2,3", 1),
        ('platforms:\n  cuda:\n    stages:\n      - stage_id: 0\n        devices: "0"\n', "0", 1),
        (
            "platforms:\n  cuda:\n    stages:\n      - stage_id: 0\n        engine_args:\n"
            '          max_num_seqs: 1\n        runtime:\n          devices: "3"\n',
            "3",
            1,
        ),
    ],
    ids=[
        "stage-devices",
        "stage-devices-same-as-bundled",
        "stage-parallel",
        "platform-devices",
        "platform-devices-same-as-bundled",
        "platform-runtime-devices",
    ],
)
def test_inherited_yaml_topology_skips_auto(tmp_path, monkeypatch, body, devices, degree):
    from vllm_omni.config import lingbot_world

    def unexpected():
        pytest.fail("Topology written in an inheriting YAML must not probe CUDA.")

    monkeypatch.setattr(lingbot_world, "_compatible_cuda_count", unexpected)
    (stage,) = _apply_platform_overrides(_overlay(tmp_path, body), "cuda").stages
    assert stage.devices == devices
    assert stage.enforce_eager is True
    assert stage.engine_extras.get("parallel_config", {}).get("sequence_parallel_size", 1) == degree
    assert not stage.engine_extras["model_config"].get("lingbot_sp_fast_path")


@pytest.mark.parametrize(
    "body",
    [
        "",
        "stages:\n  - stage_id: 0\n    max_num_seqs: 1\n",
        'platforms:\n  rocm:\n    stages:\n      - stage_id: 0\n        devices: "2,3"\n',
        "platforms:\n  cuda:\n    stages:\n      - stage_id: 0\n        max_num_seqs: 1\n",
    ],
    ids=["empty", "stage-setting", "other-platform-devices", "platform-setting"],
)
def test_inheriting_yaml_without_topology_keeps_auto(tmp_path, monkeypatch, body):
    from vllm_omni.config import lingbot_world

    monkeypatch.setattr(lingbot_world, "_compatible_cuda_count", lambda: 2)
    (stage,) = _apply_platform_overrides(_overlay(tmp_path, body), "cuda").stages
    assert stage.devices == "0,1"
    assert stage.engine_extras["model_config"]["lingbot_sp_fast_path"] is True


@pytest.mark.parametrize(
    "body",
    [
        'stages:\n  - stage_id: 0\n    devices: "0"\n',
        'platforms:\n  cuda:\n    stages:\n      - stage_id: 0\n        devices: "0"\n',
    ],
    ids=["stage-devices", "platform-devices"],
)
def test_topology_survives_a_second_inheritance_hop(tmp_path, monkeypatch, body):
    from vllm_omni.config import lingbot_world

    def unexpected():
        pytest.fail("Topology from an intermediate YAML must not probe CUDA.")

    (tmp_path / "middle.yaml").write_text(f"base_config: {get_deploy_config_path(_DEPLOY)}\n{body}")
    leaf = tmp_path / "leaf.yaml"
    leaf.write_text("base_config: middle.yaml\nstages:\n  - stage_id: 0\n    max_num_seqs: 1\n")
    monkeypatch.setattr(lingbot_world, "_compatible_cuda_count", unexpected)
    (stage,) = _apply_platform_overrides(load_deploy_config(leaf), "cuda").stages
    assert stage.devices == "0"
    assert stage.enforce_eager is True
    assert not stage.engine_extras["model_config"].get("lingbot_sp_fast_path")


def test_inherited_yaml_topology_preserves_named_profile(tmp_path):
    deploy = _overlay(tmp_path, 'stages:\n  - stage_id: 0\n    devices: "1"\n')
    cli = {"stage_0_lingbot_profile": "sm90_sp4"}
    (stage,) = _apply_platform_overrides(deploy, "cuda", cli_overrides=cli).stages
    assert stage.devices == "0,1,2,3"
    assert stage.engine_extras["model_config"]["lingbot_sp_fast_path"] is True


@pytest.mark.parametrize("inherited", [False, True], ids=["standalone", "inherited"])
@pytest.mark.parametrize(
    ("stage_placement", "platform_stages", "devices"),
    [
        ({"devices": "0"}, [], "0"),
        ({"devices": "1"}, [], "1"),
        ({"runtime": {"devices": "3"}}, [], "3"),
        ({}, [{"stage_id": 0, "devices": "2,3"}], "2,3"),
        ({}, [], "0,1"),
    ],
    ids=["bundled-devices-copied", "stage-devices", "runtime-devices", "platform-devices", "no-devices-keeps-auto"],
)
def test_user_copy_of_bundled_yaml_keeps_its_devices(
    tmp_path, monkeypatch, inherited, stage_placement, platform_stages, devices
):
    from vllm_omni.config import lingbot_world

    with open(get_deploy_config_path(_DEPLOY), encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    del raw["stages"][0]["devices"]
    raw["stages"][0].update(stage_placement)
    raw["platforms"]["cuda"]["stages"] = platform_stages
    path = tmp_path / "standalone.yaml"
    path.write_text(yaml.safe_dump(raw))
    if inherited:
        path = tmp_path / "leaf.yaml"
        path.write_text("base_config: standalone.yaml\nstages:\n  - stage_id: 0\n    max_num_seqs: 1\n")
    monkeypatch.setattr(lingbot_world, "_compatible_cuda_count", lambda: 2)
    (stage,) = _apply_platform_overrides(load_deploy_config(path), "cuda").stages
    assert stage.devices == devices
    assert bool(stage.engine_extras["model_config"].get("lingbot_sp_fast_path")) is (devices == "0,1")
    cli = {"stage_0_lingbot_profile": "sm90_sp4"}
    (stage,) = _apply_platform_overrides(load_deploy_config(path), "cuda", cli_overrides=cli).stages
    assert stage.devices == "0,1,2,3"


_STAGE_LORA = "stages:\n  - stage_id: 0\n    lora_path: /adapters/a\n"
_PIPELINE_TRANSFER = "weight_transfer_config:\n  backend: nccl\n"
_FAST_PATH_REJECTED = [
    (_STAGE_LORA, {}),
    ("stages:\n  - stage_id: 0\n    weight_transfer_config:\n      backend: nccl\n", {}),
    (_PIPELINE_TRANSFER, {}),
    ("platforms:\n  cuda:\n    stages:\n      - stage_id: 0\n        lora_path: /adapters/a\n", {}),
    ("", {"stage_0_lora_path": "/adapters/a"}),
    ("", {"lora_path": "/adapters/a"}),
    ("", {"stage_0_weight_transfer_config": {"backend": "nccl"}}),
    ("", {"weight_transfer_config": {"backend": "nccl"}}),
]
_FAST_PATH_REJECTED_IDS = [
    "stage-lora",
    "stage-transfer",
    "pipeline-transfer",
    "platform-stage-lora",
    "stage-cli-lora",
    "cli-lora",
    "stage-cli-transfer",
    "cli-transfer",
]
_MODULE_OFFLOAD = {"mode": "module", "components": ["text_encoder"]}
_STAGE_OFFLOAD = (
    "stages:\n  - stage_id: 0\n    diffusion_offload_config:\n      mode: module\n      components: [text_encoder]\n"
)
_STAGE_CPU_OFFLOAD = "stages:\n  - stage_id: 0\n    enable_cpu_offload: true\n"
_CUDA_STAGE = "platforms:\n  cuda:\n    stages:\n      - stage_id: 0\n"
_LEGACY_OFFLOAD_FLAGS = [
    "enable_cpu_offload",
    "enable_layerwise_offload",
    "enable_distributed_layerwise_offload",
    "enable_submodule_offload",
]
_OFFLOAD_REQUESTED = [
    (_STAGE_OFFLOAD, {}),
    *((f"stages:\n  - stage_id: 0\n    {flag}: true\n", {}) for flag in _LEGACY_OFFLOAD_FLAGS),
    (_CUDA_STAGE + "        enable_cpu_offload: true\n", {}),
    ("", {"stage_0_diffusion_offload_config": _MODULE_OFFLOAD}),
    ("", {"enable_layerwise_offload": True}),
]
_OFFLOAD_REQUESTED_IDS = ["stage-config", *_LEGACY_OFFLOAD_FLAGS, "platform-flag", "stage-cli-config", "cli-flag"]


@pytest.mark.parametrize(
    ("body", "cli"),
    _FAST_PATH_REJECTED + _OFFLOAD_REQUESTED,
    ids=_FAST_PATH_REJECTED_IDS + _OFFLOAD_REQUESTED_IDS,
)
def test_auto_keeps_baseline_when_fast_path_would_reject_the_stage(tmp_path, monkeypatch, body, cli):
    from vllm_omni.config import lingbot_world

    def unexpected():
        pytest.fail("A stage the fast path rejects must not probe CUDA.")

    monkeypatch.setattr(lingbot_world, "_compatible_cuda_count", unexpected)
    cli = dict(cli)
    (stage,) = _apply_platform_overrides(_overlay(tmp_path, body), "cuda", cli_overrides=cli).stages
    assert stage.devices == "0"
    assert stage.enforce_eager is True
    assert stage.engine_extras.get("quantization_config") is None
    assert not stage.engine_extras["model_config"].get("lingbot_sp_fast_path")


@pytest.mark.parametrize(("body", "cli"), _FAST_PATH_REJECTED, ids=_FAST_PATH_REJECTED_IDS)
def test_explicit_fast_profile_keeps_the_rejected_option_for_startup_validation(tmp_path, monkeypatch, body, cli):
    from vllm_omni.config import lingbot_world

    def unexpected():
        pytest.fail("An explicit profile must not probe CUDA.")

    monkeypatch.setattr(lingbot_world, "_compatible_cuda_count", unexpected)
    cli = {**cli, "stage_0_lingbot_profile": "sm90_sp2"}
    deploy = _overlay(tmp_path, body)
    (stage,) = _apply_platform_overrides(deploy, "cuda", cli_overrides=cli).stages
    assert stage.devices == "0,1"
    assert stage.engine_extras["model_config"]["lingbot_sp_fast_path"] is True
    assert "stage_0_lingbot_profile" not in cli
    lora = cli.get("stage_0_lora_path") or cli.get("lora_path") or stage.lora_path
    transfers = (
        cli.get("stage_0_weight_transfer_config"),
        cli.get("weight_transfer_config"),
        stage.engine_extras.get("weight_transfer_config"),
        deploy.weight_transfer_config,
    )
    assert lora == "/adapters/a" or {"backend": "nccl"} in transfers


@pytest.mark.parametrize(
    ("body", "cli", "lora"),
    [
        (_STAGE_LORA + "platforms:\n  cuda:\n    stages:\n      - stage_id: 0\n        lora_path: null\n", {}, None),
        ('stages:\n  - stage_id: 0\n    lora_path: ""\n', {}, ""),
        ("stages:\n  - stage_id: 0\n    lora_path: []\n", {}, []),
        ("", {"stage_0_lora_path": ""}, None),
        ("", {"lora_path": []}, None),
    ],
    ids=["platform-clears-inherited", "empty-string", "empty-list", "stage-cli-empty", "cli-empty"],
)
def test_auto_fast_profile_survives_cleared_or_empty_lora(tmp_path, monkeypatch, body, cli, lora):
    from vllm_omni.config import lingbot_world

    monkeypatch.setattr(lingbot_world, "_compatible_cuda_count", lambda: 2)
    deploy = _overlay(tmp_path, body)
    (stage,) = _apply_platform_overrides(deploy, "cuda", cli_overrides=dict(cli)).stages
    assert stage.devices == "0,1"
    assert stage.engine_extras["model_config"]["lingbot_sp_fast_path"] is True
    assert stage.lora_path == lora
    assert stage.engine_extras.get("weight_transfer_config") is None
    assert deploy.weight_transfer_config is None


@pytest.mark.parametrize(
    ("body", "field", "value"),
    [
        (_STAGE_OFFLOAD, "diffusion_offload_config", _MODULE_OFFLOAD),
        (_STAGE_CPU_OFFLOAD, "enable_cpu_offload", True),
    ],
    ids=["offload-config", "legacy-flag"],
)
def test_explicit_fast_profile_keeps_the_offload_request_for_startup_validation(tmp_path, body, field, value):
    cli = {"stage_0_lingbot_profile": "sm90_sp2"}
    (stage,) = _apply_platform_overrides(_overlay(tmp_path, body), "cuda", cli_overrides=cli).stages
    assert stage.devices == "0,1"
    assert stage.engine_extras["model_config"]["lingbot_sp_fast_path"] is True
    assert getattr(stage, field) == value


@pytest.mark.parametrize(
    ("body", "cli"),
    [
        (_STAGE_OFFLOAD + _CUDA_STAGE + "        diffusion_offload_config: null\n", {}),
        ("stages:\n  - stage_id: 0\n" + "".join(f"    {flag}: false\n" for flag in _LEGACY_OFFLOAD_FLAGS), {}),
        (_STAGE_CPU_OFFLOAD + _CUDA_STAGE + "        enable_cpu_offload: false\n", {}),
        (_STAGE_CPU_OFFLOAD, {"stage_0_enable_cpu_offload": False}),
    ],
    ids=["platform-clears-config", "false-flags", "platform-disables-flag", "stage-cli-disables-flag"],
)
def test_auto_fast_profile_survives_cleared_or_disabled_offload(tmp_path, monkeypatch, body, cli):
    from vllm_omni.config import lingbot_world

    monkeypatch.setattr(lingbot_world, "_compatible_cuda_count", lambda: 2)
    (stage,) = _apply_platform_overrides(_overlay(tmp_path, body), "cuda", cli_overrides=dict(cli)).stages
    assert stage.devices == "0,1"
    assert stage.engine_extras["model_config"]["lingbot_sp_fast_path"] is True
    assert stage.diffusion_offload_config is None


_STAGE_MODEL = "stages:\n  - stage_id: 0\n    model_config:\n"
_STAGE_HEIGHT = _STAGE_MODEL + "      ar_diffusion_height: 464\n"
_CUDA_MODEL = _CUDA_STAGE + "        model_config:\n"


@pytest.mark.parametrize(
    ("body", "cli", "kept"),
    [
        (_STAGE_HEIGHT, {}, {"ar_diffusion_height": 464}),
        (_STAGE_MODEL + "      ar_diffusion_width: 816\n", {}, {"ar_diffusion_width": 816}),
        (_STAGE_MODEL + "      lingbot_reuse_last_step_kv: true\n", {}, {"lingbot_reuse_last_step_kv": True}),
        (_STAGE_MODEL + "      lingbot_share_first_block_kv: true\n", {}, {"lingbot_share_first_block_kv": True}),
        (_CUDA_MODEL + "          ar_diffusion_height: 464\n", {}, {"ar_diffusion_height": 464}),
        (
            _CUDA_STAGE
            + "        engine_extras:\n          model_config:\n            lingbot_reuse_last_step_kv: true\n",
            {},
            {"lingbot_reuse_last_step_kv": True, "ar_diffusion_width": 832},
        ),
        ("", {"stage_0_model_config": {"ar_diffusion_height": 464}}, {"ar_diffusion_width": 832}),
        ("", {"model_config": {"lingbot_reuse_last_step_kv": True}}, {"ar_diffusion_height": 480}),
    ],
    ids=[
        "stage-height",
        "stage-width",
        "stage-reuse",
        "stage-first-block-sharing",
        "platform-height",
        "platform-extras-reuse",
        "stage-cli-partial-height",
        "cli-partial-reuse",
    ],
)
def test_auto_keeps_baseline_and_user_geometry_or_kv_reuse(tmp_path, monkeypatch, body, cli, kept):
    from vllm_omni.config import lingbot_world

    def unexpected():
        pytest.fail("Geometry or KV reuse the SM90 profile would replace must not probe CUDA.")

    monkeypatch.setattr(lingbot_world, "_compatible_cuda_count", unexpected)
    (stage,) = _apply_platform_overrides(_overlay(tmp_path, body), "cuda", cli_overrides=dict(cli)).stages
    model = stage.engine_extras["model_config"]
    assert stage.devices == "0"
    assert stage.enforce_eager is True
    assert not model.get("lingbot_sp_fast_path")
    assert kept.items() <= model.items()


@pytest.mark.parametrize(
    ("body", "cli"),
    [
        (_STAGE_MODEL + "      ar_diffusion_height: 480\n      lingbot_reuse_last_step_kv: false\n", {}),
        (_STAGE_HEIGHT + _CUDA_MODEL + "          ar_diffusion_height: 480\n", {}),
        (_STAGE_HEIGHT, {"stage_0_model_config": {"ar_diffusion_height": 480}}),
        ("", {"model_config": {"lingbot_reuse_last_step_kv": False}}),
    ],
    ids=["stage-defaults", "platform-restores-height", "stage-cli-restores-height", "cli-partial-defaults"],
)
def test_auto_fast_profile_survives_default_geometry_with_kv_reuse_off(tmp_path, monkeypatch, body, cli):
    from vllm_omni.config import lingbot_world

    monkeypatch.setattr(lingbot_world, "_compatible_cuda_count", lambda: 2)
    (stage,) = _apply_platform_overrides(_overlay(tmp_path, body), "cuda", cli_overrides=dict(cli)).stages
    model = stage.engine_extras["model_config"]
    assert stage.devices == "0,1"
    assert model["lingbot_sp_fast_path"] is True
    assert model["lingbot_reuse_last_step_kv"] is False
    assert (model["ar_diffusion_height"], model["ar_diffusion_width"]) == (480, 832)


@pytest.mark.parametrize(
    ("platform", "body", "cli", "kept"),
    [
        ("rocm", _STAGE_HEIGHT, {}, {"ar_diffusion_height": 464}),
        ("npu", _STAGE_HEIGHT, {}, {"ar_diffusion_height": 464}),
        ("rocm", "", {"stage_0_model_config": {"ar_diffusion_height": 464}}, {"ar_diffusion_width": 832}),
        ("npu", "", {"model_config": {"ar_diffusion_width": 816}}, {"ar_diffusion_height": 480}),
        (
            "rocm",
            _STAGE_MODEL + "      lingbot_share_first_block_kv: true\n",
            {},
            {"lingbot_share_first_block_kv": True},
        ),
    ],
    ids=["rocm-height", "npu-height", "rocm-cli-height", "npu-cli-width", "rocm-first-block-sharing"],
)
def test_other_automatic_profiles_keep_baseline_and_user_geometry(tmp_path, monkeypatch, platform, body, cli, kept):
    from vllm_omni.config import lingbot_world
    from vllm_omni.platforms import current_omni_platform

    def unexpected():
        pytest.fail("Geometry the automatic profile would replace must not probe devices.")

    monkeypatch.setattr(current_omni_platform, "get_device_count", unexpected)
    monkeypatch.setattr(lingbot_world, "_compatible_npu_count", unexpected)
    (stage,) = _apply_platform_overrides(_overlay(tmp_path, body), platform, cli_overrides=dict(cli)).stages
    assert stage.devices == "0"
    assert "parallel_config" not in stage.engine_extras
    assert kept.items() <= stage.engine_extras["model_config"].items()


@pytest.mark.parametrize(
    ("platform", "profile", "devices"),
    [("cuda", "sm90_sp2", "0,1"), ("rocm", "bf16_sp2", "0,1"), ("npu", "a2_sp4", "0,1,2,3")],
)
def test_explicit_profile_still_applies_over_user_geometry(tmp_path, platform, profile, devices):
    cli = {"stage_0_lingbot_profile": profile}
    (stage,) = _apply_platform_overrides(_overlay(tmp_path, _STAGE_HEIGHT), platform, cli_overrides=cli).stages
    assert stage.devices == devices
    assert stage.engine_extras["model_config"].get("lingbot_sp_fast_path", False) is (platform == "cuda")
    assert stage.engine_extras["model_config"]["ar_diffusion_height"] == 480


_STAGE_ACTION_ROOT = (
    _STAGE_MODEL
    + "      lingbot_action_root: /actions\n"
    + "      ar_diffusion_kv_config:\n        gpu_memory_fraction: 0.5\n        sink_chunks: 1\n"
)


@pytest.mark.parametrize(
    ("platform", "profile", "named", "fraction"),
    [
        ("cuda", "sm90_sp2", False, 0.6),
        ("cuda", "sm90_sp4", True, 0.6),
        ("rocm", "bf16_sp2", False, 0.6),
        ("npu", "a2_sp4", False, 0.1),
    ],
    ids=["sm90-auto", "sm90-named", "rocm-auto", "a2-auto"],
)
def test_selected_profile_keeps_inherited_action_root_and_nested_keys(
    tmp_path, monkeypatch, platform, profile, named, fraction
):
    from vllm_omni.config import lingbot_world
    from vllm_omni.platforms import current_omni_platform

    degree = int(profile[-1])
    monkeypatch.setattr(lingbot_world, "_compatible_cuda_count", lambda: degree)
    monkeypatch.setattr(current_omni_platform, "get_device_count", lambda: degree)
    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu=SimpleNamespace(get_device_name=lambda device: "Ascend910B3"))
    )
    deploy = _overlay(tmp_path, _STAGE_ACTION_ROOT)
    cli = {"stage_0_lingbot_profile": profile} if named else {}
    (stage,) = _apply_platform_overrides(deploy, platform, cli_overrides=cli).stages
    model = stage.engine_extras["model_config"]
    assert stage.engine_extras["parallel_config"]["sequence_parallel_size"] == degree
    assert model["lingbot_action_root"] == "/actions"
    assert model["ar_diffusion_kv_config"]["sink_chunks"] == 1
    assert model["ar_diffusion_kv_config"]["gpu_memory_fraction"] == fraction
    assert (model["ar_diffusion_height"], model["ar_diffusion_width"]) == (480, 832)
    assert model.get("lingbot_sp_fast_path", False) is (platform == "cuda")
    assert (stage.diffusion_offload_config is not None) is (platform == "npu")
    (profile_stage,) = deploy.platforms[platform]["lingbot_profiles"][profile]["stages"]
    assert "lingbot_action_root" not in profile_stage["model_config"]


def test_user_platform_model_config_still_replaces_the_stage_value(tmp_path):
    body = _STAGE_ACTION_ROOT + _CUDA_MODEL + "          ar_diffusion_height: 464\n"
    (stage,) = _apply_platform_overrides(_overlay(tmp_path, body), "cuda").stages
    assert stage.engine_extras["model_config"] == {"ar_diffusion_height": 464}


def test_fast_path_rejection_leaves_other_automatic_profiles(tmp_path, monkeypatch):
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "get_device_count", lambda: 2)
    reuse = "    model_config:\n      lingbot_reuse_last_step_kv: true\n"
    body = _STAGE_LORA + "    enable_cpu_offload: true\n" + reuse + _PIPELINE_TRANSFER
    (stage,) = _apply_platform_overrides(_overlay(tmp_path, body), "rocm").stages
    assert stage.devices == "0,1"
    assert stage.enable_cpu_offload is True
    assert stage.engine_extras["model_config"]["lingbot_reuse_last_step_kv"] is True
    assert stage.lora_path == "/adapters/a"
    assert stage.engine_extras["parallel_config"]["sequence_parallel_size"] == 2


def test_one_cuda_device_skips_nvml_probe(deploy, monkeypatch):
    from vllm_omni.config import lingbot_world

    def unexpected():
        pytest.fail("Single device must not load NVML.")

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-fake")
    monkeypatch.setattr(lingbot_world, "_nvml_cuda_platform", unexpected)
    (stage,) = _apply_platform_overrides(deploy, "cuda").stages
    assert stage.devices == "0"


@pytest.mark.parametrize(
    "cli",
    [
        {"stage_0_lingbot_profile": "single"},
        {"stage_0_devices": "0"},
        {"stage_0_parallel_config": {"sequence_parallel_size": 1}},
        {"tensor_parallel_size": 1},
    ],
)
def test_explicit_single_or_topology_skips_auto(deploy, monkeypatch, cli):
    from vllm_omni.config import lingbot_world

    def unexpected():
        pytest.fail("Explicit topology must not probe CUDA.")

    monkeypatch.setattr(lingbot_world, "_compatible_cuda_count", unexpected)
    (stage,) = _apply_platform_overrides(deploy, "cuda", cli_overrides=dict(cli)).stages
    assert stage.devices == "0"
    assert stage.enforce_eager is True


@pytest.mark.parametrize("profile", ["typo", "a2_sp4", 4, None])
def test_rejects_invalid_or_foreign_profile(deploy, profile):
    with pytest.raises(ValueError, match="Invalid LingBot profile"):
        _apply_platform_overrides(deploy, "cuda", cli_overrides={"stage_0_lingbot_profile": profile})


def test_explicit_profile_resolves_without_hardware(deploy):
    cli = {"stage_0_lingbot_profile": "sm90_sp4"}
    (stage,) = _apply_platform_overrides(deploy, "cpu", cli_overrides=cli).stages
    assert stage.devices == "0,1,2,3"
    assert not cli


def test_legacy_lingbot_profile_is_consumed(monkeypatch):
    from vllm_omni.config.config_factory import StageConfigFactory
    from vllm_omni.model_executor.models.lingbot_world.pipeline import LINGBOT_WORLD_PIPELINE
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
    stages, _ = StageConfigFactory._create_legacy_from_registry(
        LINGBOT_WORLD_PIPELINE,
        {"stage_0_lingbot_profile": "sm90_sp4"},
        deploy_config_path=get_deploy_config_path(_DEPLOY),
    )
    (stage,) = stages
    resolved = stage.to_omegaconf()
    assert resolved.runtime.devices == "0,1,2,3"
    assert resolved.engine_args.parallel_config.sequence_parallel_size == 4
    assert resolved.engine_args.model_config.lingbot_sp_fast_path is True
    assert "lingbot_profile" not in resolved.engine_args


@pytest.mark.parametrize("structured", [False, True], ids=["legacy", "structured"])
def test_parallel_strategy_disables_automatic_lingbot_profile(deploy, monkeypatch, structured):
    from vllm_omni.config import lingbot_world
    from vllm_omni.config.config_factory import StageConfigFactory
    from vllm_omni.config.omni_config import VllmOmniConfig
    from vllm_omni.model_executor.models.lingbot_world.pipeline import LINGBOT_WORLD_PIPELINE
    from vllm_omni.platforms import current_omni_platform

    def unexpected():
        pytest.fail("A strategy must override automatic profile selection.")

    monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
    monkeypatch.setattr(lingbot_world, "_compatible_cuda_count", unexpected)
    strategy_specs: dict[str, list[str]] = {"diffusion": []}
    if structured:
        config = VllmOmniConfig.from_pipeline_config(
            LINGBOT_WORLD_PIPELINE, user_deploy_config=deploy, strategy_specs=strategy_specs
        )
        assert config.stage_by_id(0).runtime_config.devices == "0"
    else:
        stages, _ = StageConfigFactory._create_legacy_from_registry(
            LINGBOT_WORLD_PIPELINE, {}, user_deploy_config=deploy, strategy_specs=strategy_specs
        )
        (stage,) = stages
        assert stage.yaml_runtime["devices"] == "0"


def test_disabling_auto_preserves_explicit_profile(deploy):
    cli = {"stage_0_lingbot_profile": "sm90_sp4"}
    (stage,) = _apply_platform_overrides(deploy, "cuda", cli_overrides=cli, allow_auto_lingbot_profile=False).stages
    assert stage.devices == "0,1,2,3"
    assert not cli
