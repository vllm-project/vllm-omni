# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pika H3 Flex serving on CPU without a checkpoint.

Covers the manifest and weight checks, the startup and request contracts, reference sizing, the release noise,
the re-noise sampler and grid-sigma x0, in request and step execution.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save_file

from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.models.minimax_h3 import lora as lora_module
from vllm_omni.diffusion.models.minimax_h3 import pika as pika_module
from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as pipeline_module
from vllm_omni.diffusion.models.minimax_h3.denoise_loop import minimax_h3_denoise_loop
from vllm_omni.diffusion.models.minimax_h3.lora import load_pika_h3_lora
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTArchConfig
from vllm_omni.diffusion.models.minimax_h3.pika import (
    PIKA_BASE_REVISION,
    PIKA_KNOTS,
    PikaNoise,
    PikaSpec,
    describe_pika_sigmas,
    mismatched_base_revision,
    pika_reference_short_edge,
    pika_sigmas,
    pika_tier,
    read_pika_spec,
    read_startup_pika_spec,
)
from vllm_omni.diffusion.models.minimax_h3.scheduling_minimax_h3_euler_ancestral import minimax_h3_rf_v_to_x0
from vllm_omni.diffusion.models.minimax_h3.time_request import minimax_h3_time_shift_sigmas
from vllm_omni.diffusion.registry import get_diffusion_pre_process_func
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.sampler import (
    RENOISE_SAMPLER,
    RenoiseNoiseSource,
    SamplingState,
    renoise_step,
    resolve_sampler_name,
    sampler_object,
)
from vllm_omni.diffusion.sched.step_scheduler import StepScheduler
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.diffusion.worker.utils import StepRequestState
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.lora.request import LoRARequest

from .test_minimax_h3_lora import _TINY_ADALN_TARGET_DIMS, _TINY_TARGET_DIMS, _write_tiny_turbo
from .test_minimax_h3_step_execution import _make_branch, _make_state, _SegmentMeanModel, _step_pipeline

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.fixture(autouse=True)
def _no_pinned_lora_factors_without_cuda(monkeypatch):
    if not torch.cuda.is_available():
        monkeypatch.setattr("vllm.lora.lora_model.PIN_MEMORY", False)


_PIKA_VIDEO = [1.0, 0.97297299, 0.92307693, 0.80000001, 0.57142860, 0.33333334, 0.0]
_PIKA_AUDIO = [1.0, 0.89999998, 0.75, 0.5, 0.25, 0.11111111, 0.0]


def _manifest(task="ref2va", digest="0" * 64):
    return {
        "format_version": 1,
        "model": "pika-flex",
        "task": task,
        "release_id": f"pika-flex-{task}-v1",
        "rank": 128,
        "alpha": 128,
        "trunk": "transformer_ref" if task == "ref2va" else "transformer",
        "numerics_policy": "fp32_conditioning_v1" if task == "ref2va" else "bf16_conditioning_v1",
        "sampling": {
            "knots": [1000, 750, 500, 250, 100, 40, 0],
            "video_shift": 12.0,
            "audio_shift": 3.0,
            "method": "renoise",
        },
        "base": {"repo_id": "MiniMaxAI/MiniMax-H3", "revision": "42ed227ee7df40d41602854ae760620d6eb651fe"},
        "target_modules": ["to_q", "to_k", "to_v", "to_out.0", "ff.net.0.proj", "ff.net.2"],
        "sha256": digest,
    }


def _artifact(tmp_path, task="ref2va", **kwargs):
    weights = tmp_path / "adapter.safetensors"
    _write_tiny_turbo(weights, **kwargs)
    manifest = _manifest(task, hashlib.sha256(weights.read_bytes()).hexdigest())
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return weights


def _load(path):
    return load_pika_h3_lora(read_pika_spec(path), lora_request=LoRARequest("pika", 7, str(path)), dtype=torch.bfloat16)


def _spec(task="ref2va"):
    policy = "fp32_conditioning_v1" if task == "ref2va" else "bf16_conditioning_v1"
    return PikaSpec(task, "0" * 64, f"pika-flex-{task}-v1", policy, "/unused/adapter.safetensors")


def test_pika_sigmas_are_float32_contract_values():
    video, audio = pika_sigmas(12.0), pika_sigmas(3.0)
    assert len(video) == len(audio) == 7
    torch.testing.assert_close(torch.tensor(video), torch.tensor(_PIKA_VIDEO), rtol=0, atol=1e-8)
    torch.testing.assert_close(torch.tensor(audio), torch.tensor(_PIKA_AUDIO), rtol=0, atol=1e-8)
    for value in video + audio:
        assert torch.tensor(value, dtype=torch.float32).item() == value
    assert _spec().video_sigmas == video and _spec().audio_sigmas == audio
    assert _spec().base_schedule == tuple(k / 1000 for k in PIKA_KNOTS)
    generic = minimax_h3_time_shift_sigmas(num_steps=6, shift_scale=12.0, base_schedule=_spec().base_schedule)
    assert any(a != b for a, b in zip(generic, video))
    assert describe_pika_sigmas() == (
        "video=1.00000000,0.97297299,0.92307693,0.80000001,0.57142860,0.33333334,0.00000000 "
        "audio=1.00000000,0.89999998,0.75000000,0.50000000,0.25000000,0.11111111,0.00000000"
    )


def test_grid_sigma_x0_differs_from_timestep_round_trip():
    differing = []
    for sigma in pika_sigmas(12.0)[1:-1] + pika_sigmas(3.0)[1:-1]:
        t = torch.tensor(1.0 - sigma, dtype=torch.float32)
        x, v = torch.zeros(1), torch.ones(1)
        grid = x + sigma * v
        assert grid.item() == sigma
        if minimax_h3_rf_v_to_x0(x, v, t).item() != sigma:
            differing.append(sigma)
    assert differing


@pytest.mark.parametrize("task", ["fl2va", "ref2va"])
def test_pika_loads_all_factors_and_preserves_alpha_and_gate_order(tmp_path, monkeypatch, task):
    monkeypatch.setattr(lora_module, "_TURBO_TARGET_DIMS", _TINY_TARGET_DIMS)
    path = _artifact(tmp_path, task)
    model, peft = _load(path)
    spec = read_pika_spec(path)
    assert len(model.loras) == 312
    assert peft.r == peft.lora_alpha == 128
    assert spec.task == task and spec.numerics_policy == _manifest(task)["numerics_policy"]
    assert "token_refiner.blocks.0.attn.to_q" in model.loras
    assert "blocks.49.attn.out_proj" in model.loras
    fc1 = model.get_lora("blocks.0.mlp.fc1")
    assert all(x.dtype == torch.bfloat16 for x in fc1.lora_a + fc1.lora_b)
    assert all(x == 1.0 for x in fc1.scaling)
    torch.testing.assert_close(fc1.lora_b[0], torch.full((2, 128), 2, dtype=torch.bfloat16))
    torch.testing.assert_close(fc1.lora_b[1], torch.ones(2, 128, dtype=torch.bfloat16))
    assert read_pika_spec(tmp_path) == read_pika_spec(path)


@pytest.mark.parametrize(
    "field,value",
    [
        ("format_version", 2),
        ("rank", 64),
        ("alpha", 8),
        ("trunk", "transformer"),
        ("numerics_policy", "bf16_conditioning_v1"),
        ("release_id", "pika-flex-ref2va-v2"),
        ("base", {"repo_id": "MiniMaxAI/MiniMax-H3", "revision": "0" * 40}),
        ("sampling", {"knots": list(PIKA_KNOTS), "video_shift": 12.0, "audio_shift": 3.0, "method": "euler"}),
        ("sampling", {"knots": [1000, 750, 500, 250, 0], "video_shift": 12.0, "audio_shift": 3.0, "method": "renoise"}),
        ("target_modules", ["to_q"]),
        ("sha256", "invalid"),
        ("sha256", "0" * 63),
        ("sha256", "A" * 64),
        ("sha256", "0x" + "0" * 62),
        ("sha256", 64 * ["0"]),
        ("task", "t2va"),
    ],
)
def test_pika_rejects_modified_contract(tmp_path, field, value):
    _artifact(tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    manifest[field] = value
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        read_pika_spec(tmp_path)


def test_pika_rejects_an_unknown_task_with_consistent_fields(tmp_path):
    _artifact(tmp_path)
    (tmp_path / "manifest.json").write_text(json.dumps(_manifest("t2va")))
    with pytest.raises(ValueError, match="Unsupported Pika task: 't2va'"):
        read_pika_spec(tmp_path)


def test_pika_rejects_bad_hash_and_missing_factors(tmp_path, monkeypatch):
    monkeypatch.setattr(lora_module, "_TURBO_TARGET_DIMS", _TINY_TARGET_DIMS)
    path = _artifact(tmp_path, omit_target="transformer_blocks.49.attn.to_q")
    with pytest.raises(ValueError, match="target set"):
        _load(path)
    with pytest.raises(ValueError, match="BF16"):
        load_pika_h3_lora(read_pika_spec(path), lora_request=LoRARequest("p", 7, str(path)), dtype=torch.float32)
    path.write_bytes(path.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        _load(path)


@pytest.mark.parametrize(
    "layout", [{"target_alpha": 128.0}, {"target_alpha": 128.0, "adaln_rank": 16, "adaln_alpha": 16.0}]
)
def test_pika_rejects_per_target_alpha_and_adaln_pairs(tmp_path, monkeypatch, layout):
    monkeypatch.setattr(lora_module, "_TURBO_TARGET_DIMS", _TINY_TARGET_DIMS)
    monkeypatch.setattr(lora_module, "_TURBO_ADALN_TARGET_DIMS", _TINY_ADALN_TARGET_DIMS)
    with pytest.raises(ValueError, match="no per-target alpha or AdaLN pairs"):
        _load(_artifact(tmp_path, **layout))


def test_pika_does_not_claim_unrelated_adapter_or_allow_ambiguous_root(tmp_path):
    save_file({"x": torch.ones(1)}, str(tmp_path / "adapter.safetensors"))
    assert read_pika_spec(tmp_path) is None
    assert read_pika_spec(tmp_path / "adapter.safetensors") is None
    (tmp_path / "manifest.json").write_text(json.dumps({"model": "other"}))
    assert read_pika_spec(tmp_path) is None
    (tmp_path / "manifest.json").write_text("[]")
    assert read_pika_spec(tmp_path) is None
    root = tmp_path / "release"
    (root / "ref2va").mkdir(parents=True)
    (root / "ref2va" / "manifest.json").write_text(json.dumps(_manifest()))
    with pytest.raises(ValueError, match="directory"):
        read_pika_spec(root)
    native = tmp_path / "native"
    (native / "ref2va").mkdir(parents=True)
    save_file({"x": torch.ones(1)}, str(native / "adapter.safetensors"))
    for manifest in (b'{"model": "other"}', b"{not json", b"\xff\xfe"):
        (native / "ref2va" / "manifest.json").write_bytes(manifest)
        assert read_pika_spec(native) is None
    (native / "ref2va" / "manifest.json").write_bytes(b'{"model": "pika-flex", ')
    with pytest.raises(ValueError, match="directory"):
        read_pika_spec(native)


def _sampling(**overrides):
    return OmniDiffusionSamplingParams(**{"num_inference_steps": None, "extra_args": {}, **overrides})


_REJECTED_OVERRIDES = [
    {"num_inference_steps": 7},
    {"num_inference_steps": 50},
    {"extra_args": {"flow_shift": 6}},
    {"extra_args": {"audio_flow_shift": float("nan")}},
    {"extra_args": {"audio_flow_shift": "x"}},
    {"extra_args": {"long_video_mode": "continuation"}},
    {"extra_args": {"continuation_prompts": ["a", "b"]}},
    {"extra_args": {"audio_mode": "lock_source"}},
    {"extra_args": {"audio_mode": "x"}},
    {"extra_args": {"sampler": "res_multistep"}},
    {"extra_args": {"sampler": "renoise"}},
    {"extra_args": {"sampler": "euler"}},
    {"num_outputs_per_prompt": True},
    {"extra_args": {"keep_steps": 2}},
    {"extra_args": {"regenerate": True}},
    {"extra_args": {"reference_resize_mode": "diffusers"}},
    {"extra_args": {"reference_resize_mode": "max"}},
    {"quality": "high"},
    {"lora_request": LoRARequest("other", 3, "/unused")},
    {"num_outputs_per_prompt": 2},
    {"num_outputs_per_prompt": 10},
    {"sigmas": [1.0, 0.5, 0.0]},
    {"timesteps": [1000, 500]},
]


_ADAPTER_TASKS = [("ref2va", "ref2va"), ("fl2va", "t2va")]


@pytest.mark.parametrize(("adapter", "task"), _ADAPTER_TASKS)
@pytest.mark.parametrize("overrides", _REJECTED_OVERRIDES)
def test_pika_request_cannot_silently_change_sampling(overrides, adapter, task):
    with pytest.raises(ValueError):
        _spec(adapter).check_request(_sampling(**overrides), task)


_ACCEPTED_OVERRIDES = [
    {},
    {"extra_args": None},
    {"num_outputs_per_prompt": None},
    {"num_inference_steps": 6},
    {"extra_args": {"flow_shift": "12", "audio_flow_shift": 3}},
    {"quality": "lossless"},
    {"num_outputs_per_prompt": 1},
    {"extra_args": {"long_video": True, "long_video_mode": "full"}},
    {"extra_args": {"continue_from": "clip-123"}},
    {"extra_args": {"continue_from": "clip-123", "continuation_pin": "video"}},
    {"extra_args": {"continue_from": "clip-123", "continue_into": "clip-456"}},
    {"extra_args": {"continue_into": "clip-456"}},
]


@pytest.mark.parametrize(("adapter", "task"), _ADAPTER_TASKS)
@pytest.mark.parametrize("overrides", _ACCEPTED_OVERRIDES)
def test_pika_request_accepts_its_own_contract(overrides, adapter, task):
    _spec(adapter).check_request(_sampling(**overrides), task)


def test_pika_rejects_multiple_outputs_because_adjacent_seeds_share_streams():
    assert pipeline_module._minimax_h3_output_seeds(42, 2) == [42, 43]
    first, second = _noise(42), _noise(43)
    renoise0_video, renoise0_audio = first.draw(0, (torch.zeros(12, 96), torch.zeros(6, 32)))
    initial_video, initial_audio = second.initial_rows()
    assert torch.equal(initial_video, renoise0_video) and torch.equal(initial_audio, renoise0_audio)
    with pytest.raises(ValueError, match="one output per request"):
        _spec().check_request(_sampling(num_outputs_per_prompt=2), "ref2va")
    pipe = object.__new__(pipeline_module.MiniMaxH3Pipeline)
    pipe.od_config = OmniDiffusionConfig()
    pipe._pika_spec = _spec()
    with pytest.raises(OmniClientError, match="one output per request"):
        pipe._validate_pika_request(_sampling(num_outputs_per_prompt=2), "ref2va")


def test_pika_task_rules():
    with pytest.raises(ValueError, match="task"):
        _spec().check_request(_sampling(), "fl2va")
    for task in ("t2va", "fl2va"):
        with pytest.raises(ValueError, match=f"ref2va adapter cannot serve task={task}$"):
            _spec().check_request(_sampling(), task)
    _spec("fl2va").check_request(_sampling(), "t2va")
    with pytest.raises(ValueError, match="fl2va adapter cannot serve task=ref2va$"):
        _spec("fl2va").check_request(_sampling(), "ref2va")
    with pytest.raises(
        ValueError,
        match=r"^Pika H3 Flex fl2va adapter: first/last-frame conditioning \(Pika i2va / l2va / fl2va\) is not ported "
        "to vLLM-Omni yet; send task=t2va without images$",
    ):
        _spec("fl2va").check_request(_sampling(), "fl2va")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("flow_shift", 0),
        ("flow_shift", ""),
        ("flow_shift", None),
        ("audio_flow_shift", 0),
        ("audio_flow_shift", ""),
        ("audio_flow_shift", None),
        ("sampler", ""),
    ],
)
def test_pika_request_refuses_zero_empty_and_null_sampling_values(key, value):
    with pytest.raises(ValueError, match=f"{key}=.*{value!r}$"):
        _spec().check_request(_sampling(extra_args={key: value}), "ref2va")


def test_pika_request_type_error_is_a_400():
    pipe = object.__new__(pipeline_module.MiniMaxH3Pipeline)
    pipe.od_config = OmniDiffusionConfig()
    pipe._pika_spec = _spec()
    with pytest.raises(OmniClientError, match="not 'list'$") as refused:
        pipe._validate_pika_request(_sampling(num_inference_steps=[6]), "ref2va")
    assert refused.value.status_code == 400


def test_pika_sigma_positions_and_pipeline_request_validation():
    pipe = object.__new__(pipeline_module.MiniMaxH3Pipeline)
    pipe.od_config = OmniDiffusionConfig()
    pipe._fasth3 = None
    pipe._pika_spec = _spec()
    positions, steps = pipe._resolve_sigma_positions("ref2va", _sampling(num_inference_steps=50))
    assert steps == 6 and positions == (1.0, 0.75, 0.5, 0.25, 0.1, 0.04, 0.0)
    assert pipe._validate_pika_request(_sampling(), "ref2va") is pipe._pika_spec
    with pytest.raises(OmniClientError):
        pipe._validate_pika_request(_sampling(num_inference_steps=4), "ref2va")
    base = object.__new__(pipeline_module.MiniMaxH3Pipeline)
    base.od_config = OmniDiffusionConfig()
    base._pika_spec = None
    assert base._validate_pika_request(_sampling(num_inference_steps=4), "ref2va") is None


@pytest.mark.parametrize("model_class_name", ["MiniMaxH3ModularPipeline", "MiniMaxH3Pipeline"])
def test_pika_server_sets_the_step_count_before_step_scheduler_admission(tmp_path, model_class_name):
    _artifact(tmp_path)
    config = OmniDiffusionConfig(model_class_name=model_class_name, lora_path=str(tmp_path), step_execution=True)
    pre_process = get_diffusion_pre_process_func(config)
    scheduler = StepScheduler()
    scheduler.initialize(config)
    for request_id, steps in (("omitted", None), ("six", 6), ("four", 4)):
        request = OmniDiffusionRequest(
            prompt="prompt", sampling_params=_sampling(num_inference_steps=steps), request_id=request_id
        )
        scheduler.add_request(pre_process(request))
    totals = {request_id: progress.total_steps for request_id, progress in scheduler._request_progress.items()}
    assert totals == {"omitted": 6, "six": 6, "four": 4}
    other = tmp_path / "other"
    other.mkdir()
    save_file({"x": torch.ones(1)}, str(other / "adapter.safetensors"))
    for lora_path in (None, str(other)):
        base = OmniDiffusionConfig(model_class_name=model_class_name, lora_path=lora_path, step_execution=True)
        assert get_diffusion_pre_process_func(base) is None


@pytest.mark.parametrize(
    ("height", "width", "short_edge"),
    [(768, 1344, 2048), (1344, 768, 2048), (640, 1536, 2048), (544, 960, 1024), (480, 832, 1024), (832, 480, 1024)],
)
def test_pika_reference_short_edge_follows_the_release_tiers(height, width, short_edge):
    assert pika_reference_short_edge(height, width) == short_edge


@pytest.mark.parametrize(
    ("height", "width", "tier"),
    [
        (416, 960, (480, 832 * 480)),
        (544, 960, (544, 960 * 544)),
        (672, 1536, (768, 1344 * 768)),
        (1088, 1920, (1088, 1920 * 1088)),
        (1440, 2560, (1440, 2560 * 1440)),
        (2176, 3840, (2176, 3840 * 2176)),
        (2304, 4096, (2176, 3840 * 2176)),
    ],
)
def test_pika_tier_is_the_smallest_release_tier_covering_the_canvas(height, width, tier):
    assert pika_tier(height, width) == tier


def _local_pipe(pika=True, adapter="ref2va"):
    pipe = object.__new__(pipeline_module.MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipe)
    pipe.device = torch.device("cpu")
    pipe._fasth3 = None
    pipe.partition = adapter
    pipe.supported_tasks = ("ref2va",) if adapter == "ref2va" else ("t2va", "fl2va")
    pipe.od_config = OmniDiffusionConfig()
    pipe._pika_spec = _spec(adapter) if pika else None
    return pipe


@pytest.mark.parametrize(
    ("pika", "height", "width", "image", "expected"),
    [
        (True, 768, 1344, (544, 544), (2048, 2048)),
        (True, 480, 832, (544, 544), (1024, 1024)),
        (True, 768, 1344, (1000, 600), (3424, 2048)),
        (True, 768, 1344, (4096, 2304), (3648, 2048)),
        (False, 768, 1344, (544, 544), (544, 544)),
    ],
)
def test_pika_sizes_image_references_by_the_release_rule(monkeypatch, pika, height, width, image, expected):
    from PIL import Image

    pipe = _local_pipe(pika)
    prepared = []
    prepare = pipeline_module.prepare_encoder_inputs

    def capture(*args, **kwargs):
        prepared.append(prepare(*args, **kwargs))
        raise RuntimeError("prepared")

    monkeypatch.setattr(pipeline_module, "prepare_encoder_inputs", capture)
    prompt = {"prompt": "reference", "multi_modal_data": {"image": Image.new("RGB", image)}}
    sampling = _sampling(height=height, width=width, extra_args={"task": "ref2va"})
    with pytest.raises(RuntimeError, match="prepared"):
        pipe._prepare_local_conditioning(prompt, sampling, request_context={})
    assert prepared[0].images[0].size == expected
    assert prepared[0].media.images[0].shape == (expected[1], expected[0], 3)


def test_pika_refuses_an_invalid_request_before_encoding(monkeypatch):
    encoded = []
    monkeypatch.setattr(pipeline_module, "prepare_encoder_inputs", lambda *args, **kwargs: encoded.append(args))
    sampling = _sampling(num_inference_steps=4, extra_args={"task": "ref2va"})
    with pytest.raises(OmniClientError, match="num_inference_steps=6"):
        _local_pipe()._prepare_local_conditioning({"prompt": "reference"}, sampling, request_context={})
    assert not encoded


@pytest.mark.parametrize("extra", [{}, {"task": "fl2va"}])
def test_pika_fl2va_refuses_image_keyframes_before_encoding(monkeypatch, extra):
    from PIL import Image

    encoded = []
    monkeypatch.setattr(pipeline_module, "prepare_encoder_inputs", lambda *args, **kwargs: encoded.append(args))
    pipe = _local_pipe(adapter="fl2va")
    prompt = {"prompt": "keyframe", "multi_modal_data": {"image": Image.new("RGB", (256, 256))}}
    with pytest.raises(OmniClientError, match="first/last-frame conditioning"):
        pipe._prepare_local_conditioning(prompt, _sampling(extra_args=extra), request_context={})
    assert not encoded


@pytest.mark.parametrize("extra", [{}, {"task": "t2va"}])
def test_pika_fl2va_reaches_encoding_with_a_plain_t2va_request(monkeypatch, extra):
    prepared = []
    prepare = pipeline_module.prepare_encoder_inputs

    def capture(*args, **kwargs):
        prepared.append(prepare(*args, **kwargs))
        raise RuntimeError("prepared")

    monkeypatch.setattr(pipeline_module, "prepare_encoder_inputs", capture)
    sampling = _sampling(extra_args={"aspect_ratio": "16:9", **extra})
    with pytest.raises(RuntimeError, match="prepared"):
        _local_pipe(adapter="fl2va")._prepare_local_conditioning({"prompt": "scene"}, sampling, request_context={})
    assert prepared[0].media.task == "t2va"


@pytest.mark.parametrize(("adapter", "task"), _ADAPTER_TASKS)
@pytest.mark.parametrize("key", ["continue_from", "continue_into"])
def test_pika_latent_continuation_reaches_encoding(monkeypatch, key, adapter, task):
    def encode(*args, **kwargs):
        raise RuntimeError("encoding")

    monkeypatch.setattr(pipeline_module, "prepare_encoder_inputs", encode)
    sampling = _sampling(extra_args={"task": task, key: "video_gen_source"})
    with pytest.raises(RuntimeError, match="encoding"):
        _local_pipe(adapter=adapter)._prepare_local_conditioning({"prompt": "reference"}, sampling, request_context={})


_PLAIN_ONLY_MATCH = "plain {label} requests and continue_from/continue_into chains only"
_PLAIN_ONLY = [
    ({pipeline_module.MINIMAX_H3_TIMELINE_GUIDES_KEY: [{"frame_index": 0}]}, {}, _PLAIN_ONLY_MATCH),
    ({"source_video": "clip.mp4", "video_noise_mask": 0.0}, {}, _PLAIN_ONLY_MATCH),
    ({"source_audio": "clip.wav", "audio_noise_mask": 0.0}, {}, _PLAIN_ONLY_MATCH),
    ({"source_video": "clip.mp4", "video_noise_mask": 1.0}, {}, _PLAIN_ONLY_MATCH),
    ({"source_audio": "clip.wav", "audio_noise_mask": 1.0}, {}, _PLAIN_ONLY_MATCH),
    ({}, {"canny": {}}, _PLAIN_ONLY_MATCH),
    ({}, {"latent_refine": 0.4}, "latent_refine is unsupported"),
]
_PLAIN_ONLY_IDS = [
    "timeline_guides",
    "video_latent_edit",
    "audio_latent_edit",
    "video_latent_edit_all_ones",
    "audio_latent_edit_all_ones",
    "control",
    "latent_refine",
]


@pytest.mark.parametrize(("adapter", "task", "label"), [("ref2va", "ref2va", "Ref2VA"), ("fl2va", "t2va", "T2VA")])
@pytest.mark.parametrize(("media", "extra", "match"), _PLAIN_ONLY, ids=_PLAIN_ONLY_IDS)
def test_pika_refuses_guides_control_edits_and_refine_before_encoding(
    monkeypatch, media, extra, match, adapter, task, label
):
    encoded = []
    monkeypatch.setattr(pipeline_module, "prepare_encoder_inputs", lambda *args, **kwargs: encoded.append(args))
    pipe = _local_pipe(adapter=adapter)
    pipe.load_vae_encoder = True
    prompt = {"prompt": "reference", "multi_modal_data": media}
    with pytest.raises(OmniClientError, match=match.format(label=label)):
        pipe._prepare_local_conditioning(prompt, _sampling(extra_args={"task": task, **extra}), request_context={})
    assert not encoded


@pytest.mark.parametrize("value", [False, None, {"strength": None}])
def test_pika_accepts_a_latent_refine_opt_out(monkeypatch, value):
    def encode(*args, **kwargs):
        raise RuntimeError("encoding")

    monkeypatch.setattr(pipeline_module, "prepare_encoder_inputs", encode)
    sampling = _sampling(extra_args={"task": "ref2va", "latent_refine": value})
    with pytest.raises(RuntimeError, match="encoding"):
        _local_pipe()._prepare_local_conditioning({"prompt": "reference"}, sampling, request_context={})


@pytest.mark.parametrize(("media", "extra"), [case[:2] for case in _PLAIN_ONLY], ids=_PLAIN_ONLY_IDS)
def test_a_server_without_pika_reaches_encoding_with_those_requests(monkeypatch, media, extra):
    def encode(*args, **kwargs):
        raise RuntimeError("encoding")

    monkeypatch.setattr(pipeline_module, "prepare_encoder_inputs", encode)
    pipe = _local_pipe(pika=False)
    pipe.load_vae_encoder = True
    prompt = {"prompt": "reference", "multi_modal_data": media}
    with pytest.raises(RuntimeError, match="encoding"):
        pipe._prepare_local_conditioning(prompt, _sampling(extra_args={"task": "ref2va", **extra}), request_context={})


@pytest.mark.parametrize(
    ("height", "width", "video", "expected"),
    [
        (480, 832, (1344, 768), (832, 480)),
        (832, 480, (768, 1344), (480, 832)),
        (544, 960, (1920, 1080), (960, 544)),
        (768, 1344, (1344, 768), (1344, 768)),
        (768, 1344, (640, 360), (1344, 768)),
        (480, 832, (1920, 1080), (832, 480)),
        (832, 480, (1080, 1920), (480, 832)),
        (544, 960, (2560, 1080), (1120, 480)),
    ],
)
def test_pika_sizes_video_references_by_the_canvas_tier(height, width, video, expected):
    from vllm_omni.model_executor.models.minimax_h3.reference_video import _reference_video_shape

    assert _reference_video_shape(*video, pika_tier(height, width)) == expected


@pytest.mark.parametrize(("pika", "tier"), [(True, (480, 832 * 480)), (False, None)])
def test_pika_passes_the_canvas_tier_to_reference_videos(monkeypatch, pika, tier):
    from vllm_omni.model_executor.models.minimax_h3 import encoder_processing

    pipe = object.__new__(pipeline_module.MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipe)
    pipe.device = torch.device("cpu")
    pipe._fasth3 = None
    pipe.supported_tasks = ("ref2va",)
    pipe.od_config = OmniDiffusionConfig()
    pipe._pika_spec = _spec() if pika else None
    tiers = []

    def capture(values, **kwargs):
        tiers.append(kwargs["tier"])
        raise RuntimeError("prepared")

    monkeypatch.setattr(encoder_processing, "prepare_reference_videos", capture)
    prompt = {"prompt": "reference", "multi_modal_data": {"video": "reference.mp4"}}
    sampling = _sampling(height=480, width=832, extra_args={"task": "ref2va"})
    with pytest.raises(RuntimeError, match="prepared"):
        pipe._prepare_local_conditioning(prompt, sampling, request_context={})
    assert tiers == [tier]


def test_pika_long_video_needs_an_explicit_full_mode():
    spec = _spec()
    with pytest.raises(ValueError, match="long_video_mode=full"):
        spec.check_request(_sampling(extra_args={"long_video": True}), "ref2va")
    with pytest.raises(ValueError, match="one window per request"):
        spec.check_request(_sampling(extra_args={"long_video": True, "long_video_mode": "continuation"}), "ref2va")
    spec.check_request(_sampling(extra_args={"long_video": True, "long_video_mode": "full"}), "ref2va")


def test_pika_t2va_long_video_is_one_full_window():
    spec = _spec("fl2va")
    spec.check_request(_sampling(extra_args={"long_video": True}), "t2va")
    spec.check_request(_sampling(extra_args={"long_video": True, "long_video_mode": "full"}), "t2va")
    with pytest.raises(ValueError):
        spec.check_request(_sampling(extra_args={"long_video": True, "long_video_mode": "continuation"}), "t2va")


def _startup_pipe(partition="ref2va", base_schedule=None):
    pipe = object.__new__(pipeline_module.MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipe)
    pipe.partition = partition
    pipe.load_vae_encoder = True
    pipe.load_text_encoder = True
    pipe._base_schedule_by_partition = {partition: base_schedule}
    return pipe


def test_pika_startup_mode_is_claimed_only_by_a_pika_lora_path(tmp_path):
    _artifact(tmp_path)
    previous = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    try:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = True, False
        pipe = _startup_pipe()
        spec = pipe._resolve_startup_pika(OmniDiffusionConfig(lora_path=str(tmp_path), lora_scale=1.0), modular=False)
        assert spec is not None and spec.task == "ref2va"
        assert pipe.diffusion_lora_fixed_adapter is True
        assert (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32) == (False, True)
        base = _startup_pipe()
        assert base._resolve_startup_pika(OmniDiffusionConfig(lora_path=None), modular=False) is None
        refine_default = {"latent_refine": 0.4}
        assert (
            base._resolve_startup_pika(
                OmniDiffusionConfig(lora_path=None, additional_config=refine_default), modular=False
            )
            is None
        )
        assert not hasattr(base, "diffusion_lora_fixed_adapter") or base.diffusion_lora_fixed_adapter is not True
        other = tmp_path / "other"
        other.mkdir()
        save_file({"x": torch.ones(1)}, str(other / "adapter.safetensors"))
        assert base._resolve_startup_pika(OmniDiffusionConfig(lora_path=str(other)), modular=False) is None
        assert (
            base._resolve_startup_pika(
                OmniDiffusionConfig(lora_path=str(other), additional_config=refine_default), modular=False
            )
            is None
        )
        with pytest.raises(ValueError, match="task-type"):
            _startup_pipe("fl2va")._resolve_startup_pika(OmniDiffusionConfig(lora_path=str(tmp_path)), modular=False)
        with pytest.raises(ValueError, match="scale"):
            _startup_pipe()._resolve_startup_pika(
                OmniDiffusionConfig(lora_path=str(tmp_path), lora_scale=0.5), modular=False
            )
        with pytest.raises(ValueError, match="scale"):
            _startup_pipe()._resolve_startup_pika(
                OmniDiffusionConfig(lora_path=str(tmp_path), lora_scale=[1.0, 1.0]), modular=False
            )
        with pytest.raises(ValueError, match="remove latent_refine"):
            _startup_pipe()._resolve_startup_pika(
                OmniDiffusionConfig(lora_path=str(tmp_path), lora_scale=1.0, additional_config={"latent_refine": 0.4}),
                modular=False,
            )
        for opt_out in (False, {"strength": None}):
            config = OmniDiffusionConfig(lora_path=str(tmp_path), additional_config={"latent_refine": opt_out})
            assert _startup_pipe()._resolve_startup_pika(config, modular=False) is not None
        assert (
            _startup_pipe()._resolve_startup_pika(
                OmniDiffusionConfig(lora_path=str(tmp_path), lora_scale=[1.0]), modular=False
            )
            is not None
        )
        with pytest.raises(ValueError, match="dynamic"):
            _startup_pipe()._resolve_startup_pika(
                OmniDiffusionConfig(lora_path=str(tmp_path), lora_application="merged"), modular=False
            )
        with pytest.raises(ValueError, match="lora_backend=peft"):
            _startup_pipe()._resolve_startup_pika(
                OmniDiffusionConfig(lora_path=str(tmp_path), lora_backend="distill"), modular=False
            )
        with pytest.raises(ValueError, match="original"):
            _startup_pipe()._resolve_startup_pika(OmniDiffusionConfig(lora_path=str(tmp_path)), modular=True)
        fasth3 = _startup_pipe()
        fasth3._fasth3_checkpoint = object()
        with pytest.raises(ValueError, match="original"):
            fasth3._resolve_startup_pika(OmniDiffusionConfig(lora_path=str(tmp_path)), modular=False)
        with pytest.raises(ValueError, match="original"):
            _startup_pipe(base_schedule=(1.0, 0.5, 0.0))._resolve_startup_pika(
                OmniDiffusionConfig(lora_path=str(tmp_path)), modular=False
            )
        for backend in ("cache_dit", "tea_cache"):
            with pytest.raises(ValueError, match="cache-backend none"):
                _startup_pipe()._resolve_startup_pika(
                    OmniDiffusionConfig(lora_path=str(tmp_path), cache_backend=backend), modular=False
                )
        for unset in ({"cache_backend": "none"}, {"cache_backend": None}, {"lora_backend": None}):
            assert (
                _startup_pipe()._resolve_startup_pika(
                    OmniDiffusionConfig(lora_path=str(tmp_path), **unset), modular=False
                )
                is not None
            )
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous


@pytest.mark.parametrize("task", ["ref2va", "fl2va"])
@pytest.mark.parametrize(
    ("value", "error"),
    [
        (None, None),
        ("0", None),
        ("1", "^Pika H3 Flex does not support the VAE encoder fast path; unset VLLM_OMNI_H3_VAE_ENCODER_FASTPATH$"),
        ("true", "^Pika H3 Flex does not support the VAE encoder fast path; unset VLLM_OMNI_H3_VAE_ENCODER_FASTPATH$"),
        ("on", "^Pika H3 Flex does not support the VAE encoder fast path; unset VLLM_OMNI_H3_VAE_ENCODER_FASTPATH$"),
        ("yes", "must be 0/1/false/true/off/on"),
    ],
)
def test_pika_refuses_the_vae_encoder_fast_path(tmp_path, monkeypatch, _restore_tf32, task, value, error):
    _artifact(tmp_path, task)
    if value is None:
        monkeypatch.delenv("VLLM_OMNI_H3_VAE_ENCODER_FASTPATH", raising=False)
    else:
        monkeypatch.setenv("VLLM_OMNI_H3_VAE_ENCODER_FASTPATH", value)
    if value in ("1", "true", "on"):
        other = tmp_path / "other"
        other.mkdir()
        save_file({"x": torch.ones(1)}, str(other / "adapter.safetensors"))
        for lora_path in (None, str(other)):
            pipe = _startup_pipe()
            assert pipe._resolve_startup_pika(OmniDiffusionConfig(lora_path=lora_path), modular=False) is None
    config = OmniDiffusionConfig(lora_path=str(tmp_path))
    if error is None:
        assert _startup_pipe(task)._resolve_startup_pika(config, modular=False).task == task
    else:
        with pytest.raises(ValueError, match=error):
            _startup_pipe(task)._resolve_startup_pika(config, modular=False)


def test_pika_must_be_the_only_startup_lora_path(tmp_path):
    pika, other = tmp_path / "pika", tmp_path / "other"
    pika.mkdir()
    other.mkdir()
    _artifact(pika)
    save_file({"x": torch.ones(1)}, str(other / "adapter.safetensors"))
    for paths in ((pika, other), (other, pika)):
        with pytest.raises(ValueError, match="must be the only --lora-path adapter"):
            read_startup_pika_spec([str(path) for path in paths])
    assert read_startup_pika_spec([str(other), str(other / "adapter.safetensors")]) is None
    assert read_startup_pika_spec([str(pika)]) == read_pika_spec(pika)
    assert read_startup_pika_spec([]) is None


@pytest.mark.parametrize(
    ("task", "other"),
    [("ref2va", "fl2va"), ("ref2va", "combined"), ("fl2va", "ref2va"), ("fl2va", "combined")],
)
def test_pika_adapter_needs_its_own_partition_and_local_encoders(tmp_path, _restore_tf32, task, other):
    _artifact(tmp_path, task)
    config = OmniDiffusionConfig(lora_path=str(tmp_path))
    for stage in ("load_vae_encoder", "load_text_encoder"):
        split = _startup_pipe(task)
        setattr(split, stage, False)
        with pytest.raises(
            ValueError,
            match=r"^Pika H3 Flex runs its encoders in the diffusion stage under its numerics policy; a "
            r"separate encoder stage \(text_encoder=false or vae_encoder=false\) is not supported$",
        ):
            split._resolve_startup_pika(config, modular=False)
    with pytest.raises(ValueError, match=f"^Pika H3 Flex {task} requires --task-type {task}, got partition '{other}'$"):
        _startup_pipe(other)._resolve_startup_pika(config, modular=False)
    pipe = _startup_pipe(task)
    assert pipe._resolve_startup_pika(config, modular=False) == read_pika_spec(tmp_path)
    assert pipe.diffusion_lora_fixed_adapter is True


@pytest.mark.parametrize(
    "revision,model,mismatch",
    [
        (None, None, None),
        (None, "/models/MiniMax-H3", None),
        ("main", None, None),
        (PIKA_BASE_REVISION, None, None),
        (PIKA_BASE_REVISION[:8], None, None),
        (PIKA_BASE_REVISION[:8].upper(), None, None),
        ("0919fb68", None, "0919fb68"),
        ("0919fb6", None, "0919fb6"),
        ("0919fb", None, None),
        ("release", None, None),
        ("0x0919fb68", None, None),
        ("a" * 41, None, None),
        (None, f"/hub/models--MiniMaxAI--MiniMax-H3/snapshots/{PIKA_BASE_REVISION}", None),
        (None, "/hub/models--MiniMaxAI--MiniMax-H3/snapshots/" + "a" * 40, "a" * 40),
        ("main", "/hub/models--MiniMaxAI--MiniMax-H3/snapshots/" + "a" * 40, "a" * 40),
        ("v1", f"/hub/models--MiniMaxAI--MiniMax-H3/snapshots/{PIKA_BASE_REVISION}", None),
        (None, "/hub/models--MiniMaxAI--MiniMax-H3/snapshots", None),
        ("0919fb68", "/mnt/snapshots/MiniMax-H3", "0919fb68"),
        (None, f"/hub/models--MiniMaxAI--MiniMax-H3/snapshots/{'a' * 40}/Ref2VA", None),
    ],
)
def test_pika_base_revision_mismatch_is_detected(revision, model, mismatch):
    assert mismatched_base_revision(revision, model) == mismatch


@pytest.mark.parametrize(("revision", "warned"), [("0919fb68", True), ("0919fb", False), (PIKA_BASE_REVISION, False)])
def test_pika_server_warns_when_it_loads_another_base_revision(tmp_path, monkeypatch, _restore_tf32, revision, warned):
    _artifact(tmp_path)
    warnings = []
    monkeypatch.setattr(pipeline_module.logger, "warning", lambda message, *args: warnings.append(message % args))
    config = OmniDiffusionConfig(lora_path=str(tmp_path), revision=revision)
    assert _startup_pipe()._resolve_startup_pika(config, modular=False) is not None
    expected = (
        f"Pika H3 Flex pika-flex-ref2va-v1 was released for MiniMaxAI/MiniMax-H3@{PIKA_BASE_REVISION}; "
        f"this server loads revision {revision}"
    )
    assert warnings == ([expected] if warned else [])


@pytest.mark.parametrize("revision", [None, "main"])
def test_pika_server_warns_for_the_hub_snapshot_it_loads(tmp_path, monkeypatch, _restore_tf32, revision):
    _artifact(tmp_path)
    warnings = []
    monkeypatch.setattr(pipeline_module.logger, "warning", lambda message, *args: warnings.append(message % args))
    config = OmniDiffusionConfig(lora_path=str(tmp_path), revision=revision)
    served = "0919fb68" + "0" * 32
    snapshots = Path("/hub/models--MiniMaxAI--MiniMax-H3/snapshots")
    assert _startup_pipe()._resolve_startup_pika(config, modular=False, model_root=snapshots / served) is not None
    assert len(warnings) == 1 and warnings[0].endswith(f"this server loads revision {served}")
    warnings.clear()
    assert (
        _startup_pipe()._resolve_startup_pika(config, modular=False, model_root=snapshots / PIKA_BASE_REVISION)
        is not None
    )
    assert warnings == []


@pytest.mark.parametrize(("task", "policy"), [("ref2va", "fp32_conditioning_v1"), ("fl2va", "bf16_conditioning_v1")])
def test_pika_logs_its_release_contract_at_startup_load_and_bind(tmp_path, monkeypatch, _restore_tf32, task, policy):
    monkeypatch.setattr(lora_module, "_TURBO_TARGET_DIMS", _TINY_TARGET_DIMS)
    path = _artifact(tmp_path, task)
    logged = []
    for module in (pipeline_module, lora_module):
        monkeypatch.setattr(module.logger, "info", lambda message, *args: logged.append(message % args))
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = True, False
    pipe = _startup_pipe(task)
    pipe._turbo_lora_specs, pipe._native_lora_specs = {}, {}
    pipe._pika_spec = pipe._resolve_startup_pika(OmniDiffusionConfig(lora_path=str(tmp_path)), modular=False)
    request = LoRARequest("pika", 7, str(tmp_path))
    model, _ = pipe._load_diffusion_lora_adapter(lora_request=request, lora_path=str(tmp_path), dtype=torch.bfloat16)
    pipe._validate_diffusion_lora_binding(lora_model=model, bound_lora_names=frozenset(model.loras))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert logged == [
        f"Pika H3 Flex server mode: pika-flex-{task}-v1 {path} ({policy}, pika-flex-noise-v1), "
        f"6 re-noising steps, sigmas {describe_pika_sigmas()}, TF32 matmul/cudnn (True, False) -> (False, True)",
        f"Pika H3 Flex {task} adapter {path} (sha256 {digest[:12]} verified): 624 tensors -> 312 modules, "
        "rank=alpha=128 (scale 1.0), BF16 dynamic LoRA",
        "Pika H3 Flex LoRA bound 312/312 modules (dynamic, scale 1.0)",
    ]


def test_an_unparsable_pika_manifest_is_an_error_and_an_unreadable_or_unrelated_one_is_not(tmp_path, monkeypatch):
    _artifact(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest = manifest_path.read_text()
    manifest_path.write_text(manifest[:-40])
    with pytest.raises(ValueError, match="Unreadable Pika manifest"):
        read_pika_spec(tmp_path)
    for text in ("{not json", '{"base": "pika-flex-ref2va-v1", "rank":'):
        manifest_path.write_text(text)
        assert read_pika_spec(tmp_path) is None
    manifest_path.write_text(manifest)

    def unreadable(self):
        raise PermissionError(13, "Permission denied", str(self))

    monkeypatch.setattr(type(manifest_path), "read_bytes", unreadable)
    warnings = []
    monkeypatch.setattr(pika_module.logger, "warning", lambda message, *args: warnings.append(message % args))
    assert read_pika_spec(tmp_path) is None
    assert warnings == [
        f"Cannot read {manifest_path} ([Errno 13] Permission denied: '{manifest_path}'); "
        f"{tmp_path} loads as a plain LoRA, not as Pika H3 Flex"
    ]

    def removed(self):
        raise FileNotFoundError(2, "No such file or directory", str(self))

    monkeypatch.setattr(type(manifest_path), "read_bytes", removed)
    assert read_pika_spec(tmp_path) is None
    monkeypatch.setattr(type(manifest_path), "read_bytes", unreadable)
    (tmp_path / "adapter.safetensors").unlink()
    assert read_pika_spec(tmp_path) is None
    monkeypatch.undo()
    manifest_path.write_text(manifest[:-40])
    assert read_pika_spec(tmp_path) is None


def test_pika_manifest_applies_only_to_its_sibling_adapter(tmp_path):
    _artifact(tmp_path)
    save_file({"x": torch.ones(1)}, str(tmp_path / "other.safetensors"))
    assert read_pika_spec(tmp_path / "other.safetensors") is None
    (tmp_path / "adapter.safetensors").unlink()
    with pytest.raises(ValueError, match="weights not found"):
        read_pika_spec(tmp_path)


@pytest.fixture
def _restore_tf32():
    previous = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    yield
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous


def _server_config(tmp_path, mocker, lora_path, partition="ref2va"):
    model_path = tmp_path / {"ref2va": "Ref2VA", "fl2va": "FL2VA"}[partition]
    (model_path / "transformer").mkdir(parents=True)
    tasks = ["ref2va"] if partition == "ref2va" else ["t2va", "fl2va"]
    (model_path / "model_index.json").write_text(json.dumps({"_minimax_h3": {"partition": partition, "tasks": tasks}}))
    (model_path / "transformer" / "config.json").write_text("{}")
    mocker.patch.object(pipeline_module, "get_local_device", return_value=torch.device("cpu"))
    dit = torch.nn.Module()
    dit.arch = MiniMaxH3DiTArchConfig()
    mocker.patch.object(pipeline_module, "MiniMaxH3DiTModel", return_value=dit)
    mocker.patch.object(pipeline_module, "MiniMaxH3Qwen3VLEncoder", return_value=torch.nn.Module())
    video_vae = mocker.patch.object(pipeline_module, "MiniMaxH3VideoVAE", return_value=torch.nn.Module())
    mocker.patch.object(pipeline_module, "MiniMaxH3AudioVAE", return_value=torch.nn.Module())
    mocker.patch.object(pipeline_module.Qwen2TokenizerFast, "from_pretrained")
    mocker.patch.object(pipeline_module.Qwen3VLProcessor, "from_pretrained")
    config = OmniDiffusionConfig(
        model=str(model_path),
        task_type=partition,
        lora_path=lora_path,
        parallel_config=DiffusionParallelConfig(cfg_parallel_size=1, text_encoder_tp_size=1),
    )
    return config, video_vae


@pytest.mark.parametrize("pika", [True, False])
def test_pika_server_builds_the_video_vae_with_cudnn_tf32_image_encodes(tmp_path, mocker, _restore_tf32, pika):
    adapter = tmp_path / "ref2va"
    adapter.mkdir()
    _artifact(adapter)
    config, video_vae = _server_config(tmp_path, mocker, str(adapter) if pika else None)
    pipeline = pipeline_module.MiniMaxH3Pipeline(od_config=config)
    assert (pipeline._pika_spec is not None) is pika
    video_vae.assert_called_once()
    assert video_vae.call_args.kwargs["keyframe_encode_cudnn_tf32"] is (True if pika else None)


def test_pika_fl2va_server_starts_on_an_fl2va_checkpoint(tmp_path, mocker, _restore_tf32):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    _artifact(adapter, "fl2va")
    config, _ = _server_config(tmp_path, mocker, str(adapter), "fl2va")
    pipeline = pipeline_module.MiniMaxH3Pipeline(od_config=config)
    assert pipeline.partition == "fl2va" and pipeline._pika_spec == read_pika_spec(adapter)
    assert pipeline.diffusion_lora_fixed_adapter is True


@pytest.mark.parametrize("consumer", ["regenerate", "fasth3"])
def test_pika_server_refuses_another_lora_path_consumer_at_startup(tmp_path, mocker, _restore_tf32, consumer):
    adapter = tmp_path / "ref2va"
    adapter.mkdir()
    _artifact(adapter)
    config, _ = _server_config(tmp_path, mocker, str(adapter))
    if consumer == "regenerate":
        mocker.patch.object(pipeline_module.MiniMaxH3Pipeline, "_load_refinement_adapter", return_value=mocker.Mock())
    else:
        mocker.patch.object(pipeline_module, "resolve_fasth3_fusion", return_value=mocker.Mock())
    with pytest.raises(ValueError, match="cannot be combined"):
        pipeline_module.MiniMaxH3Pipeline(od_config=config)


@pytest.mark.parametrize(
    ("attribute", "name"),
    [("_vdn", "VDN"), ("_regenerate", "Open-H3-Regenerate"), ("_fasth3", "a FastH3 weight fusion")],
)
def test_pika_server_mode_is_exclusive_with_other_lora_path_consumers(attribute, name):
    pipe = _startup_pipe()
    pipe._pika_spec = None
    setattr(pipe, attribute, object())
    pipe._check_pika_is_exclusive()
    pipe._pika_spec = _spec()
    with pytest.raises(ValueError, match=f"cannot be combined with {name}$"):
        pipe._check_pika_is_exclusive()
    setattr(pipe, attribute, None)
    pipe._check_pika_is_exclusive()


def test_pika_adapter_only_loads_as_the_startup_adapter(tmp_path, monkeypatch):
    monkeypatch.setattr(lora_module, "_TURBO_TARGET_DIMS", _TINY_TARGET_DIMS)
    path = _artifact(tmp_path)
    pipe = _startup_pipe()
    pipe._turbo_lora_specs, pipe._native_lora_specs = {}, {}
    pipe._pika_spec = None
    request = LoRARequest("pika", 7, str(tmp_path))
    with pytest.raises(ValueError, match="startup"):
        pipe._load_diffusion_lora_adapter(lora_request=request, lora_path=str(tmp_path), dtype=torch.bfloat16)
    pipe._pika_spec = read_pika_spec(path)
    model, _ = pipe._load_diffusion_lora_adapter(lora_request=request, lora_path=str(tmp_path), dtype=torch.bfloat16)
    assert pipe._pika_lora_id == 7
    with pytest.raises(ValueError, match="incomplete"):
        pipe._validate_diffusion_lora_binding(lora_model=model, bound_lora_names=frozenset())
    pipe._validate_diffusion_lora_binding(lora_model=model, bound_lora_names=frozenset(model.loras))
    copy = tmp_path / "copy"
    copy.mkdir()
    _artifact(copy)
    with pytest.raises(ValueError, match="startup"):
        pipe._load_diffusion_lora_adapter(
            lora_request=LoRARequest("copy", 8, str(copy)), lora_path=str(copy), dtype=torch.bfloat16
        )
    link = tmp_path / "link"
    link.symlink_to(tmp_path, target_is_directory=True)
    pipe._load_diffusion_lora_adapter(
        lora_request=LoRARequest("link", 9, str(link)), lora_path=str(link), dtype=torch.bfloat16
    )
    assert pipe._pika_lora_id == 9


def test_pika_lora_id_is_released_when_another_adapter_reuses_it(tmp_path, monkeypatch):
    monkeypatch.setattr(lora_module, "_TURBO_TARGET_DIMS", _TINY_TARGET_DIMS)
    _artifact(tmp_path)
    pipe = _startup_pipe()
    pipe._turbo_lora_specs, pipe._native_lora_specs = {}, {}
    pipe._pika_spec = read_pika_spec(tmp_path)
    pipe._load_diffusion_lora_adapter(
        lora_request=LoRARequest("pika", 7, str(tmp_path)), lora_path=str(tmp_path), dtype=torch.bfloat16
    )
    turbo = tmp_path / "turbo"
    turbo.mkdir()
    spec = object()
    monkeypatch.setattr(pipeline_module, "load_minimax_h3_turbo_lora", lambda **_kwargs: (object(), object(), spec))
    pipe._load_diffusion_lora_adapter(
        lora_request=LoRARequest("turbo", 7, str(turbo)), lora_path=str(turbo), dtype=torch.bfloat16
    )
    assert pipe._pika_lora_id is None and pipe._turbo_lora_specs == {7: spec}


@pytest.mark.parametrize(
    ("offload", "mode"),
    [
        ({"enable_cpu_offload": True}, "model-level CPU offload"),
        ({"enable_layerwise_offload": True}, "layerwise offload"),
    ],
)
def test_pika_adapter_refuses_dit_weight_offload(tmp_path, monkeypatch, offload, mode):
    monkeypatch.setattr(lora_module, "_TURBO_TARGET_DIMS", _TINY_TARGET_DIMS)
    path = _artifact(tmp_path)
    pipe = _startup_pipe()
    pipe._turbo_lora_specs, pipe._native_lora_specs = {}, {}
    pipe._pika_spec = read_pika_spec(path)
    pipe.od_config = OmniDiffusionConfig(**offload)
    request = LoRARequest("pika", 7, str(tmp_path))
    with pytest.raises(ValueError, match=f"Pika dynamic LoRA does not support {mode}$"):
        pipe._load_diffusion_lora_adapter(lora_request=request, lora_path=str(tmp_path), dtype=torch.bfloat16)
    assert pipe._pika_lora_id is None


def _noise(seed=42):
    return PikaNoise(seed=seed, device=torch.device("cpu"), latent_t=2, latent_h=4, latent_w=6, audio_t=3)


def _video_rows(external):
    _, t, c, h, w = external.shape
    return external.reshape(t, c, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5).reshape(-1, 96)


def _audio_rows(external):
    return torch.cat((external[0, :, :32], external[0, :, 32:]), dim=0)


def test_pika_noise_matches_reference_external_layout_and_isolates_rng():
    global_state = torch.random.get_rng_state().clone()
    noise = _noise()
    reference = torch.Generator().manual_seed(42)
    video = torch.randn(1, 2, 24, 4, 6, generator=reference)
    audio = torch.randn(1, 3, 64, generator=reference)
    initial_video, initial_audio = noise.initial_rows()
    torch.testing.assert_close(initial_video, _video_rows(video), rtol=0, atol=0)
    torch.testing.assert_close(initial_audio, _audio_rows(audio), rtol=0, atol=0)

    renoise = torch.Generator().manual_seed(43)
    like = (initial_video, initial_audio)
    for step in range(2):
        expected = (
            _video_rows(torch.randn(1, 2, 24, 4, 6, generator=renoise)),
            _audio_rows(torch.randn(1, 3, 64, generator=renoise)),
        )
        for a, c in zip(noise.draw(step, like), expected, strict=True):
            torch.testing.assert_close(a, c, rtol=0, atol=0)
    before = noise.renoise.get_state().clone()
    assert noise.draw(2, (None, None)) == (None, None)
    assert torch.equal(before, noise.renoise.get_state())
    assert torch.equal(global_state, torch.random.get_rng_state())
    with pytest.raises(ValueError, match=r"expects \(video, audio\) streams"):
        noise.draw(2, (*like, None))
    with pytest.raises(ValueError, match="does not match the request rows"):
        noise.draw(2, (initial_video[:1], None))


def test_pika_noise_is_fp32_under_another_default_dtype():
    expected = _noise().initial_rows(), _noise().visual_anchor(torch.zeros(6, 96), [(1, 4, 6)], dtype=torch.float32)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        actual = _noise().initial_rows(), _noise().visual_anchor(torch.zeros(6, 96), [(1, 4, 6)], dtype=torch.float32)
    finally:
        torch.set_default_dtype(previous)
    for a, b in zip((*actual[0], actual[1]), (*expected[0], expected[1]), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_pika_condition_precision_and_fixed_augmentation():
    rows = torch.linspace(-1.001, 1.001, 2 * 6 * 96).reshape(12, 96)
    shapes = [(1, 4, 6), (1, 4, 6)]
    actual = _noise().visual_anchor(rows, shapes, dtype=torch.float32)
    generator = torch.Generator().manual_seed(42 + 7919)
    eps = torch.cat([_video_rows(torch.randn(1, 1, 24, 4, 6, generator=generator)) for _ in shapes])
    torch.testing.assert_close(actual, 0.999 * rows + (1.0 - 0.999) * eps, rtol=0, atol=0)
    half = rows.half()
    expected = 0.999 * half.float() + (1.0 - 0.999) * eps
    torch.testing.assert_close(_noise().visual_anchor(half, shapes, dtype=torch.float32), expected, rtol=0, atol=0)
    rounded = 0.999 * rows.bfloat16().float() + (1.0 - 0.999) * eps
    assert not torch.equal(rounded, actual)
    torch.testing.assert_close(_noise().visual_anchor(rows, shapes, dtype=torch.bfloat16), rounded, rtol=0, atol=0)
    with pytest.raises(ValueError, match="do not match"):
        _noise().visual_anchor(rows, [(1, 4, 6)], dtype=torch.float32)


def test_pika_numerics_policy_sets_the_condition_dtype():
    assert _spec("ref2va").conditioning_dtype == torch.float32
    assert _spec("fl2va").conditioning_dtype == torch.bfloat16


def test_renoise_is_internal_and_matches_pika_add_noise():
    with pytest.raises(ValueError):
        resolve_sampler_name(RENOISE_SAMPLER)
    assert sampler_object(RENOISE_SAMPLER) is not None
    eps = torch.randn(5, 7)
    for x0 in (torch.randn(5, 7), torch.randn(5, 7).bfloat16()):
        for sigma in pika_sigmas(12.0)[1:-1] + pika_sigmas(3.0)[1:-1]:
            s = torch.tensor(sigma, dtype=torch.float32).reshape(1, 1)
            expected = ((1 - s) * x0.float() + s * eps.float()).to(x0.dtype)
            torch.testing.assert_close(renoise_step(x0, eps, sigma_next=sigma), expected, rtol=0, atol=0)
        assert renoise_step(x0, None, sigma_next=0.0) is x0
    torch.testing.assert_close(renoise_step(x0, eps, sigma_next=1.0), eps.to(x0.dtype), rtol=0, atol=0)
    for sigma, match in ((1.5, r"sigma_next must be in \[0, 1\]"), (-0.1, "sigma_next must be non-negative")):
        with pytest.raises(ValueError, match=match):
            renoise_step(x0, eps, sigma_next=sigma)
    with pytest.raises(ValueError, match="sigma_next must be finite"):
        renoise_step(x0, eps, sigma_next=float("nan"))
    for noise in (None, eps[:1]):
        with pytest.raises(ValueError, match="noise matching the denoised shape"):
            renoise_step(x0, noise, sigma_next=0.5)


class _CountingSource(RenoiseNoiseSource):
    def __init__(self):
        self.calls = []

    def draw(self, step_index, like):
        self.calls.append((step_index, tuple(x is not None for x in like)))
        return tuple(None if x is None else torch.zeros_like(x) for x in like)


class _OneStream(RenoiseNoiseSource):
    def draw(self, step_index, like):
        return (torch.zeros_like(like[0]),)


def test_renoise_sampler_requires_source_and_skips_terminal_draw():
    state = SamplingState((torch.ones(2), torch.ones(3)), (pika_sigmas(12.0), pika_sigmas(3.0)))
    with pytest.raises(ValueError, match="RenoiseNoiseSource"):
        sampler_object(RENOISE_SAMPLER).sample(lambda es: [tuple(e.latents) for e in es], [state])
    source = _CountingSource()
    state = SamplingState((torch.ones(2), torch.ones(3)), (pika_sigmas(12.0), pika_sigmas(3.0)), history=source)
    entered = []

    @contextmanager
    def step_context(states):
        entered.append(states[0].step_index)
        yield

    sampler_object(RENOISE_SAMPLER).sample(
        lambda es: [tuple(x * 2 for x in e.latents) for e in es], [state], step_context=step_context
    )
    assert state.finished and state.history is source
    assert source.calls == [(i, (True, True)) for i in range(5)] + [(5, (False, False))]
    assert entered == list(range(6))
    state = SamplingState((torch.ones(2), torch.ones(3)), (pika_sigmas(12.0), pika_sigmas(3.0)), history=_OneStream())
    with pytest.raises(ValueError, match="one entry per latent stream"):
        sampler_object(RENOISE_SAMPLER).sample(lambda es: [tuple(e.latents) for e in es], [state])


def _synthetic_x0(x, sigma):
    return 0.5 * x + float(sigma) * 0.25 - 0.125


def test_renoise_sampler_matches_pika_few_step_sample_bitwise():
    seed = 1234
    sv, sa = pika_sigmas(12.0), pika_sigmas(3.0)
    initial = torch.Generator().manual_seed(seed)
    video = torch.randn(1, 2, 24, 4, 6, generator=initial)
    audio = torch.randn(1, 3, 64, generator=initial)
    renoise = torch.Generator().manual_seed(seed + 1)
    for i in range(5):
        pred_v, pred_a = _synthetic_x0(video, sv[i]), _synthetic_x0(audio, sa[i])
        eps = torch.randn(pred_v.shape, dtype=torch.float32, generator=renoise)
        s = torch.tensor(sv[i + 1]).reshape(1, 1, 1, 1, 1)
        video = ((1 - s) * pred_v.float() + s * eps.float()).to(pred_v.dtype)
        eps = torch.randn(pred_a.shape, dtype=torch.float32, generator=renoise)
        s = torch.tensor(sa[i + 1]).reshape(1, 1, 1)
        audio = ((1 - s) * pred_a.float() + s * eps.float()).to(pred_a.dtype)
    video, audio = _synthetic_x0(video, sv[5]), _synthetic_x0(audio, sa[5])
    noise = PikaNoise(seed=seed, device=torch.device("cpu"), latent_t=2, latent_h=4, latent_w=6, audio_t=3)
    state = SamplingState(noise.initial_rows(), (sv, sa), history=noise)
    model = lambda es: [tuple(_synthetic_x0(x, s) for x, s in zip(e.latents, e.sigmas)) for e in es]  # noqa: E731
    sampler_object(RENOISE_SAMPLER).sample(model, [state])
    torch.testing.assert_close(state.latents[0], _video_rows(video), rtol=0, atol=0)
    torch.testing.assert_close(state.latents[1], _audio_rows(audio), rtol=0, atol=0)


def _pika_loop(model, branch, video, audio, seed, pins=None):
    return minimax_h3_denoise_loop(
        model=model,
        positive=branch,
        initial_video_rows=video,
        initial_audio_rows=audio,
        keyframe_cond_rows=None,
        sigmas_video=pika_sigmas(12.0),
        sigmas_audio=pika_sigmas(3.0),
        device=torch.device("cpu"),
        sampler=RENOISE_SAMPLER,
        noise_source=_noise(seed),
        pins=pins,
    )


def test_denoise_loop_requires_noise_source_for_renoise():
    model = _SegmentMeanModel()
    branch, video, audio = _make_branch(text_len=9, latent_t=2, latent_h=4, latent_w=6, audio_t=3, seed=1)
    with pytest.raises(ValueError, match="noise source"):
        minimax_h3_denoise_loop(
            model=model,
            positive=branch,
            initial_video_rows=video,
            initial_audio_rows=audio,
            keyframe_cond_rows=None,
            sigmas_video=pika_sigmas(12.0),
            sigmas_audio=pika_sigmas(3.0),
            device=torch.device("cpu"),
            sampler=RENOISE_SAMPLER,
        )


class _RecordingModel(_SegmentMeanModel):
    def __call__(self, **kwargs):
        video, audio = super().__call__(**kwargs)
        self.calls[-1]["video_out"], self.calls[-1]["audio_out"] = video.clone(), audio.clone()
        return video, audio


def test_denoise_loop_uses_grid_sigma_x0_and_fresh_noise():
    model = _RecordingModel()
    branch, video, audio = _make_branch(text_len=9, latent_t=2, latent_h=4, latent_w=6, audio_t=3, seed=3)
    assert bool(branch.update_mask.all()) and bool(branch.audio_update_mask.all())
    out_video, out_audio = _pika_loop(model, branch, video, audio, seed=3)
    assert len(model.calls) == 6
    reference = _noise(3)
    sv, sa = pika_sigmas(12.0), pika_sigmas(3.0)
    rows_v, rows_a = video.clone(), audio.clone()
    for i, call in enumerate(model.calls):
        torch.testing.assert_close(call["video_rows"], rows_v, rtol=0, atol=0)
        torch.testing.assert_close(call["audio_rows"], rows_a, rtol=0, atol=0)
        assert call["video_timesteps"][0].item() == torch.tensor(1.0 - sv[i], dtype=torch.float32).item()
        x0_v = rows_v + sv[i] * call["video_out"].float()
        x0_a = rows_a + sa[i] * call["audio_out"].float()
        eps = reference.draw(i, (x0_v if sv[i + 1] else None, x0_a if sa[i + 1] else None))
        rows_v = renoise_step(x0_v, eps[0], sigma_next=sv[i + 1])
        rows_a = renoise_step(x0_a, eps[1], sigma_next=sa[i + 1])
    torch.testing.assert_close(out_video, rows_v, rtol=0, atol=0)
    torch.testing.assert_close(out_audio, rows_a, rtol=0, atol=0)


def _pika_state(model, branch, video, audio, seed, request_id, pins=None):
    state = _make_state(request_id, model, branch, video, audio, pika_sigmas(12.0), pika_sigmas(3.0), RENOISE_SAMPLER)
    sample = state.extra[pipeline_module._STEP_SAMPLING_STATE]
    sample.history = _noise(seed)
    state.extra[pipeline_module._STEP_PINS] = pins
    return state


@pytest.mark.parametrize("pinned", [False, True])
def test_pika_step_execution_matches_request_mode_including_interleaving_and_cobatching(pinned):
    model = _SegmentMeanModel()
    expected, solo_states, batch_states, held = [], [], [], []
    for seed in (7, 99):
        branch, video, audio = _make_branch(text_len=9, latent_t=2, latent_h=4, latent_w=6, audio_t=3, seed=seed)
        generator = torch.Generator().manual_seed(seed)
        rows = (
            (torch.tensor([1, 4]), torch.randn(2, video.shape[1], generator=generator)),
            (torch.tensor([0, 2]), torch.randn(2, audio.shape[1], generator=generator)),
        )
        pins = rows if pinned else None
        held.append((branch, pins))
        expected.append(_pika_loop(model, branch, video, audio, seed, pins))
        solo_states.append(_pika_state(model, branch, video, audio, seed, f"solo-{seed}", pins))
        batch_states.append(_pika_state(model, branch, video, audio, seed, f"batch-{seed}", pins))
    pipe = _step_pipeline(model)
    for _ in range(6):
        for state in reversed(solo_states):
            assert pipe.denoise_step(None, states=[state]) == {state.request_id: None}
    for _ in range(6):
        results = pipe.denoise_step(None, states=batch_states)
        assert all(value is None for value in results.values())
    for states in (solo_states, batch_states):
        for state, (video, audio) in zip(states, expected, strict=True):
            assert state.denoise_completed and state.step_index == 6
            torch.testing.assert_close(state.latents, video, rtol=0, atol=0)
            torch.testing.assert_close(state.extra[pipeline_module._STEP_AUDIO_ROWS], audio, rtol=0, atol=0)
    for (branch, pins), (video, audio) in zip(held, expected, strict=True):
        if pins is not None:
            (video_rows, video_held), (audio_rows, audio_held) = pins
            assert torch.equal(video[branch.update_mask][video_rows], video_held)
            assert torch.equal(audio[branch.audio_update_mask][audio_rows], audio_held)


def test_x0_pins_need_the_grid_sigma_sampler():
    branch, video, audio = _make_branch(text_len=9, latent_t=2, latent_h=4, latent_w=6, audio_t=3, seed=1)
    with pytest.raises(ValueError, match="grid-sigma x0"):
        pipeline_module.MiniMaxH3Model(_SegmentMeanModel(), branch, (video, audio), pins=(None, None))


@pytest.mark.parametrize("adapter", ["ref2va", "fl2va"])
def test_pika_request_preparation_uses_release_noise_and_pins_anchors(monkeypatch, adapter):
    checked = []
    monkeypatch.setattr(pipeline_module, "_replication_fingerprint", lambda *rows: rows)
    monkeypatch.setattr(
        pipeline_module, "_check_replicated_across_dit_ranks", lambda rows, what: checked.append((rows, what))
    )
    model = _SegmentMeanModel()
    pipe = _step_pipeline(model)
    spec = _spec(adapter)
    pipe._pika_spec = spec
    clean = torch.linspace(-1.001, 1.001, 6 * 96).reshape(6, 96)
    inputs = pipe._build_denoise_inputs(
        task="ref2va",
        text_embeddings=torch.ones(3, 8),
        text_tags=torch.ones(3, dtype=torch.long),
        seed=42,
        latent_t=2,
        latent_h=4,
        latent_w=6,
        audio_t=3,
        num_frames=22,
        num_steps=6,
        video_shift=12.0,
        audio_shift=3.0,
        base_schedule=spec.base_schedule,
        visual_condition=clean,
        visual_condition_shape=(1, 4, 6),
        audio_condition=None,
        ref_audio_t=None,
        ref_blocks=[{"kind": "image", "latent_h": 4, "latent_w": 6}],
        precomputed_initial_noise=(torch.zeros(12, 96), torch.zeros(6, 32)),
        precomputed_visual_condition_noise=torch.zeros_like(clean),
    )
    branch = inputs["branch"]
    expected = _noise()
    initial_video, initial_audio = expected.initial_rows()
    torch.testing.assert_close(inputs["video_rows"][branch.update_mask], initial_video, rtol=0, atol=0)
    torch.testing.assert_close(inputs["audio_rows"], initial_audio, rtol=0, atol=0)
    assert [what for _, what in checked] == ["Pika H3 Flex initial noise"]
    for checked_rows, expected_rows in zip(checked[0][0], (initial_video, initial_audio), strict=True):
        torch.testing.assert_close(checked_rows, expected_rows, rtol=0, atol=0)
    anchor = expected.visual_anchor(clean, [(1, 4, 6)], dtype=spec.conditioning_dtype)
    torch.testing.assert_close(inputs["cond_anchor"], anchor, rtol=0, atol=0)
    assert inputs["sigmas_video"] == pika_sigmas(12.0)
    assert inputs["sigmas_audio"] == pika_sigmas(3.0)
    assert inputs["sampler"] == RENOISE_SAMPLER and isinstance(inputs["noise_source"], PikaNoise)
    video, _ = minimax_h3_denoise_loop(
        model=model,
        positive=branch,
        initial_video_rows=inputs["video_rows"],
        initial_audio_rows=inputs["audio_rows"],
        keyframe_cond_rows=inputs["cond_anchor"],
        sigmas_video=inputs["sigmas_video"],
        sigmas_audio=inputs["sigmas_audio"],
        device=torch.device("cpu"),
        sampler=inputs["sampler"],
        noise_source=inputs["noise_source"],
    )
    assert len(model.calls) == 6
    torch.testing.assert_close(video[~branch.update_mask], anchor, rtol=0, atol=0)
    for call in model.calls:
        torch.testing.assert_close(call["video_rows"][~branch.update_mask], anchor, rtol=0, atol=0)


def test_pika_condition_noise_follows_the_packed_reference_order():
    pipe = _step_pipeline(_SegmentMeanModel())
    pipe._pika_spec = _spec()
    shapes = [(1, 4, 6), (2, 2, 4)]
    clean = torch.linspace(-1.001, 1.001, 10 * 96).reshape(10, 96)
    inputs = pipe._build_denoise_inputs(
        task="ref2va",
        text_embeddings=torch.ones(3, 8),
        text_tags=torch.ones(3, dtype=torch.long),
        seed=42,
        latent_t=2,
        latent_h=4,
        latent_w=6,
        audio_t=3,
        num_frames=22,
        num_steps=6,
        video_shift=12.0,
        audio_shift=3.0,
        base_schedule=pipe._pika_spec.base_schedule,
        visual_condition=clean,
        visual_condition_shape=None,
        audio_condition=None,
        ref_audio_t=None,
        ref_blocks=[
            {"kind": "image", "latent_h": 4, "latent_w": 6},
            {"kind": "video", "ref_audio_t": 0, "latent_t": 2, "latent_h": 2, "latent_w": 4},
        ],
        visual_condition_shapes=shapes,
    )
    generator = torch.Generator().manual_seed(42 + 7919)
    eps = torch.cat([_video_rows(torch.randn(1, t, 24, h, w, generator=generator)) for t, h, w in shapes])
    torch.testing.assert_close(inputs["cond_anchor"], 0.999 * clean + (1.0 - 0.999) * eps, rtol=0, atol=0)


def test_pika_prepare_encode_hands_the_request_noise_to_step_sampling():
    model = _SegmentMeanModel()
    branch, video, audio = _make_branch(text_len=9, latent_t=2, latent_h=4, latent_w=6, audio_t=3, seed=5)
    expected_video, expected_audio = _pika_loop(model, branch, video, audio, 5)
    inputs = {
        "branch": branch,
        "video_rows": video,
        "audio_rows": audio,
        "cond_anchor": None,
        "audio_anchor": None,
        "sigmas_video": pika_sigmas(12.0),
        "sigmas_audio": pika_sigmas(3.0),
        "sampler": RENOISE_SAMPLER,
        "noise_source": _noise(5),
    }
    pipe = _step_pipeline(model)
    pipe._prepare_request_inputs = lambda _prompt, _sampling: dict.fromkeys(
        ("height", "width", *pipeline_module._MINIMAX_H3_DENOISE_INPUT_KEYS)
    )
    pipe._build_denoise_inputs = lambda **_: inputs
    state = pipe.prepare_encode(StepRequestState(request_id="pika", sampling=_sampling(), prompt="prompt"))
    assert state.extra[pipeline_module._STEP_SAMPLING_STATE].history is inputs["noise_source"]
    assert state.extra[pipeline_module._STEP_SAMPLER] == RENOISE_SAMPLER
    for _ in range(6):
        assert pipe.denoise_step(None, states=[state]) == {"pika": None}
    assert state.denoise_completed
    torch.testing.assert_close(state.latents, expected_video, rtol=0, atol=0)
    torch.testing.assert_close(state.extra[pipeline_module._STEP_AUDIO_ROWS], expected_audio, rtol=0, atol=0)


def _pika_request(call):
    return call(
        task="ref2va",
        text_embeddings=torch.ones(3, 8),
        text_tags=torch.ones(3, dtype=torch.long),
        seed=42,
        latent_t=2,
        latent_h=4,
        latent_w=6,
        audio_t=3,
        num_frames=22,
        num_steps=6,
        video_shift=12.0,
        audio_shift=3.0,
        base_schedule=_spec().base_schedule,
        visual_condition=torch.linspace(-1.001, 1.001, 6 * 96).reshape(6, 96),
        visual_condition_shape=(1, 4, 6),
        audio_condition=None,
        ref_audio_t=None,
        ref_blocks=[{"kind": "image", "latent_h": 4, "latent_w": 6}],
    )


def test_pika_request_mode_diffuse_hands_the_request_noise_to_the_loop():
    model = _SegmentMeanModel()
    pipe = _step_pipeline(model)
    pipe._pika_spec = _spec()
    pipe._cache_dit_runtime = None
    inputs = _pika_request(pipe._build_denoise_inputs)
    rows = minimax_h3_denoise_loop(
        model=model,
        positive=inputs["branch"],
        initial_video_rows=inputs["video_rows"],
        initial_audio_rows=inputs["audio_rows"],
        keyframe_cond_rows=inputs["cond_anchor"],
        sigmas_video=pika_sigmas(12.0),
        sigmas_audio=pika_sigmas(3.0),
        device=torch.device("cpu"),
        sampler=RENOISE_SAMPLER,
        noise_source=_noise(),
    )
    expected = pipe._unpack_denoised_rows(inputs["branch"], *rows, latent_t=2, latent_h=4, latent_w=6, audio_t=3)
    for latent, reference in zip(_pika_request(pipe.diffuse), expected, strict=True):
        torch.testing.assert_close(latent, reference, rtol=0, atol=0)


def test_pika_requests_run_and_report_the_release_shifts():
    from .test_minimax_h3_latent_cache import _conditioning

    pipeline, calls = _pika_pipeline()
    pipeline.default_video_shift, pipeline.default_audio_shift = 5.0, 1.0
    conditioning = _conditioning("ref2va", 124)
    pipeline._prepare_request_inputs = lambda _prompt, sampling: pipeline._prepare_encoder_conditioning_inputs(
        conditioning, sampling
    )
    request = OmniDiffusionRequest(prompt="prompt", sampling_params=_sampling(seed=7), request_id="pika")
    output = pipeline.forward(DiffusionRequestBatch([request]))
    assert (calls[0]["video_shift"], calls[0]["audio_shift"]) == (12.0, 3.0)
    assert (output.execution_facts["flow_shift"], output.execution_facts["audio_flow_shift"]) == (12.0, 3.0)


@pytest.mark.parametrize("pika", [True, False])
def test_pika_requests_do_not_precompute_the_base_noise(monkeypatch, pika):
    from PIL import Image

    def noise_worker(**_kwargs):
        raise RuntimeError("base noise worker")

    def encode_media(_media, **_kwargs):
        raise RuntimeError("media encoded")

    pipe = _local_pipe(pika)
    monkeypatch.setattr(pipeline_module, "ThreadPoolExecutor", noise_worker)
    monkeypatch.setattr(pipe, "encode_prompt", lambda _prepared: (torch.zeros(2, 4), torch.ones(2, dtype=torch.long)))
    monkeypatch.setattr(pipe, "_encode_local_media", encode_media)
    prompt = {"prompt": "reference", "multi_modal_data": {"image": Image.new("RGB", (256, 256))}}
    sampling = _sampling(height=64, width=64, seed=42, extra_args={"task": "ref2va", "duration": 4.4})
    with pytest.raises(RuntimeError, match="media encoded" if pika else "base noise worker"):
        pipe._prepare_local_conditioning(prompt, sampling, request_context={})


class _VelocityDtypeModel(_SegmentMeanModel):
    def __init__(self, dtype):
        super().__init__()
        self.dtype = dtype

    def __call__(self, **kwargs):
        return tuple(out.bfloat16().to(self.dtype) for out in super().__call__(**kwargs))


def test_grid_sigma_x0_takes_bf16_velocities_in_fp32():
    outputs = []
    for dtype in (torch.bfloat16, torch.float32):
        branch, video, audio = _make_branch(text_len=9, latent_t=2, latent_h=4, latent_w=6, audio_t=3, seed=3)
        outputs.append(_pika_loop(_VelocityDtypeModel(dtype), branch, video, audio, seed=3))
    for bf16, fp32 in zip(*outputs, strict=True):
        assert bf16.dtype == torch.float32
        torch.testing.assert_close(bf16, fp32, rtol=0, atol=0)


def test_pika_image_encode_context_sets_cudnn_enabled_and_the_requested_tf32():
    from vllm_omni.diffusion.models.minimax_h3 import vae as vae_module

    saved = (torch.backends.cudnn.enabled, torch.backends.cudnn.allow_tf32)
    try:
        for policy in (True, False):
            torch.backends.cudnn.enabled, torch.backends.cudnn.allow_tf32 = False, not policy
            with vae_module._minimax_h3_keyframe_encode_context(torch.device("cuda", 0), cudnn_tf32=policy):
                assert (torch.backends.cudnn.enabled, torch.backends.cudnn.allow_tf32) == (True, policy)
            assert (torch.backends.cudnn.enabled, torch.backends.cudnn.allow_tf32) == (False, not policy)
    finally:
        torch.backends.cudnn.enabled, torch.backends.cudnn.allow_tf32 = saved


def test_pika_video_vae_keeps_its_image_encode_tf32_policy(monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3 import vae as vae_module

    remote = torch.nn.Module()
    remote.model = torch.nn.Module()
    remote.model.encoder = torch.nn.Linear(2, 2)
    config = {"latent_channels": 2, "latents_mean": [0.0, 0.0], "latents_std": [1.0, 1.0]}
    monkeypatch.setattr(vae_module, "_load_component_config", lambda _: config)
    monkeypatch.setattr(vae_module, "_load_video_vae_encoder", lambda *args: remote)
    for policy in (True, None):
        vae = vae_module.MiniMaxH3VideoVAE(
            "unused", device=torch.device("cpu"), encode_only=True, keyframe_encode_cudnn_tf32=policy
        )
        assert vae.keyframe_encode_cudnn_tf32 is policy


def test_grid_sigma_x0_refuses_latent_edits():
    branch, video, audio = _make_branch(text_len=9, latent_t=2, latent_h=4, latent_w=6, audio_t=3, seed=1)
    for edits in ((object(), None), (None, object())):
        with pytest.raises(ValueError, match="grid-sigma x0 does not support latent edits"):
            pipeline_module.MiniMaxH3Model(_SegmentMeanModel(), branch, (video, audio), edits, grid_sigma_x0=True)
    pipeline_module.MiniMaxH3Model(_SegmentMeanModel(), branch, (video, audio), (object(), None))


def test_pika_cobatched_steps_keep_each_request_condition_timesteps():
    model = _SegmentMeanModel()
    pipe = _step_pipeline(model)
    pipe._pika_spec = _spec()
    pipe._prepare_request_inputs = lambda _prompt, _sampling: dict.fromkeys(
        ("height", "width", *pipeline_module._MINIMAX_H3_DENOISE_INPUT_KEYS)
    )
    states = []
    for request_id in ("solo", "first", "second"):
        inputs = _pika_request(pipeline_module.MiniMaxH3Pipeline._build_denoise_inputs.__get__(pipe))
        pipe._build_denoise_inputs = lambda **_: inputs
        states.append(pipe.prepare_encode(StepRequestState(request_id=request_id, sampling=_sampling(), prompt="p")))
    for _ in range(6):
        pipe.denoise_step(None, states=states[:1])
    solo = [call["video_timesteps"] for call in model.calls]
    model.calls.clear()
    for _ in range(6):
        pipe.denoise_step(None, states=states[1:])
    assert bool((~states[0].extra[pipeline_module._STEP_BRANCH].update_mask).any())
    for call, timesteps in zip(model.calls, solo, strict=True):
        torch.testing.assert_close(call["video_timesteps"], torch.cat([timesteps, timesteps]), rtol=0, atol=0)
    for state in states[1:]:
        torch.testing.assert_close(state.latents, states[0].latents, rtol=0, atol=0)


def test_base_requests_keep_their_sampler_and_shifts():
    from .test_minimax_h3_latent_cache import _conditioning, _pipeline

    pipeline, calls, _ = _pipeline()
    conditioning = _conditioning("ref2va", 124)
    pipeline._prepare_request_inputs = lambda _prompt, sampling: pipeline._prepare_encoder_conditioning_inputs(
        conditioning, sampling
    )
    extra = {"sampler": "res_multistep", "flow_shift": 6.0, "audio_flow_shift": 2.0}
    request = OmniDiffusionRequest(prompt="prompt", sampling_params=_sampling(extra_args=extra, seed=7), request_id="r")
    pipeline.forward(DiffusionRequestBatch([request]))
    assert (calls[0]["sampler"], calls[0]["video_shift"], calls[0]["audio_shift"]) == ("res_multistep", 6.0, 2.0)
    pipeline._resolve_sigma_positions = lambda _task, _sampling: ((1.0, 0.5, 0.0), 2)
    with pytest.raises(ValueError, match="fixed distilled sigma schedule"):
        pipeline.forward(DiffusionRequestBatch([request]))
    assert len(calls) == 1


def test_base_build_inputs_keep_the_base_sampler_rules_schedule_and_condition_noise():
    from vllm_omni.diffusion.models.minimax_h3.condition_noise import minimax_h3_imgvid_cond_noise_aug_rows

    pipe = _step_pipeline(_SegmentMeanModel())
    clean = torch.linspace(-1.001, 1.001, 6 * 96).reshape(6, 96)
    schedule = (1.0, 0.6, 0.3, 0.0)
    kwargs = {
        "task": "ref2va",
        "text_embeddings": torch.ones(3, 8),
        "text_tags": torch.ones(3, dtype=torch.long),
        "seed": 42,
        "latent_t": 2,
        "latent_h": 4,
        "latent_w": 6,
        "audio_t": 3,
        "num_frames": 22,
        "num_steps": 3,
        "video_shift": 12.0,
        "audio_shift": 2.0,
        "base_schedule": schedule,
        "visual_condition": clean,
        "visual_condition_shape": (1, 4, 6),
        "audio_condition": None,
        "ref_audio_t": None,
        "ref_blocks": [{"kind": "image", "latent_h": 4, "latent_w": 6}],
    }
    inputs = pipe._build_denoise_inputs(**kwargs)
    assert inputs["sigmas_audio"] == minimax_h3_time_shift_sigmas(num_steps=3, shift_scale=2.0, base_schedule=schedule)
    anchor = minimax_h3_imgvid_cond_noise_aug_rows(
        clean,
        condition_shapes=[(1, 4, 6)],
        target_latent_t=2,
        imgvid_cond_num_frames=1,
        seed=42,
        noise_aug=pipeline_module.MINIMAX_H3_IMGVID_COND_TIMESTEP,
    )
    torch.testing.assert_close(inputs["cond_anchor"], anchor, rtol=0, atol=0)
    with pytest.raises(ValueError, match="fixed distilled sigma schedule"):
        pipe._build_denoise_inputs(**kwargs, sampler="res_multistep")
    pipe.od_config.cache_backend = "cache_dit"
    with pytest.raises(OmniClientError, match="Heun requires uncached model runs"):
        pipe._build_denoise_inputs(**{**kwargs, "base_schedule": None}, sampler="heun")


def test_base_guided_requests_draw_the_guided_condition_noise():
    from vllm_omni.diffusion.models.minimax_h3.condition_noise import minimax_h3_imgvid_cond_noise_aug_rows

    from .test_minimax_h3_timeline_guides import _conditioning, _guide_media, _guide_pipeline
    from .test_minimax_h3_timeline_guides import _sampling as _guide_sampling

    media = _guide_media(images=(torch.zeros(64, 32, 3, dtype=torch.uint8),), task="ref2va")
    context = _guide_pipeline()._prepare_encoder_conditioning_inputs(_conditioning(media), _guide_sampling())
    kwargs = {**_guide_pipeline()._denoise_kwargs(context), "text_embeddings": context["text_embeddings"].float()}
    inputs = _guide_pipeline()._build_denoise_inputs(**kwargs)
    shapes = context["visual_condition_shapes"]
    expected = minimax_h3_imgvid_cond_noise_aug_rows(
        context["visual_condition"],
        condition_shapes=shapes,
        target_latent_t=context["latent_t"],
        imgvid_cond_num_frames=len(shapes),
        seed=context["seed"],
        noise_aug=pipeline_module.MINIMAX_H3_IMGVID_COND_TIMESTEP,
        guided=True,
    )
    torch.testing.assert_close(inputs["cond_anchor"], expected, rtol=0, atol=0)


def test_base_build_inputs_unchanged_without_pika(monkeypatch):
    checked = []
    monkeypatch.setattr(pipeline_module, "_replication_fingerprint", lambda *rows: checked.append("fingerprint"))
    monkeypatch.setattr(pipeline_module, "_check_replicated_across_dit_ranks", lambda rows, what: checked.append(what))
    model = _SegmentMeanModel()
    pipe = _step_pipeline(model)
    inputs = pipe._build_denoise_inputs(
        task="t2va",
        text_embeddings=torch.ones(3, 8),
        text_tags=torch.ones(3, dtype=torch.long),
        seed=5,
        latent_t=2,
        latent_h=4,
        latent_w=6,
        audio_t=3,
        num_frames=22,
        num_steps=4,
        video_shift=12.0,
        audio_shift=3.0,
        base_schedule=None,
        visual_condition=None,
        visual_condition_shape=None,
        audio_condition=None,
        ref_audio_t=None,
    )
    assert inputs["noise_source"] is None and inputs["pins"] is None and inputs["sampler"] == "euler"
    video, audio = pipe._initial_noise(seed=5, latent_t=2, latent_h=4, latent_w=6, audio_t=3)
    torch.testing.assert_close(inputs["video_rows"], video, rtol=0, atol=0)
    torch.testing.assert_close(inputs["audio_rows"], audio, rtol=0, atol=0)
    assert inputs["sigmas_video"] == minimax_h3_time_shift_sigmas(num_steps=4, shift_scale=12.0)
    assert checked == []


def test_noise_replication_guard_is_a_noop_on_one_rank():
    fingerprint = pipeline_module._replication_fingerprint(torch.ones(3), torch.zeros(2))
    assert fingerprint is None
    pipeline_module._check_replicated_across_dit_ranks(fingerprint, what="noise")


def test_pika_image_encode_policy_allows_cudnn_tf32():
    from vllm_omni.diffusion.models.minimax_h3 import vae as vae_module

    saved = (torch.backends.cudnn.allow_tf32, torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    try:
        torch.backends.cudnn.allow_tf32, torch.backends.cudnn.deterministic = False, True
        with vae_module._minimax_h3_keyframe_encode_context(torch.device("cuda", 0), cudnn_tf32=True):
            assert torch.backends.cudnn.allow_tf32 is True
            assert torch.backends.cudnn.deterministic is False and torch.backends.cudnn.benchmark is False
        assert (torch.backends.cudnn.allow_tf32, torch.backends.cudnn.deterministic) == (False, True)
        with vae_module._minimax_h3_keyframe_encode_context(torch.device("cpu"), cudnn_tf32=True):
            assert torch.backends.cudnn.allow_tf32 is False
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = saved


def _plain_inputs(pipe, **overrides):
    spec = pipe._pika_spec
    return pipe._build_denoise_inputs(
        task="ref2va",
        text_embeddings=torch.ones(3, 8),
        text_tags=torch.ones(3, dtype=torch.long),
        seed=42,
        latent_t=2,
        latent_h=4,
        latent_w=6,
        audio_t=3,
        num_frames=22,
        num_steps=6,
        video_shift=12.0,
        audio_shift=3.0,
        base_schedule=spec.base_schedule,
        visual_condition=torch.linspace(-1.001, 1.001, 6 * 96).reshape(6, 96),
        visual_condition_shape=(1, 4, 6),
        audio_condition=None,
        ref_audio_t=None,
        ref_blocks=[{"kind": "image", "latent_h": 4, "latent_w": 6}],
        **overrides,
    )


@pytest.mark.parametrize("pin_audio", [False, True])
def test_pika_continuation_pins_hold_x0_rows_and_skip_latent_edits(pin_audio):
    from vllm_omni.diffusion.models.minimax_h3.continuation import pin_args
    from vllm_omni.diffusion.models.minimax_h3.packed_tokens import (
        minimax_h3_pack_audio_latent,
        minimax_h3_patchify_video_latent,
    )

    model = _RecordingModel()
    pipe = _step_pipeline(model)
    pipe._pika_spec = _spec()
    generator = torch.Generator().manual_seed(11)
    tail = torch.randn(1, 24, 1, 4, 6, generator=generator)
    audio_tail = torch.randn(2, 32, 2, generator=generator) if pin_audio else None
    inputs = _plain_inputs(pipe, **pin_args({"latent_t": 2, "audio_t": 3}, tail, audio_tail))
    assert inputs["video_edit"] is None and inputs["audio_edit"] is None
    video_pin, audio_pin = inputs["pins"]
    clean = minimax_h3_patchify_video_latent(tail, patch_size=(1, 2, 2))
    assert torch.equal(video_pin[0], torch.arange(6)) and torch.equal(video_pin[1], clean)
    if pin_audio:
        packed = minimax_h3_pack_audio_latent(audio_tail)
        assert torch.equal(audio_pin[0], torch.tensor([0, 1, 3, 4]))
        assert torch.equal(audio_pin[1], packed)
    else:
        assert audio_pin is None
    branch = inputs["branch"]
    update, audio_update = branch.update_mask, branch.audio_update_mask
    video, audio = minimax_h3_denoise_loop(
        model=model,
        positive=branch,
        initial_video_rows=inputs["video_rows"],
        initial_audio_rows=inputs["audio_rows"],
        keyframe_cond_rows=inputs["cond_anchor"],
        sigmas_video=inputs["sigmas_video"],
        sigmas_audio=inputs["sigmas_audio"],
        device=torch.device("cpu"),
        sampler=inputs["sampler"],
        noise_source=inputs["noise_source"],
        pins=inputs["pins"],
    )
    assert torch.equal(video[update][:6], clean)
    if pin_audio:
        assert torch.equal(audio[audio_update][audio_pin[0]], audio_pin[1])
    reference = _noise()
    sv, sa = pika_sigmas(12.0), pika_sigmas(3.0)
    rows_v, rows_a = inputs["video_rows"][update].clone(), inputs["audio_rows"][audio_update].clone()
    for i, call in enumerate(model.calls):
        torch.testing.assert_close(call["video_rows"][update], rows_v, rtol=0, atol=0)
        torch.testing.assert_close(call["audio_rows"][audio_update], rows_a, rtol=0, atol=0)
        x0_v = rows_v + sv[i] * call["video_out"][update].float()
        x0_a = rows_a + sa[i] * call["audio_out"][audio_update].float()
        x0_v[:6] = clean
        if pin_audio:
            x0_a[audio_pin[0]] = audio_pin[1]
        eps = reference.draw(i, (x0_v if sv[i + 1] else None, x0_a if sa[i + 1] else None))
        rows_v = renoise_step(x0_v, eps[0], sigma_next=sv[i + 1])
        rows_a = renoise_step(x0_a, eps[1], sigma_next=sa[i + 1])
    torch.testing.assert_close(video[update], rows_v, rtol=0, atol=0)
    torch.testing.assert_close(audio[audio_update], rows_a, rtol=0, atol=0)


def test_pika_continue_into_pins_reach_x0_on_the_tail_and_on_split_rows():
    from vllm_omni.diffusion.models.minimax_h3.continuation import pin_args
    from vllm_omni.diffusion.models.minimax_h3.packed_tokens import (
        minimax_h3_pack_audio_latent,
        minimax_h3_patchify_video_latent,
    )

    model = _RecordingModel()
    pipe = _step_pipeline(model)
    pipe._pika_spec = _spec()
    generator = torch.Generator().manual_seed(13)
    video_next = torch.randn(1, 24, 1, 4, 6, generator=generator)
    audio_tail = torch.randn(2, 32, 1, generator=generator)
    audio_next = torch.randn(2, 32, 1, generator=generator)
    pins = pin_args({"latent_t": 2, "audio_t": 3}, None, audio_tail, video_next, audio_next)
    inputs = _plain_inputs(pipe, **pins)
    assert inputs["video_edit"] is None and inputs["audio_edit"] is None
    (video_rows, video_held), (audio_rows, audio_held) = inputs["pins"]
    assert torch.equal(video_rows, torch.arange(6, 12))
    assert torch.equal(video_held, minimax_h3_patchify_video_latent(video_next, patch_size=(1, 2, 2)))
    assert torch.equal(audio_rows, torch.tensor([0, 2, 3, 5]))
    audio = minimax_h3_pack_audio_latent(torch.cat([audio_tail, torch.zeros_like(audio_tail), audio_next], dim=-1))
    assert torch.equal(audio_held, audio.index_select(0, audio_rows))
    branch = inputs["branch"]
    update, audio_update = branch.update_mask, branch.audio_update_mask
    video, audio_out = minimax_h3_denoise_loop(
        model=model,
        positive=branch,
        initial_video_rows=inputs["video_rows"],
        initial_audio_rows=inputs["audio_rows"],
        keyframe_cond_rows=inputs["cond_anchor"],
        sigmas_video=inputs["sigmas_video"],
        sigmas_audio=inputs["sigmas_audio"],
        device=torch.device("cpu"),
        sampler=inputs["sampler"],
        noise_source=inputs["noise_source"],
        pins=inputs["pins"],
    )
    assert torch.equal(video[update][video_rows], video_held)
    assert torch.equal(audio_out[audio_update][audio_rows], audio_held)
    reference = _noise()
    sv, sa = pika_sigmas(12.0), pika_sigmas(3.0)
    rows_v, rows_a = inputs["video_rows"][update].clone(), inputs["audio_rows"][audio_update].clone()
    for i, call in enumerate(model.calls):
        torch.testing.assert_close(call["video_rows"][update], rows_v, rtol=0, atol=0)
        torch.testing.assert_close(call["audio_rows"][audio_update], rows_a, rtol=0, atol=0)
        x0_v = rows_v + sv[i] * call["video_out"][update].float()
        x0_a = rows_a + sa[i] * call["audio_out"][audio_update].float()
        x0_v[video_rows] = video_held
        x0_a[audio_rows] = audio_held
        eps = reference.draw(i, (x0_v if sv[i + 1] else None, x0_a if sa[i + 1] else None))
        rows_v = renoise_step(x0_v, eps[0], sigma_next=sv[i + 1])
        rows_a = renoise_step(x0_a, eps[1], sigma_next=sa[i + 1])
    torch.testing.assert_close(video[update], rows_v, rtol=0, atol=0)
    torch.testing.assert_close(audio_out[audio_update], rows_a, rtol=0, atol=0)


def test_pika_x0_pin_must_fit_its_rows():
    model = _RecordingModel()
    pipe = _step_pipeline(model)
    pipe._pika_spec = _spec()
    inputs = _plain_inputs(pipe)
    for held in (torch.zeros(5, 96), torch.zeros(6, 1)):
        with pytest.raises(ValueError, match="does not fit 6 rows"):
            minimax_h3_denoise_loop(
                model=model,
                positive=inputs["branch"],
                initial_video_rows=inputs["video_rows"],
                initial_audio_rows=inputs["audio_rows"],
                keyframe_cond_rows=inputs["cond_anchor"],
                sigmas_video=inputs["sigmas_video"],
                sigmas_audio=inputs["sigmas_audio"],
                device=torch.device("cpu"),
                sampler=inputs["sampler"],
                noise_source=inputs["noise_source"],
                pins=((torch.arange(6), held), None),
            )


@pytest.mark.parametrize("restore", [torch.tensor([0.0] * 6 + [0.5] * 6), torch.zeros(12, 1)])
def test_pika_edit_pins_take_only_binary_restore_masks(restore):
    pipe = _step_pipeline(_SegmentMeanModel())
    pipe._pika_spec = _spec()
    edit = {
        "video_edit_clean_rows": torch.zeros(12, 96),
        "video_edit_mask_rows": torch.ones(12),
        "video_edit_restore_mask_rows": restore,
    }
    with pytest.raises(RuntimeError, match="hold whole rows"):
        _plain_inputs(pipe, **edit)


def test_pika_refuses_real_latent_edits():
    pipe = _step_pipeline(_SegmentMeanModel())
    pipe._pika_spec = _spec()
    edit = {
        "video_edit_clean_rows": torch.zeros(12, 96),
        "video_edit_mask_rows": torch.tensor([1.0] * 6 + [0.0] * 6),
        "video_edit_restore_mask_rows": torch.ones(12),
    }
    with pytest.raises(RuntimeError, match="hold whole rows"):
        _plain_inputs(pipe, **edit)


def _pika_pipeline(adapter="ref2va"):
    from .test_minimax_h3_latent_cache import _pipeline

    pipeline, calls, _ = _pipeline()
    spec = _spec(adapter)
    pipeline._pika_spec = spec
    pipeline._resolve_sigma_positions = lambda _task, _sampling: (spec.base_schedule, spec.denoise_steps)
    return pipeline, calls


def _run_pika(pipeline, conditioning, extra, control_media=None):
    pipeline._prepare_request_inputs = lambda _prompt, sampling: pipeline._prepare_encoder_conditioning_inputs(
        conditioning, sampling, control_media=control_media
    )
    request = OmniDiffusionRequest(
        prompt="prompt", sampling_params=_sampling(extra_args=extra, seed=7), request_id="pika"
    )
    return pipeline.forward(DiffusionRequestBatch([request])).output


def test_pika_fl2va_serves_t2va_requests_under_the_release_contract():
    from .test_minimax_h3_latent_cache import _conditioning

    pipeline, calls = _pika_pipeline("fl2va")
    _run_pika(pipeline, _conditioning("t2va", 124), {"task": "t2va"})
    (call,) = calls
    assert call["task"] == "t2va" and call["sampler"] == RENOISE_SAMPLER and call["num_steps"] == 6
    assert (call["video_shift"], call["audio_shift"]) == (12.0, 3.0)
    with pytest.raises(OmniClientError, match="first/last-frame conditioning"):
        _run_pika(pipeline, _conditioning("fl2va", 124), {"task": "fl2va"})
    with pytest.raises(OmniClientError, match="fl2va adapter cannot serve task=ref2va$"):
        _run_pika(pipeline, _conditioning("ref2va", 124), {})
    assert len(calls) == 1


@pytest.mark.parametrize(("adapter", "task"), _ADAPTER_TASKS)
def test_pika_chains_continue_from_and_continue_into_under_its_contract(adapter, task):
    from vllm_omni.diffusion.models.minimax_h3.packed_tokens import minimax_h3_patchify_video_latent

    from .test_minimax_h3_latent_cache import _conditioning

    pipeline, calls = _pika_pipeline(adapter)
    chain = {"continuation_pin": "video"}
    _run_pika(pipeline, _conditioning(task, 124), {"latent_cache_key": "h0"})
    _run_pika(pipeline, _conditioning(task, 124), {"latent_cache_key": "h1", "continue_from": "h0", **chain})
    _run_pika(pipeline, _conditioning(task, 124), {"latent_cache_key": "h2", "continue_from": "h1", **chain})
    _run_pika(
        pipeline,
        _conditioning(task, 124),
        {"latent_cache_key": "h1b", "continue_from": "h0", "continue_into": "h2", **chain},
    )
    _run_pika(pipeline, _conditioning(task, 124), {"latent_cache_key": "h1n", "continue_from": "h0"})
    for call in calls:
        assert call["task"] == task and call["sampler"] == RENOISE_SAMPLER and call["num_steps"] == 6
        assert (call["video_shift"], call["audio_shift"]) == (12.0, 3.0)
    assert [call.get("temporal_offset") for call in calls] == [None, 170.0, 340.0, 170.0, 170.0]
    assert calls[1]["video_edit_clean_rows"] is not None and calls[1]["audio_edit_clean_rows"] is None
    assert [block["frame_index"] for block in calls[3]["guide_blocks"]] == [0, 102]
    unpinned = calls[4]
    assert unpinned.get("video_edit_clean_rows") is None and unpinned.get("audio_edit_clean_rows") is None
    assert [(block["kind"], block["frame_index"]) for block in unpinned["guide_blocks"]] == [("video_audio", 0)]
    prefix = pipeline._latent_clip_cache.get("h0").video[:, :, -7:]
    assert torch.equal(unpinned["visual_condition"], minimax_h3_patchify_video_latent(prefix, patch_size=(1, 2, 2)))
    assert pipeline._latent_clip_cache.get("h1n").start_frame == 102


@pytest.mark.parametrize(("adapter", "task"), _ADAPTER_TASKS)
def test_pika_continue_from_overlap_takes_the_adapter_condition_dtype(monkeypatch, adapter, task):
    from .test_minimax_h3_latent_cache import _clip, _conditioning

    pipeline, calls = _pika_pipeline(adapter)
    pipeline._latent_clip_cache.put("h0", _clip(124, fill=0.1))
    _run_pika(pipeline, _conditioning(task, 124), {"latent_cache_key": "h1", "continue_from": "h0"})
    (kwargs,) = calls
    anchored = []
    visual_anchor = PikaNoise.visual_anchor

    def record(noise, rows, shapes, *, dtype):
        anchored.append((rows, dtype))
        return visual_anchor(noise, rows, shapes, dtype=dtype)

    monkeypatch.setattr(PikaNoise, "visual_anchor", record)
    model = _SegmentMeanModel()
    pipeline.transformer = model
    pipeline._transformer_for_task = lambda _task: model
    pipeline._packed_batch_supported = lambda _transformer: True
    del pipeline.diffuse
    pipeline._cache_dit_runtime = None
    pipeline.diffuse(**kwargs)
    ((rows, dtype),) = anchored
    assert rows.dtype == torch.float32 and torch.equal(rows.cpu(), kwargs["visual_condition"].cpu())
    assert dtype == {"ref2va": torch.float32, "fl2va": torch.bfloat16}[adapter]


def test_pika_pinned_continue_from_hop_is_the_same_in_request_and_step_execution():
    from vllm_omni.diffusion.worker.utils import StepRequestState

    from .test_minimax_h3_latent_cache import _clip, _conditioning

    model = _SegmentMeanModel()
    pipeline, calls = _pika_pipeline()
    pipeline._latent_clip_cache.put("h0", _clip(124, fill=7.0))
    extra = {"continue_from": "h0", "continuation_pin": "video"}
    _run_pika(pipeline, _conditioning("ref2va", 124), {**extra, "latent_cache_key": "h1"})
    (kwargs,) = calls
    pipeline.transformer = model
    pipeline._transformer_for_task = lambda _task: model
    pipeline._packed_batch_supported = lambda _transformer: True
    pipeline.od_config.step_execution = True
    sampling = _sampling(num_inference_steps=6, extra_args={**extra, "latent_cache_key": "h1b"}, seed=7)
    state = StepRequestState(request_id="step", prompt="prompt", sampling=sampling)
    pipeline.prepare_encode(state)
    while not state.denoise_completed:
        assert pipeline.denoise_step(None, states=[state]) == {"step": None}
    branch = state.extra[pipeline_module._STEP_BRANCH]
    (rows, held), audio_pin = state.extra[pipeline_module._STEP_PINS]
    assert audio_pin is None and rows.numel() and torch.equal(state.latents[branch.update_mask][rows], held)
    shape = state.extra[pipeline_module._STEP_SHAPE]
    step_video, step_audio = pipeline._unpack_denoised_rows(
        branch,
        state.latents,
        state.extra[pipeline_module._STEP_AUDIO_ROWS],
        **{key: shape[key] for key in ("latent_t", "latent_h", "latent_w", "audio_t")},
    )
    del pipeline.diffuse
    pipeline._cache_dit_runtime = None
    video, audio = pipeline.diffuse(**kwargs)
    assert torch.equal(step_video, video) and torch.equal(step_audio, audio)


@pytest.mark.parametrize(
    "extra,next_start",
    [
        ({"continue_from": "h0", "continue_into": "h2", "continuation_pin": "video"}, 204),
        ({"continue_into": "h2"}, 102),
    ],
)
def test_pika_continue_into_request_holds_the_next_clip_head_on_its_last_latent_frames(extra, next_start):
    from vllm_omni.diffusion.models.minimax_h3.continuation import _video_t
    from vllm_omni.diffusion.models.minimax_h3.packed_tokens import minimax_h3_patchify_video_latent

    from .test_minimax_h3_continue_into import _random_clip
    from .test_minimax_h3_latent_cache import _conditioning

    pipeline, calls = _pika_pipeline()
    previous, following = _random_clip(124, 0, 4, overlap=0), _random_clip(124, next_start, 5)
    pipeline._latent_clip_cache.put("h0", previous)
    pipeline._latent_clip_cache.put("h2", following)
    _run_pika(pipeline, _conditioning("ref2va", 124), {**extra, "latent_cache_key": "h1"})
    (kwargs,) = calls
    model = _SegmentMeanModel()
    pipeline.transformer = model
    pipeline._transformer_for_task = lambda _task: model
    build, built = pipeline._build_denoise_inputs, []

    def capture(**inputs):
        built.append(build(**inputs))
        return built[-1]

    pipeline._build_denoise_inputs = capture
    del pipeline.diffuse
    pipeline._cache_dit_runtime = None
    video, _ = pipeline.diffuse(**kwargs)
    (inputs,) = built
    assert inputs["video_edit"] is None and inputs["audio_edit"] is None
    (rows, held), audio_pin = inputs["pins"]
    overlap_t = _video_t(following.overlap_frames)
    spans = [(kwargs["latent_t"] - overlap_t, following.video[:, :, :overlap_t])]
    if "continuation_pin" in extra:
        spans.insert(0, (0, previous.video[:, :, -overlap_t:]))
    tokens = kwargs["latent_h"] * kwargs["latent_w"] // 4
    expected = torch.cat([torch.arange(start * tokens, (start + overlap_t) * tokens) for start, _ in spans])
    clean = torch.cat([minimax_h3_patchify_video_latent(latents, patch_size=(1, 2, 2)) for _, latents in spans])
    assert audio_pin is None and torch.equal(rows, expected) and torch.equal(held, clean)
    assert torch.equal(minimax_h3_patchify_video_latent(video, patch_size=(1, 2, 2))[rows], held)


@pytest.mark.parametrize(
    "extra,match",
    [
        ({"long_video_mode": "continuation", "long_video": True}, "one window per request"),
        ({"long_video": True}, "one window per request"),
        ({"flow_shift": 6.0}, "flow_shift=12"),
        ({"keep_steps": 2}, "keep_steps"),
        ({"audio_mode": "lock_source"}, "audio_mode=native"),
    ],
)
def test_pika_pipeline_requests_refuse_other_sampling(extra, match):
    from .test_minimax_h3_latent_cache import _conditioning

    pipeline, calls = _pika_pipeline()
    with pytest.raises(OmniClientError, match=match):
        _run_pika(pipeline, _conditioning("ref2va", 124), extra)
    assert not calls


def _replication_worker(rank, rendezvous):
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        pipeline_module._dit_rank_world = lambda: (dist.group.WORLD, rank, 2)
        video, audio = _noise(42).initial_rows()
        pipeline_module._check_replicated_across_dit_ranks(
            pipeline_module._replication_fingerprint(video, audio), what="noise"
        )
        if rank == 1:
            video = video.clone()
            video[0, 0] = torch.nextafter(video[0, 0], torch.tensor(float("inf")))
        with pytest.raises(RuntimeError, match="noise differs across 2 DiT ranks"):
            pipeline_module._check_replicated_across_dit_ranks(
                pipeline_module._replication_fingerprint(video, audio), what="noise"
            )
    finally:
        dist.destroy_process_group()


def test_noise_replication_guard_refuses_ranks_whose_noise_differs(tmp_path):
    mp.spawn(_replication_worker, args=(str(tmp_path / "rendezvous"),), nprocs=2)


def _noise_failure_worker(rank, rendezvous):
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=20)
    )
    try:
        pipeline_module._dit_rank_world = lambda: (dist.group.WORLD, rank, 2)
        pipeline_module._dit_cpu_rank_world = lambda: (dist.group.WORLD, rank, 2)
        if rank == 1:

            def fail(self):
                raise RuntimeError("rank 1 could not allocate the initial noise")

            PikaNoise.initial_rows = fail
        pipe = _step_pipeline(_SegmentMeanModel())
        pipe._pika_spec = _spec()
        clean = torch.linspace(-1.001, 1.001, 6 * 96).reshape(6, 96)
        with pytest.raises(RuntimeError, match="rank 1 could not allocate the initial noise"):
            pipe._build_denoise_inputs(
                task="ref2va",
                text_embeddings=torch.ones(3, 8),
                text_tags=torch.ones(3, dtype=torch.long),
                seed=42,
                latent_t=2,
                latent_h=4,
                latent_w=6,
                audio_t=3,
                num_frames=22,
                num_steps=6,
                video_shift=12.0,
                audio_shift=3.0,
                base_schedule=pipe._pika_spec.base_schedule,
                visual_condition=clean,
                visual_condition_shape=(1, 4, 6),
                audio_condition=None,
                ref_audio_t=None,
                ref_blocks=[{"kind": "image", "latent_h": 4, "latent_w": 6}],
                precomputed_initial_noise=(torch.zeros(12, 96), torch.zeros(6, 32)),
                precomputed_visual_condition_noise=torch.zeros_like(clean),
            )
    finally:
        dist.destroy_process_group()


def test_a_rank_that_fails_building_the_initial_noise_fails_every_rank(tmp_path):
    mp.spawn(_noise_failure_worker, args=(str(tmp_path / "rendezvous"),), nprocs=2)
