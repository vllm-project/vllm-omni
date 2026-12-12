# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from vllm.lora.lora_weights import PackedLoRALayerWeights

from vllm_omni.diffusion.lora.manager import DiffusionLoRAManager
from vllm_omni.diffusion.models.minimax_h3 import lora as lora_module
from vllm_omni.diffusion.models.minimax_h3.lora import (
    TurboSpec,
    load_minimax_h3_turbo_lora,
    parse_turbo_filename,
)
from vllm_omni.errors import OmniClientError
from vllm_omni.lora.request import LoRARequest

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

_TINY_TARGET_DIMS = {
    "attn.to_q": (2, 3),
    "attn.to_k": (2, 3),
    "attn.to_v": (2, 3),
    "attn.to_out.0": (3, 2),
    "ff.net.0.proj": (2, 4),
    "ff.net.2": (2, 2),
}
_TINY_ADALN_TARGET_DIMS = {
    "adaln_proj.linear": (2, 6),
    "norm_out.linear": (2, 4),
}
_V1_2_EIGHT_STEP = "minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors"


@pytest.fixture(autouse=True)
def _use_tiny_h3_dimensions(monkeypatch):
    # CPU weight-layout tests do not need CUDA-backed pinned memory.
    monkeypatch.setattr("vllm.lora.lora_model.PIN_MEMORY", False)
    monkeypatch.setattr(lora_module, "_TURBO_TARGET_DIMS", _TINY_TARGET_DIMS)
    monkeypatch.setattr(lora_module, "_TURBO_ADALN_TARGET_DIMS", _TINY_ADALN_TARGET_DIMS)


def _request(path) -> LoRARequest:
    return LoRARequest(
        lora_name="turbo",
        lora_int_id=1,
        lora_path=str(path),
    )


def _write_tiny_turbo(
    path,
    *,
    alpha: str | None = "128",
    key_format: str = "minimax-h3-diffusers",
    omit_target: str | None = None,
    shape_overrides: dict[str, tuple[int, int]] | None = None,
    target_alpha: float | None = None,
    adaln_rank: int | None = None,
    adaln_alpha: float | None = None,
    omit_alpha: str | None = None,
) -> None:
    """Write a tiny Turbo artifact.

    ``target_alpha`` adds the per-target scalar alphas and ``adaln_rank`` the 51
    AdaLN pairs; together they give the ``8step_v1.2`` layout.
    """
    rank = 128
    tensors = {}
    overrides = shape_overrides or {}
    if adaln_rank is not None:
        for target in sorted(lora_module._TURBO_EXPECTED_ADALN_RAW_TARGETS):
            if target == omit_target:
                continue
            suffix = "norm_out.linear" if target == "norm_out.linear" else "adaln_proj.linear"
            input_dim, output_dim = _TINY_ADALN_TARGET_DIMS[suffix]
            a_name = f"{target}.lora_A.default.weight"
            b_name = f"{target}.lora_B.default.weight"
            tensors[a_name] = torch.ones(overrides.get(a_name, (adaln_rank, input_dim)))
            tensors[b_name] = torch.ones(overrides.get(b_name, (output_dim, adaln_rank)))
            if adaln_alpha is not None and target != omit_alpha:
                tensors[f"{target}.alpha"] = torch.tensor(float(adaln_alpha))
    target_suffixes = (
        "attn.to_q",
        "attn.to_k",
        "attn.to_v",
        "attn.to_out.0",
        "ff.net.0.proj",
        "ff.net.2",
    )
    for prefix, block_count in (
        ("transformer_blocks", 50),
        ("token_refiner.refiner_blocks", 2),
    ):
        for block_index in range(block_count):
            for suffix in target_suffixes:
                target = f"{prefix}.{block_index}.{suffix}"
                if target == omit_target:
                    continue
                input_dim, output_dim = _TINY_TARGET_DIMS[suffix]
                a_name = f"{target}.lora_A.default.weight"
                b_name = f"{target}.lora_B.default.weight"
                tensors[a_name] = torch.ones(overrides.get(a_name, (rank, input_dim)))
                if suffix == "ff.net.0.proj":
                    if b_name in overrides:
                        tensors[b_name] = torch.ones(overrides[b_name])
                    else:
                        tensors[b_name] = torch.cat(
                            (
                                torch.ones(output_dim // 2, rank),
                                torch.full((output_dim // 2, rank), 2.0),
                            ),
                            dim=0,
                        )
                else:
                    tensors[b_name] = torch.ones(overrides.get(b_name, (output_dim, rank)))
                if target_alpha is not None and target != omit_alpha:
                    tensors[f"{target}.alpha"] = torch.tensor(float(target_alpha))
    metadata = {"key_format": key_format}
    if alpha is not None:
        metadata["alpha"] = alpha
    save_file(tensors, str(path), metadata=metadata)


def _spec(filename: str = "minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors") -> TurboSpec:
    """Build the spec a loaded artifact of this name would carry."""
    spec = parse_turbo_filename(filename)
    assert spec is not None
    return spec


def test_h3_turbo_loads_through_legacy_lora_model_and_swaps_ffn(tmp_path):
    path = tmp_path / "minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors"
    _write_tiny_turbo(path)

    loaded = load_minimax_h3_turbo_lora(
        partition="fl2va",
        lora_request=_request(path),
        lora_path=path,
        dtype=torch.float32,
    )

    assert loaded is not None
    lora_model, peft_helper, spec = loaded
    assert peft_helper.r == 128
    assert peft_helper.lora_alpha == 128
    assert spec.denoise_steps == 4
    assert spec.sigma_points == 5
    assert spec.task_family == "fl2v"
    assert len(lora_model.loras) == 312
    assert "blocks.0.attn.to_q" in lora_model.loras
    assert "blocks.0.mlp.fc1" in lora_model.loras
    fc1 = lora_model.get_lora("blocks.0.mlp.fc1")
    assert isinstance(fc1, PackedLoRALayerWeights)
    assert len(fc1.lora_a) == 2
    assert len(fc1.lora_b) == 2
    torch.testing.assert_close(fc1.lora_a[0], torch.ones(128, 2))
    torch.testing.assert_close(fc1.lora_a[1], torch.ones(128, 2))
    torch.testing.assert_close(fc1.lora_b[0], torch.full((2, 128), 2.0))
    torch.testing.assert_close(fc1.lora_b[1], torch.ones(2, 128))


@pytest.mark.parametrize(
    ("tensor_suffix", "bad_shape"),
    [
        ("attn.to_q.lora_A.default.weight", (128, 1)),
        ("attn.to_q.lora_A.default.weight", (128, 3)),
        ("attn.to_q.lora_B.default.weight", (2, 128)),
        ("attn.to_q.lora_B.default.weight", (4, 128)),
    ],
)
def test_h3_turbo_rejects_under_and_oversized_global_shapes(tmp_path, tensor_suffix, bad_shape):
    path = tmp_path / "minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors"
    tensor_name = f"transformer_blocks.0.{tensor_suffix}"
    _write_tiny_turbo(path, shape_overrides={tensor_name: bad_shape})

    with pytest.raises(ValueError, match="invalid global shape"):
        load_minimax_h3_turbo_lora(
            partition="fl2va",
            lora_request=_request(path),
            lora_path=path,
            dtype=torch.float32,
        )


def test_legacy_manager_uses_the_h3_model_loader_without_changing_its_interface(tmp_path):
    path = tmp_path / "minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors"
    _write_tiny_turbo(path)

    class _Pipeline:
        def _load_diffusion_lora_adapter(self, **kwargs):
            lora_model, peft_helper, _spec_unused = load_minimax_h3_turbo_lora(partition="fl2va", **kwargs)
            return lora_model, peft_helper

    manager = object.__new__(DiffusionLoRAManager)
    manager.pipeline = _Pipeline()
    manager.dtype = torch.float32
    manager._expected_lora_modules = {"to_q", "fc1"}

    lora_model, peft_helper = manager._load_adapter(_request(path))

    assert lora_model.id == 1
    assert peft_helper.lora_alpha == 128
    assert len(lora_model.loras) == 312
    assert "blocks.0.attn.to_q" in lora_model.loras
    assert "blocks.0.mlp.fc1" in lora_model.loras


def test_h3_turbo_honours_the_declared_alpha_and_task_family(tmp_path):
    """Alpha comes from the artifact; the family decides which server serves it."""

    eight_step_alpha = tmp_path / "alpha8" / "minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors"
    eight_step_alpha.parent.mkdir()
    _write_tiny_turbo(eight_step_alpha, alpha="8")
    loaded = load_minimax_h3_turbo_lora(
        partition="fl2va",
        lora_request=_request(eight_step_alpha),
        lora_path=eight_step_alpha,
        dtype=torch.float32,
    )
    assert loaded is not None
    _, peft_helper, spec = loaded
    # The eight-step artifact is a 1/16-strength adapter; pinning alpha to the
    # four-step value would over-drive it by 16x.
    assert peft_helper.lora_alpha == 8
    assert spec.alpha == 8
    assert spec.sigma_points == 9

    valid = tmp_path / "valid" / "minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors"
    valid.parent.mkdir()
    _write_tiny_turbo(valid)
    with pytest.raises(ValueError, match="Ref2VA-only server cannot serve it"):
        load_minimax_h3_turbo_lora(
            partition="ref2va",
            lora_request=_request(valid),
            lora_path=valid,
            dtype=torch.float32,
        )


@pytest.mark.parametrize("partition", ["fl2va", "combined"])
def test_h3_turbo_ref2v_artifact_needs_a_ref2va_only_server(tmp_path, partition):
    """A combined server routes ref2va to ``transformers_ref``, which the
    adapter cannot bind to: the LoRA target pattern only injects into
    ``transformer``. Admitting it there would run an undistilled DiT on the
    artifact's few-step schedule with no error anywhere."""

    path = tmp_path / "minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors"
    _write_tiny_turbo(path)

    with pytest.raises(ValueError, match="start the server with --task-type ref2va"):
        load_minimax_h3_turbo_lora(
            partition=partition,
            lora_request=_request(path),
            lora_path=path,
            dtype=torch.float32,
        )


def test_h3_turbo_ref2v_artifact_loads_on_a_ref2va_server(tmp_path):
    path = tmp_path / "minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors"
    _write_tiny_turbo(path)

    loaded = load_minimax_h3_turbo_lora(
        partition="ref2va",
        lora_request=_request(path),
        lora_path=path,
        dtype=torch.float32,
    )

    assert loaded is not None
    spec = loaded[2]
    assert spec.task_family == "ref2v"
    assert spec.supported_tasks == frozenset({"ref2va"})
    assert spec.sigma_points == 9


def test_h3_turbo_v1_2_eight_step_serves_ref2va_on_a_ref2va_server(tmp_path):
    path = tmp_path / _V1_2_EIGHT_STEP
    _write_tiny_turbo(path, target_alpha=128.0, adaln_rank=16, adaln_alpha=16.0)

    loaded = load_minimax_h3_turbo_lora(
        partition="ref2va",
        lora_request=_request(path),
        lora_path=path,
        dtype=torch.float32,
    )

    assert loaded is not None
    spec = loaded[2]
    assert spec.task_family == "fl2v"
    assert spec.supported_tasks == frozenset({"ref2va"})


@pytest.mark.parametrize("partition", ["fl2va", "combined"])
def test_h3_turbo_v1_2_eight_step_serves_no_ref2va_off_the_ref2va_base(tmp_path, partition):
    path = tmp_path / _V1_2_EIGHT_STEP
    _write_tiny_turbo(path, target_alpha=128.0, adaln_rank=16, adaln_alpha=16.0)

    loaded = load_minimax_h3_turbo_lora(
        partition=partition,
        lora_request=_request(path),
        lora_path=path,
        dtype=torch.float32,
    )

    assert loaded is not None
    assert loaded[2].supported_tasks == frozenset({"t2va", "fl2va"})


@pytest.mark.parametrize(
    "offload_mode",
    [
        "model-level CPU offload (--enable-cpu-offload)",
        "layerwise offload (--enable-layerwise-offload)",
    ],
)
def test_h3_turbo_rejects_offload_modes(tmp_path, offload_mode):
    path = tmp_path / "minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors"
    _write_tiny_turbo(path)

    with pytest.raises(ValueError, match="does not support"):
        load_minimax_h3_turbo_lora(
            partition="fl2va",
            lora_request=_request(path),
            lora_path=path,
            dtype=torch.float32,
            unsupported_offload_mode=offload_mode,
        )


@pytest.mark.parametrize(
    "sibling",
    ["minimax_h3_t2va_flashgen_4step_v1.0_768p_bf16.safetensors", "unrelated.safetensors"],
)
def test_pipeline_turbo_directory_ignores_other_format_files(tmp_path, sibling):
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline

    path = tmp_path / _spec().filename
    _write_tiny_turbo(path)
    # A different format's file must not be opened before the selected Turbo.
    (tmp_path / sibling).write_bytes(b"invalid safetensors header")
    pipeline = object.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.partition = "fl2va"
    pipeline._turbo_lora_specs = {}
    pipeline._native_lora_specs = {}

    loaded = pipeline._load_diffusion_lora_adapter(
        lora_request=_request(tmp_path),
        lora_path=tmp_path,
        dtype=torch.float32,
    )

    assert loaded is not None
    assert len(loaded[0].loras) == 312
    assert pipeline._turbo_lora_specs[1].filename == path.name
    assert pipeline._native_lora_specs == {}


def test_h3_turbo_allows_distributed_layerwise_offload(monkeypatch):
    """DLO keeps the LoRA buffers resident, so it is not an unsupported mode."""

    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline
    from vllm_omni.diffusion.models.minimax_h3 import (
        pipeline_minimax_h3 as pipeline_module,
    )

    pipeline = object.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.partition = "fl2va"
    pipeline._turbo_lora_specs = {}
    pipeline._native_lora_specs = {}
    pipeline.od_config = SimpleNamespace(
        enable_cpu_offload=False,
        enable_layerwise_offload=False,
        enable_distributed_layerwise_offload=True,
    )
    captured = {}
    spec = _spec()

    def load_turbo(**kwargs):
        captured.update(kwargs)
        return object(), object(), spec

    monkeypatch.setattr(pipeline_module, "load_minimax_h3_turbo_lora", load_turbo)
    loaded = pipeline._load_diffusion_lora_adapter(
        lora_request=_request("turbo"),
        lora_path="turbo",
        dtype=torch.bfloat16,
    )

    assert loaded is not None
    assert captured["unsupported_offload_mode"] is None
    # The pipeline passes its own partition through and keeps the spec that
    # decides the request contract.
    assert captured["partition"] == "fl2va"
    assert pipeline._turbo_lora_specs == {1: spec}


@pytest.mark.parametrize(
    ("mode", "components", "expected_mode"),
    [
        ("module", ["text_encoder"], None),
        ("layer", ["text_encoder"], None),
        ("module", ["dit"], "model-level CPU offload"),
        ("layer", ["dit"], "layerwise offload"),
    ],
)
def test_h3_turbo_offload_compatibility_follows_dit_selection(
    monkeypatch,
    mode,
    components,
    expected_mode,
):
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as pipeline_module

    pipeline = object.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.partition = "fl2va"
    pipeline._turbo_lora_specs = {}
    pipeline._native_lora_specs = {}
    pipeline.od_config = SimpleNamespace(
        diffusion_offload_config={"mode": mode, "components": components},
        enable_cpu_offload=False,
        enable_layerwise_offload=False,
        enable_distributed_layerwise_offload=False,
        dlo_use_allgather=True,
        dlo_resident_layers=0,
        pin_cpu_memory=True,
    )
    captured = {}
    spec = _spec()

    def load_turbo(**kwargs):
        captured.update(kwargs)
        return object(), object(), spec

    monkeypatch.setattr(pipeline_module, "load_minimax_h3_turbo_lora", load_turbo)

    assert pipeline._load_diffusion_lora_adapter(
        lora_request=_request("turbo"),
        lora_path="turbo",
        dtype=torch.bfloat16,
    )
    assert captured["unsupported_offload_mode"] == expected_mode


def test_h3_turbo_uses_the_reference_alpha_when_the_artifact_declares_none(tmp_path):
    """``4step_v0.1`` ships no alpha. LightX2V's reference script applies
    ``scale * alpha / rank`` with alpha defaulting to 8, so the fallback must be
    8; alpha == rank would drive the adapter 16x too strongly."""

    path = tmp_path / "minimax_h3_fl2v_turbo_4step_v0.1.safetensors"
    _write_tiny_turbo(path, alpha=None)

    loaded = load_minimax_h3_turbo_lora(
        partition="fl2va",
        lora_request=_request(path),
        lora_path=path,
        dtype=torch.float32,
    )

    assert loaded is not None
    _, peft_helper, spec = loaded
    assert spec.alpha == 8
    assert peft_helper.lora_alpha == 8
    assert spec.alpha / spec.rank == 0.0625


def test_h3_turbo_declines_the_comfyui_export(tmp_path):
    """The ComfyUI exports fuse Q/K/V, so they are not this loader's format."""

    path = tmp_path / "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"
    _write_tiny_turbo(path)

    assert (
        load_minimax_h3_turbo_lora(
            partition="fl2va",
            lora_request=_request(path),
            lora_path=path,
            dtype=torch.float32,
        )
        is None
    )


def test_h3_turbo_accepts_every_published_artifact_name(tmp_path):
    """Each published filename loads and carries its own sampler contract."""

    for index, (name, steps, shift) in enumerate(
        (
            ("minimax_h3_fl2v_turbo_4step_v0.1.safetensors", 4, 12.0),
            ("minimax_h3_fl2v_turbo_4step_v1.1_768p_bf16.safetensors", 4, 6.0),
            ("minimax_h3_fl2v_turbo_8step_v1.0_bf16.safetensors", 8, 12.0),
            ("minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors", 8, 6.0),
        )
    ):
        directory = tmp_path / f"artifact{index}"
        directory.mkdir()
        path = directory / name
        _write_tiny_turbo(path)
        loaded = load_minimax_h3_turbo_lora(
            partition="fl2va",
            lora_request=_request(path),
            lora_path=path,
            dtype=torch.float32,
        )
        assert loaded is not None, name
        spec = loaded[2]
        assert spec.denoise_steps == steps
        assert spec.sigma_points == steps + 1
        assert spec.video_shift == shift


def test_h3_turbo_directory_with_several_artifacts_is_ambiguous(tmp_path):
    _write_tiny_turbo(tmp_path / "minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors")
    _write_tiny_turbo(tmp_path / "minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors")

    with pytest.raises(ValueError, match="point --lora-path at one file"):
        load_minimax_h3_turbo_lora(
            partition="fl2va",
            lora_request=_request(tmp_path),
            lora_path=tmp_path,
            dtype=torch.float32,
        )


def test_h3_turbo_rejects_a_truncated_declared_artifact(tmp_path):
    path = tmp_path / "minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors"
    _write_tiny_turbo(path, omit_target="transformer_blocks.49.ff.net.2")

    with pytest.raises(ValueError, match="target set does not match"):
        load_minimax_h3_turbo_lora(
            partition="fl2va",
            lora_request=_request(path),
            lora_path=path,
            dtype=torch.float32,
        )


def test_non_h3_checkpoint_falls_back_to_the_generic_peft_loader(tmp_path):
    path = tmp_path / "other.safetensors"
    _write_tiny_turbo(path, key_format="other")

    assert (
        load_minimax_h3_turbo_lora(
            partition="fl2va",
            lora_request=_request(path),
            lora_path=path,
            dtype=torch.float32,
        )
        is None
    )

    declared = tmp_path / "minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors"
    _write_tiny_turbo(declared, key_format="other")
    with pytest.raises(ValueError, match="expected 'minimax-h3-diffusers'"):
        load_minimax_h3_turbo_lora(
            partition="fl2va",
            lora_request=_request(declared),
            lora_path=declared,
            dtype=torch.float32,
        )


def test_only_an_active_recognized_turbo_adapter_restricts_ref2va(monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline
    from vllm_omni.diffusion.models.minimax_h3 import (
        pipeline_minimax_h3 as pipeline_module,
    )

    pipeline = object.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.partition = "combined"
    pipeline.supported_tasks = frozenset({"t2va", "fl2va", "ref2va"})
    pipeline._turbo_lora_specs = {}
    pipeline._native_lora_specs = {}
    request = _request("generic-peft")
    pipeline.transformer = torch.nn.Module()

    def load():
        return pipeline._load_diffusion_lora_adapter(
            lora_request=request,
            lora_path=request.lora_path,
            dtype=torch.float32,
        )

    def resolve(scale):
        sampling = SimpleNamespace(lora_request=request, lora_scale=scale)
        return pipeline._resolve_task(
            "ref2va",
            {},
            turbo_spec=pipeline._active_turbo_spec(sampling),
        )

    recognized = (object(), object(), _spec())
    monkeypatch.setattr(pipeline_module, "load_minimax_h3_turbo_lora", lambda **_: recognized)
    assert load() == recognized[:2]
    assert resolve(0.0) == "ref2va"
    with pytest.raises(OmniClientError, match="serves"):
        resolve(1.0)

    # Simulate manager eviction followed by a generic PEFT adapter reusing the
    # same client-supplied ID. A real reload must replace the stale kind.
    monkeypatch.setattr(pipeline_module, "load_minimax_h3_turbo_lora", lambda **_: None)
    assert load() is None
    assert resolve(1.0) == "ref2va"


def test_h3_turbo_requires_all_loaded_targets_to_bind():
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline

    pipeline = object.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline._turbo_lora_specs = {1: _spec()}
    lora_model = SimpleNamespace(id=1, loras={"to_q": object(), "to_k": object()})

    pipeline._validate_diffusion_lora_binding(
        lora_model=lora_model,
        bound_lora_names=frozenset(lora_model.loras),
    )
    with pytest.raises(ValueError, match="bound=1/2"):
        pipeline._validate_diffusion_lora_binding(
            lora_model=lora_model,
            bound_lora_names=frozenset({"to_q"}),
        )


@pytest.mark.parametrize(
    ("num_inference_steps", "extra_args", "error"),
    [
        (None, {"flow_shift": 6.0, "audio_flow_shift": 3.0}, "num_inference_steps=4"),
        (5, {"flow_shift": 6.0, "audio_flow_shift": 3.0}, "num_inference_steps=4"),
        ("5", {"flow_shift": 6.0, "audio_flow_shift": 3.0}, "num_inference_steps=4"),
        (4, {"flow_shift": 7.0, "audio_flow_shift": 3.0}, "flow_shift=6"),
        (4, {"flow_shift": "bad", "audio_flow_shift": 3.0}, "flow_shift=6"),
        (4, {"flow_shift": 6.0, "audio_flow_shift": 4.0}, "audio_flow_shift=3"),
        (4, {"flow_shift": 6.0, "audio_flow_shift": []}, "audio_flow_shift=3"),
    ],
)
def test_h3_turbo_rejects_unsupported_sampling(num_inference_steps, extra_args, error):
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline

    pipeline = object.__new__(MiniMaxH3Pipeline)
    pipeline.default_video_shift = 12.0
    pipeline.default_audio_shift = 3.0
    sampling = SimpleNamespace(
        num_inference_steps=num_inference_steps,
        extra_args=extra_args,
    )

    with pytest.raises(OmniClientError, match=error):
        pipeline._validate_turbo_sampling(sampling, _spec())


def test_h3_turbo_accepts_four_steps_for_four_nfe():
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline

    pipeline = object.__new__(MiniMaxH3Pipeline)
    pipeline.default_video_shift = 12.0
    pipeline.default_audio_shift = 3.0
    pipeline._validate_turbo_sampling(
        SimpleNamespace(
            num_inference_steps=4,
            extra_args={"flow_shift": 6.0, "audio_flow_shift": 3.0},
        ),
        _spec(),
    )


@pytest.mark.parametrize("turbo_scale", [0.0, 0.7, 1.0])
def test_h3_finds_turbo_in_composition(turbo_scale):
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline

    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    spec = _spec()
    pipeline._turbo_lora_specs = {2: spec}
    pipeline._native_lora_specs = {}
    first = _request("swap")
    first.lora_int_id = 1
    turbo = _request("turbo")
    turbo.lora_int_id = 2
    sampling = SimpleNamespace(lora_request=[first, turbo], lora_scale=[1.0, turbo_scale])
    assert pipeline._active_turbo_spec(sampling) is (spec if turbo_scale else None)
    sampling.lora_request.reverse()
    sampling.lora_scale.reverse()
    assert pipeline._active_turbo_spec(sampling) is (spec if turbo_scale else None)


def _load_v1_2(tmp_path, **kwargs):
    path = tmp_path / _V1_2_EIGHT_STEP
    _write_tiny_turbo(path, **{"target_alpha": 128.0, "adaln_rank": 16, "adaln_alpha": 16.0, **kwargs})
    return load_minimax_h3_turbo_lora(
        partition="fl2va",
        lora_request=_request(path),
        lora_path=path,
        dtype=torch.float32,
    )


def test_h3_turbo_loads_the_eight_step_v1_2_layout(tmp_path):
    """``8step_v1.2`` adds per-target alphas and 51 lower-rank AdaLN pairs."""
    import regex as re

    loaded = _load_v1_2(tmp_path)

    assert loaded is not None
    lora_model, peft_helper, spec = loaded
    assert spec.denoise_steps == 8
    assert spec.alpha == 128
    assert peft_helper.r == 128
    assert len(lora_model.loras) == 312 + 51
    # The AdaLN pairs keep their own rank and scaling; the others keep theirs.
    for name in ("blocks.0.adaln_proj.linear", "blocks.49.adaln_proj.linear", "final_layer.adaln_proj.linear"):
        weights = lora_model.get_lora(name)
        assert (weights.rank, weights.lora_alpha, weights.scaling) == (16, 16.0, 1.0)
        assert weights.lora_a.shape[0] == 16
        assert weights.lora_b.shape[1] == 16
    assert lora_model.get_lora("final_layer.adaln_proj.linear").lora_b.shape[0] == 4
    to_q = lora_model.get_lora("blocks.0.attn.to_q")
    assert (to_q.rank, to_q.scaling) == (128, 1.0)

    pattern = peft_helper.target_modules
    assert re.search(pattern, "transformer.blocks.7.adaln_proj.linear")
    assert re.search(pattern, "transformer.final_layer.adaln_proj.linear")
    assert re.search(pattern, "transformer.blocks.7.attn.to_q")
    assert re.search(pattern, "transformer.token_refiner.blocks.0.mlp.fc2")
    # Anchored on both ends, and the token refiner has no AdaLN pair.
    assert re.search(pattern, "transformer.token_refiner.blocks.0.adaln_proj.linear") is None
    assert re.search(pattern, "transformer.blocks.7.adaln_proj.linear.base_layer") is None
    assert re.search(pattern, "transformer.blocks.7.attn.to_q.base_layer") is None
    assert re.search(pattern, "transformer.controlnet.blocks.0.adaln_proj.linear") is None


def test_h3_turbo_v1_1_eight_step_and_v1_3_four_step_use_the_768p_default_flow_shift():
    v11 = _spec("minimax_h3_fl2v_turbo_8step_v1.1_768p_bf16.safetensors")
    v13 = _spec("minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors")
    assert (v11.denoise_steps, v11.video_shift, v11.audio_shift) == (8, 6.0, 3.0)
    assert (v13.denoise_steps, v13.video_shift, v13.audio_shift) == (4, 6.0, 3.0)
    assert _spec("minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors").video_shift == 12.0
    assert _spec("minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors").video_shift == 6.0
    assert _spec("minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16.safetensors").video_shift == 6.0


def test_h3_turbo_eight_step_v1_2_runs_at_the_base_flow_shift():
    """LightX2V's reference configs run this 768p artifact at shift 12, not 6."""
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline

    spec = _spec(_V1_2_EIGHT_STEP)
    assert spec.video_shift == 12.0
    assert spec.audio_shift == 3.0
    # The other 768p artifacts keep the rule their name implies.
    assert _spec("minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors").video_shift == 6.0
    assert _spec("minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16.safetensors").video_shift == 6.0

    pipeline = object.__new__(MiniMaxH3Pipeline)
    pipeline.default_video_shift = 12.0
    pipeline.default_audio_shift = 3.0
    pipeline._validate_turbo_sampling(
        SimpleNamespace(num_inference_steps=8, extra_args={"flow_shift": 12.0, "audio_flow_shift": 3.0}),
        spec,
    )
    pipeline._validate_turbo_sampling(SimpleNamespace(num_inference_steps=8, extra_args={}), spec)
    with pytest.raises(OmniClientError, match="requires flow_shift=12"):
        pipeline._validate_turbo_sampling(
            SimpleNamespace(num_inference_steps=8, extra_args={"flow_shift": 6.0, "audio_flow_shift": 3.0}),
            spec,
        )


def test_h3_turbo_artifacts_without_adaln_pairs_leave_the_projections_unwrapped(tmp_path):
    import regex as re

    path = tmp_path / "minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors"
    _write_tiny_turbo(path, alpha="8")
    loaded = load_minimax_h3_turbo_lora(
        partition="fl2va",
        lora_request=_request(path),
        lora_path=path,
        dtype=torch.float32,
    )

    assert loaded is not None
    lora_model, peft_helper, _ = loaded
    assert len(lora_model.loras) == 312
    assert peft_helper.target_modules == lora_module._TURBO_TARGET_PATTERN
    assert re.search(peft_helper.target_modules, "transformer.blocks.7.adaln_proj.linear") is None
    assert re.search(peft_helper.target_modules, "transformer.final_layer.adaln_proj.linear") is None


def test_h3_turbo_adaln_pairs_scale_by_their_own_alpha_and_rank(tmp_path):
    """The manager folds each module's scaling into B, so it must be per module."""
    path = tmp_path / _V1_2_EIGHT_STEP
    _write_tiny_turbo(path, alpha="64", target_alpha=64.0, adaln_rank=4, adaln_alpha=1.0)

    class _Pipeline:
        def _load_diffusion_lora_adapter(self, **kwargs):
            lora_model, peft_helper, _spec_unused = load_minimax_h3_turbo_lora(partition="fl2va", **kwargs)
            return lora_model, peft_helper

    manager = object.__new__(DiffusionLoRAManager)
    manager.pipeline = _Pipeline()
    manager.dtype = torch.float32
    manager.lora_application = "runtime"
    manager._expected_lora_modules = {"to_q", "fc1", "linear"}

    lora_model, peft_helper = manager._load_adapter(_request(path))

    assert peft_helper.lora_alpha == 64
    adaln = lora_model.get_lora("blocks.3.adaln_proj.linear")
    assert adaln.rank == 4
    torch.testing.assert_close(adaln.lora_b, torch.full((6, 4), 1.0 / 4))
    final = lora_model.get_lora("final_layer.adaln_proj.linear")
    torch.testing.assert_close(final.lora_b, torch.full((4, 4), 1.0 / 4))
    torch.testing.assert_close(lora_model.get_lora("blocks.3.attn.to_q").lora_b, torch.full((3, 128), 64.0 / 128))


def test_h3_turbo_per_target_alpha_stands_in_for_missing_metadata(tmp_path):
    loaded = _load_v1_2(tmp_path, alpha=None, target_alpha=32.0)

    assert loaded is not None
    lora_model, peft_helper, spec = loaded
    assert spec.alpha == 32
    assert peft_helper.lora_alpha == 32
    assert lora_model.get_lora("blocks.0.attn.to_q").scaling == 32 / 128


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"adaln_rank": None}, r"target set does not match.*missing=51\b"),
        ({"omit_target": "transformer_blocks.49.adaln_proj.linear"}, "target set does not match"),
        ({"omit_target": "norm_out.linear"}, "target set does not match"),
        ({"target_alpha": None, "adaln_alpha": None}, "need per-target alpha tensors"),
        ({"omit_alpha": "transformer_blocks.3.attn.to_q"}, "per-target alphas do not match"),
        ({"omit_alpha": "norm_out.linear"}, "per-target alphas do not match"),
        ({"alpha": "8"}, "in its metadata"),
        ({"adaln_alpha": 0.0}, "must be a positive number"),
        (
            {"shape_overrides": {"transformer_blocks.0.adaln_proj.linear.lora_B.default.weight": (6, 8)}},
            "disagree on their rank",
        ),
        (
            {"shape_overrides": {"transformer_blocks.0.adaln_proj.linear.lora_A.default.weight": (16, 3)}},
            "invalid global shape",
        ),
        (
            {"shape_overrides": {"norm_out.linear.lora_B.default.weight": (6, 16)}},
            "invalid global shape",
        ),
        (
            # Above the rank the manager's buffers are sized for.
            {"adaln_rank": 256, "adaln_alpha": 256.0},
            "invalid global shape",
        ),
    ],
)
def test_h3_turbo_rejects_inconsistent_adaln_and_alpha_tensors(tmp_path, kwargs, message):
    with pytest.raises(ValueError, match=message):
        _load_v1_2(tmp_path, **kwargs)


def test_h3_turbo_rejects_alpha_tensors_that_differ_across_the_rank_128_pairs(tmp_path):
    path = tmp_path / _V1_2_EIGHT_STEP
    _write_tiny_turbo(path, target_alpha=128.0, adaln_rank=16, adaln_alpha=16.0)
    from safetensors.torch import load_file

    tensors = load_file(str(path))
    tensors["transformer_blocks.5.ff.net.2.alpha"] = torch.tensor(8.0)
    save_file(tensors, str(path), metadata={"key_format": "minimax-h3-diffusers", "alpha": "128"})

    with pytest.raises(ValueError, match="must share one alpha"):
        load_minimax_h3_turbo_lora(
            partition="fl2va",
            lora_request=_request(path),
            lora_path=path,
            dtype=torch.float32,
        )


@pytest.mark.parametrize("with_adaln", [False, True])
def test_h3_turbo_binds_the_adaln_projections_only_for_artifacts_that_carry_them(monkeypatch, with_adaln):
    from vllm.lora.layers import BaseLayerWithLoRA
    from vllm.lora.peft_helper import PEFTHelper

    from vllm_omni.lora import manager as manager_module

    class _StubLoRALayer(BaseLayerWithLoRA):
        def __init__(self, base_layer):
            super().__init__()
            self.base_layer = base_layer

    def _block() -> torch.nn.Module:
        block = torch.nn.Module()
        block.attn = torch.nn.Module()
        block.attn.out_proj = torch.nn.Linear(2, 2)
        block.mlp = torch.nn.Module()
        block.mlp.fc2 = torch.nn.Linear(2, 2)
        block.adaln_proj = torch.nn.Module()
        block.adaln_proj.linear = torch.nn.Linear(2, 2)
        return block

    transformer = torch.nn.Module()
    transformer.blocks = torch.nn.ModuleList([_block() for _ in range(50)])
    transformer.final_layer = torch.nn.Module()
    transformer.final_layer.adaln_proj = torch.nn.Module()
    transformer.final_layer.adaln_proj.linear = torch.nn.Linear(2, 2)
    pipeline = torch.nn.Module()
    pipeline.transformer = transformer

    monkeypatch.setattr(manager_module, "from_layer", lambda *, layer, **_: _StubLoRALayer(layer))

    manager = object.__new__(DiffusionLoRAManager)
    manager.pipeline = pipeline
    manager.dtype = torch.float32
    manager.max_cached_adapters = 1
    manager._lora_modules = {}
    manager._max_lora_rank = 128
    manager._resident_lora_device = None

    pattern = lora_module._TURBO_ADALN_TARGET_PATTERN if with_adaln else lora_module._TURBO_TARGET_PATTERN
    manager._replace_layers_with_lora(PEFTHelper.from_dict({"r": 128, "lora_alpha": 128, "target_modules": pattern}))

    adaln = {name for name in manager._lora_modules if name.endswith("adaln_proj.linear")}
    expected = {f"transformer.blocks.{index}.adaln_proj.linear" for index in range(50)}
    expected.add("transformer.final_layer.adaln_proj.linear")
    assert adaln == (expected if with_adaln else set())
    assert "transformer.blocks.0.attn.out_proj" in manager._lora_modules
    assert "transformer.blocks.49.mlp.fc2" in manager._lora_modules


def test_h3_turbo_loads_the_sla_artifact_as_a_turbo_adapter(tmp_path, caplog):
    """Turbo-SLA has the ordinary 624-tensor layout; only its name is new."""
    path = tmp_path / "minimax_h3_fl2v_turbo_4step_v0.1_768p_sla_bf16.safetensors"
    _write_tiny_turbo(path)

    with caplog.at_level("INFO", logger=lora_module.logger.name):
        loaded = load_minimax_h3_turbo_lora(
            partition="fl2va",
            lora_request=_request(path),
            lora_path=path,
            dtype=torch.float32,
        )

    assert loaded is not None
    lora_model, peft_helper, spec = loaded
    assert len(lora_model.loras) == 312
    assert peft_helper.lora_alpha == 128
    assert (spec.denoise_steps, spec.video_shift, spec.attention_sparsity) == (4, 6.0, 0.85)
    assert spec.supported_tasks == frozenset({"t2va", "fl2va"})
    assert "85% block-sparse attention" in caplog.text


def test_h3_turbo_sla_requests_follow_the_four_step_768p_contract():
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline

    spec = _spec("minimax_h3_fl2v_turbo_4step_v0.1_768p_sla_bf16.safetensors")
    pipeline = object.__new__(MiniMaxH3Pipeline)
    pipeline.default_video_shift = 12.0
    pipeline.default_audio_shift = 3.0
    pipeline._validate_turbo_sampling(
        SimpleNamespace(num_inference_steps=4, extra_args={"flow_shift": 6.0, "audio_flow_shift": 3.0}),
        spec,
    )
    with pytest.raises(OmniClientError, match="requires flow_shift=6"):
        pipeline._validate_turbo_sampling(
            SimpleNamespace(num_inference_steps=4, extra_args={"flow_shift": 12.0, "audio_flow_shift": 3.0}),
            spec,
        )
