# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""FastH3 Trim checkpoint, serving and NPU communication contracts."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.data import (
    AttentionConfig,
    AttentionSpec,
    DiffusionParallelConfig,
    OmniDiffusionConfig,
)
from vllm_omni.diffusion.models.minimax_h3 import fasth3_checkpoint, pipeline_minimax_h3
from vllm_omni.diffusion.models.minimax_h3.fasth3 import _resolve_native_target
from vllm_omni.diffusion.models.minimax_h3.fasth3_checkpoint import (
    FASTH3_TRIM_MODEL_ID,
    FASTH3_V2_MODEL_ID,
    FastH3CheckpointSpec,
    FastH3OmniCheckpointSpec,
    FastH3TrimCheckpointSpec,
)
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import (
    MiniMaxH3AdalnProj,
    MiniMaxH3DiTArchConfig,
)
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import (
    MiniMaxH3DiTModel,
    MiniMaxH3FinalLayer,
)
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from vllm_omni.diffusion.models.minimax_h3.variant import FASTH3_TRIM, FASTH3_V2
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.lora.request import LoRARequest

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

_TRIM_GEOMETRY = {
    "_class_name": "MiniMaxH3Transformer3DModel",
    "hidden_size": 5376,
    "num_attention_heads": 56,
    "attention_head_dim": 128,
    "ffn_dim": 14336,
    "in_channels": 24,
    "audio_in_channels": 32,
    "text_dim": 5120,
    "time_embed_hidden_dim": 5376,
    "time_embed_dim": 2688,
    "freq_dim": 256,
    "rope_freq_dim": 16,
    "num_refiner_layers": 2,
}


@pytest.fixture(autouse=True)
def _cpu_vsa(monkeypatch):
    """Resolve VSA providers as a CPU worker without requiring NPU kernels."""
    monkeypatch.setattr(fasth3_checkpoint, "get_local_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(fasth3_checkpoint, "require_fastvideo_sparse", lambda: None)


def _trim_metadata(**overrides):
    metadata = {
        "schema_version": "fasth3-inference-contract-v1",
        "dmd_denoising_steps": [999, 874, 749, 624, 500, 375, 250, 125],
        "transformer_forwards": 8,
        "video_scheduler_shift": 10.0,
        "audio_scheduler_shift": 3.0,
        "guidance_scale": 1.0,
        "attention_backend": "VIDEO_SPARSE_ATTN_H3",
        "vsa_sparsity": 0.8,
        "vsa_tile_size": 64,
        "task": "t2av",
    }
    metadata.update(overrides)
    return metadata


_TRIM_KEPT = (
    0,
    1,
    2,
    3,
    4,
    5,
    8,
    10,
    11,
    12,
    14,
    17,
    18,
    19,
    20,
    21,
    24,
    25,
    26,
    27,
    28,
    29,
    30,
    31,
    32,
    33,
    34,
    35,
    36,
    37,
    38,
    39,
    40,
    41,
    42,
    43,
    44,
    45,
    46,
    47,
    48,
    49,
)


def _trim_config(**overrides):
    config = dict(_TRIM_GEOMETRY)
    config.update(
        num_layers=42,
        source_num_layers=50,
        adaln_rank=16,
        kept_block_indices=list(_TRIM_KEPT),
    )
    config.update(overrides)
    return config


def _trim_required_keys(num_layers: int = 42, token_refiner_layers: int = 2) -> set[str]:
    keys = {"adaln_basis.weight"}
    suffixes = (
        "adaln_proj.linear.weight",
        "adaln_proj.linear.bias",
        "attn.to_gate_compress.weight",
        "attn.norm_q.weight",
        "attn.norm_k.weight",
        "attn.to_q.weight",
        "attn.to_k.weight",
        "attn.to_v.weight",
        "attn.to_out.0.weight",
        "ff.net.0.proj.weight",
        "ff.net.2.weight",
    )
    for index in range(num_layers):
        keys.update(f"transformer_blocks.{index}.{suffix}" for suffix in suffixes)
    for index in range(token_refiner_layers):
        keys.add(f"token_refiner.refiner_blocks.{index}.attn.to_q.weight")
    return keys


def _make_trim_root(
    tmp_path: Path,
    *,
    metadata=None,
    config=None,
    keys=None,
    include_shard: bool = True,
    text_encoder_config=None,
) -> Path:
    root = tmp_path / "FastVideo-FastH3-Trim-8-Step"
    transformer = root / "transformer"
    transformer.mkdir(parents=True, exist_ok=True)
    (root / "fastvideo_inference.json").write_text(
        json.dumps(metadata if metadata is not None else _trim_metadata()),
        encoding="utf-8",
    )
    (transformer / "config.json").write_text(
        json.dumps(config if config is not None else _trim_config()),
        encoding="utf-8",
    )
    weight_map = {key: "model.safetensors" for key in sorted(keys if keys is not None else _trim_required_keys())}
    (transformer / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}),
        encoding="utf-8",
    )
    if include_shard:
        (transformer / "model.safetensors").write_bytes(b"fake-safetensors-shard")
    text_encoder = root / "text_encoder"
    text_encoder.mkdir(exist_ok=True)
    (text_encoder / "config.json").write_text(
        json.dumps(
            text_encoder_config
            if text_encoder_config is not None
            else {"quantization_config": {"quant_method": "nvfp4"}}
        ),
        encoding="utf-8",
    )
    (root / "model_index.json").write_text("{}", encoding="utf-8")
    return root


def _make_base_root(tmp_path: Path, *, text_encoder_config=None) -> Path:
    base = tmp_path / "MiniMax-H3"
    partition = base / "FL2VA"
    (partition / "video_vae").mkdir(parents=True)
    (partition / "audio_vae").mkdir()
    (partition / "text_encoder").mkdir()
    (partition / "model_index.json").write_text("{}", encoding="utf-8")
    (partition / "video_vae" / "config.json").write_text("{}", encoding="utf-8")
    (partition / "audio_vae" / "config.json").write_text("{}", encoding="utf-8")
    (partition / "text_encoder" / "config.json").write_text(
        json.dumps(
            text_encoder_config if text_encoder_config is not None else {"text_config": {"num_hidden_layers": 50}}
        ),
        encoding="utf-8",
    )
    return base


def _od_config(*, backend="FASTVIDEO_VSA", topk=None, lora_path=None, ring_degree=1):
    return OmniDiffusionConfig(
        diffusion_attention_config=AttentionConfig(
            default=AttentionSpec(backend=backend, fastvideo_vsa_topk=topk),
            per_role={},
        ),
        lora_path=lora_path,
        parallel_config=DiffusionParallelConfig(ring_degree=ring_degree, allgather_degree=1),
    )


def _pipeline(checkpoint):
    pipeline = object.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline._fasth3_checkpoint = checkpoint
    pipeline._fasth3 = None
    return pipeline


def test_trim_architecture_config_records_pruning_and_adaln_rank():
    arch = MiniMaxH3DiTArchConfig.from_mapping(_trim_config())
    assert arch.num_layers == 42
    assert arch.source_num_layers == 50
    assert arch.adaln_rank == 16
    assert arch.kept_block_indices == _TRIM_KEPT
    assert arch.token_refiner_num_layers == 2
    assert arch.hidden_size == 5376

    with pytest.raises(ValueError, match="adaln_rank"):
        MiniMaxH3DiTArchConfig.from_mapping(_trim_config(adaln_rank=0))
    with pytest.raises(ValueError, match="adaln_rank"):
        MiniMaxH3DiTArchConfig.from_mapping(_trim_config(adaln_rank=2689))
    with pytest.raises(ValueError, match="strictly increasing"):
        MiniMaxH3DiTArchConfig.from_mapping(_trim_config(kept_block_indices=[0, 2, 1, *range(3, 42)]))
    with pytest.raises(ValueError, match="kept_block_indices has"):
        MiniMaxH3DiTArchConfig.from_mapping(_trim_config(kept_block_indices=list(range(41))))


def test_metadata_without_model_id_is_detected_as_trim(tmp_path):
    root = _make_trim_root(tmp_path)
    spec = FastH3CheckpointSpec.from_metadata(_trim_metadata(), model_root=root)
    assert type(spec) is FastH3TrimCheckpointSpec
    assert spec.name == "FastH3 Trim"
    assert spec.variant is FASTH3_TRIM
    assert (spec.num_layers, spec.source_num_layers, spec.adaln_rank) == (42, 50, 16)
    assert spec.kept_block_indices == _TRIM_KEPT
    assert spec.vsa_sparsity == 0.8 and spec.vsa_tile_size == 64
    assert spec.accepts_request_lora is False

    v2 = FastH3CheckpointSpec.from_metadata(
        _trim_metadata(model_id=FASTH3_V2_MODEL_ID),
        model_root=root,
    )
    assert type(v2) is FastH3CheckpointSpec
    assert v2.variant is FASTH3_V2

    trim_by_id = FastH3CheckpointSpec.from_metadata(
        _trim_metadata(model_id=FASTH3_TRIM_MODEL_ID),
        model_root=root,
    )
    assert type(trim_by_id) is FastH3TrimCheckpointSpec


def test_model_idless_non_trim_config_is_not_claimed(tmp_path):
    root = _make_trim_root(
        tmp_path,
        config=_trim_config(adaln_rank=None),
    )
    assert not FastH3TrimCheckpointSpec.matches(_trim_metadata(), root)
    with pytest.raises(ValueError, match="model_id"):
        FastH3CheckpointSpec.from_metadata(_trim_metadata(), model_root=root)


def test_trim_metadata_drift_is_rejected(tmp_path):
    root = _make_trim_root(tmp_path)
    for metadata, match in (
        (_trim_metadata(vsa_sparsity=0.9), "vsa_sparsity"),
        (_trim_metadata(task="ref2va"), "task"),
        (_trim_metadata(model_id="someone/else"), "model_id"),
    ):
        with pytest.raises(ValueError, match=match):
            FastH3CheckpointSpec.from_metadata(metadata, model_root=root)


def test_trim_checkpoint_requires_basis_gates_blocks_and_shards(tmp_path):
    root = _make_trim_root(tmp_path / "valid")
    spec = FastH3TrimCheckpointSpec.from_metadata(_trim_metadata(), model_root=root)
    spec.check_checkpoint(root)

    missing_basis = _make_trim_root(
        tmp_path / "basis",
        keys=_trim_required_keys() - {"adaln_basis.weight"},
    )
    with pytest.raises(ValueError, match=r"adaln_basis\.weight"):
        FastH3TrimCheckpointSpec.from_metadata(_trim_metadata(), model_root=missing_basis)

    missing_gate = _make_trim_root(
        tmp_path / "gate",
        keys=_trim_required_keys() - {"transformer_blocks.41.attn.to_gate_compress.weight"},
    )
    with pytest.raises(ValueError, match="to_gate_compress"):
        FastH3TrimCheckpointSpec.from_metadata(_trim_metadata(), model_root=missing_gate)

    extra_block = _make_trim_root(
        tmp_path / "extra",
        keys=_trim_required_keys() | {"transformer_blocks.42.attn.to_q.weight"},
    )
    with pytest.raises(ValueError, match="blocks"):
        FastH3TrimCheckpointSpec.from_metadata(_trim_metadata(), model_root=extra_block)

    missing_shard = _make_trim_root(tmp_path / "shard", include_shard=False)
    with pytest.raises(ValueError, match="shard is missing or empty"):
        FastH3TrimCheckpointSpec.from_metadata(_trim_metadata(), model_root=missing_shard)


def test_trim_checkpoint_rejects_config_geometry_drift(tmp_path):
    bad_rank = _make_trim_root(tmp_path / "rank", config=_trim_config(adaln_rank=0))
    with pytest.raises(ValueError, match="adaln_rank"):
        FastH3TrimCheckpointSpec.from_metadata(_trim_metadata(), model_root=bad_rank)

    bad_kept = _make_trim_root(
        tmp_path / "kept",
        config=_trim_config(kept_block_indices=[0, 2, 1, *range(3, 42)]),
    )
    with pytest.raises(ValueError, match="strictly increasing"):
        FastH3TrimCheckpointSpec.from_metadata(_trim_metadata(), model_root=bad_kept)

    bad_depth = _make_trim_root(
        tmp_path / "depth",
        config=_trim_config(num_layers=43, kept_block_indices=list(range(42))),
    )
    with pytest.raises(ValueError, match="kept_block_indices"):
        FastH3TrimCheckpointSpec.from_metadata(_trim_metadata(), model_root=bad_depth)


def test_trim_request_contract():
    spec = FastH3TrimCheckpointSpec()
    spec.check_request(OmniDiffusionSamplingParams(num_inference_steps=8, guidance_scale=1.0, extra_args={}))
    spec.check_request(OmniDiffusionSamplingParams(guidance_scale=1.0, extra_args={}))
    for kwargs, match in (
        ({"num_inference_steps": 7}, "requires num_inference_steps=8"),
        ({"extra_args": {"flow_shift": 12.0}}, "flow_shift"),
        ({"timesteps": torch.zeros(9)}, "custom timesteps"),
        (
            {"lora_request": LoRARequest(lora_name="x", lora_int_id=1, lora_path="/tmp/x.safetensors")},
            "LoRA",
        ),
    ):
        sampling = OmniDiffusionSamplingParams(guidance_scale=1.0, **kwargs)
        with pytest.raises(OmniClientError, match=match):
            spec.check_request(sampling)


def test_trim_serving_contract():
    spec = FastH3TrimCheckpointSpec()
    spec.check_serving_contract(partition="fl2va", od_config=_od_config())

    cases = (
        ({"partition": "ref2va", "od_config": _od_config()}, "task-type"),
        ({"partition": "fl2va", "od_config": _od_config(lora_path="/tmp/x")}, "full checkpoint"),
        (
            {"partition": "fl2va", "od_config": _od_config(backend="FLASH_ATTN")},
            "FASTVIDEO_VSA",
        ),
        ({"partition": "fl2va", "od_config": _od_config(topk=64)}, "fastvideo_vsa_topk"),
        ({"partition": "fl2va", "od_config": _od_config(ring_degree=2)}, "Ulysses"),
    )
    for kwargs, match in cases:
        with pytest.raises(ValueError, match=match):
            spec.check_serving_contract(**kwargs)


def test_trim_resolves_local_base_vaes_and_text_encoder(tmp_path, monkeypatch, caplog):
    root = _make_trim_root(tmp_path)
    base = _make_base_root(tmp_path)
    spec = FastH3TrimCheckpointSpec()

    with caplog.at_level(logging.WARNING):
        vae_root = spec.resolve_native_vaes(root, base_root=base)
    assert vae_root == base / "FL2VA"
    assert "26-block" in caplog.text
    assert spec.resolve_native_vaes(root, base_root=base / "FL2VA") == base / "FL2VA"

    monkeypatch.setenv("VLLM_OMNI_MINIMAX_H3_BASE_PATH", str(base))
    assert spec.resolve_native_vaes(root) == base / "FL2VA"

    with pytest.raises(ValueError, match="does not exist"):
        spec.resolve_native_vaes(root, base_root=tmp_path / "missing")
    with pytest.raises(ValueError, match="FL2VA"):
        spec.resolve_native_vaes(root, base_root=root)

    monkeypatch.delenv("VLLM_OMNI_MINIMAX_H3_BASE_PATH")
    assert spec.resolve_text_encoder_root(root, base_root=base, device=torch.device("cpu")) == base / "FL2VA"
    with pytest.raises(ValueError, match="NVFP4"):
        spec.resolve_text_encoder_root(root, device=torch.device("cpu"))


def test_trim_text_encoder_requires_a_non_nvfp4_base(tmp_path):
    root = _make_trim_root(tmp_path)
    spec = FastH3TrimCheckpointSpec()

    nvfp4_base = _make_base_root(
        tmp_path / "nvfp4",
        text_encoder_config={
            "quantization_config": {"quant_method": "nvfp4"},
            "text_config": {"num_hidden_layers": 50},
        },
    )
    with pytest.raises(ValueError, match="also packed NVFP4"):
        spec.resolve_text_encoder_root(root, base_root=nvfp4_base, device=torch.device("cpu"))

    shallow_base = _make_base_root(
        tmp_path / "shallow",
        text_encoder_config={"text_config": {"num_hidden_layers": 49}},
    )
    with pytest.raises(ValueError, match="at least 50"):
        spec.resolve_text_encoder_root(root, base_root=shallow_base, device=torch.device("cpu"))

    bf16_trim = _make_trim_root(tmp_path / "bf16", text_encoder_config={})
    assert (
        spec.resolve_text_encoder_root(
            bf16_trim,
            device=torch.device("cpu"),
        )
        == bf16_trim
    )


def test_trim_weight_routing_names_the_shared_basis_and_factors():
    assert _resolve_native_target("adaln_basis") == ("adaln_basis", "plain", None)
    assert _resolve_native_target("transformer_blocks.0.adaln_proj.linear") == (
        "blocks.0.adaln_proj.linear",
        "plain",
        ("blocks.", 0),
    )
    assert _resolve_native_target("norm_out.linear") == ("final_layer.adaln_proj.linear", "plain", None)


def test_trim_variant_is_reported_by_pipeline():
    spec = FastH3TrimCheckpointSpec()
    pipeline = _pipeline(spec)
    assert pipeline._variant is FASTH3_TRIM
    assert pipeline._request_variant() is FASTH3_TRIM


def test_encoder_group_reuses_the_dit_world_group(monkeypatch):
    world = object()
    monkeypatch.setattr(pipeline_minimax_h3, "_dit_rank_world", lambda: (None, 0, 4))
    monkeypatch.setattr(pipeline_minimax_h3, "get_world_group", lambda: world)

    def fail_new_group(*args, **kwargs):
        raise AssertionError("the encoder must not create a second group over the DiT ranks")

    monkeypatch.setattr(pipeline_minimax_h3, "init_world_group", fail_new_group)
    pipeline = SimpleNamespace(_dit_rank=0)
    assert MiniMaxH3Pipeline._build_text_encoder_group(pipeline, 4) is world

    created = object()
    monkeypatch.setattr(pipeline_minimax_h3, "init_world_group", lambda **kwargs: created)
    assert MiniMaxH3Pipeline._build_text_encoder_group(pipeline, 2) is created


def test_rank_reduced_adaln_basis_and_final_layer_precision():
    class _TupleLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.randn(16, 4, dtype=torch.float16),
                requires_grad=False,
            )

        def forward(self, x):
            return torch.nn.functional.linear(x, self.weight), None

    basis = _TupleLinear()
    t_emb = torch.randn(2, 4, dtype=torch.float32)
    out = MiniMaxH3DiTModel._apply_adaln_basis(SimpleNamespace(adaln_basis=basis), t_emb)
    expected = torch.nn.functional.linear(
        torch.nn.functional.silu(t_emb).to(torch.float16),
        basis.weight,
    )
    torch.testing.assert_close(out, expected)
    assert out.dtype == torch.float16
    assert MiniMaxH3DiTModel._apply_adaln_basis(SimpleNamespace(adaln_basis=None), t_emb) is t_emb

    def projection(cast_output_to_bf16: bool) -> MiniMaxH3AdalnProj:
        module = object.__new__(MiniMaxH3AdalnProj)
        torch.nn.Module.__init__(module)
        module._adaln_cache = None
        module._cast_output_to_bf16 = cast_output_to_bf16
        module._project = lambda t: torch.ones(t.shape[0], 2 * 8, dtype=torch.float16)
        module.expand_ratio = 2
        module.modality_num = 1
        module.hidden_size = 8
        return module

    final = projection(False)
    final_out = final.forward(torch.zeros(1, 4, dtype=torch.float16))
    assert len(final_out) == 2
    assert final_out[0].dtype == torch.float16
    block = projection(True)
    block_out = block.forward(torch.zeros(1, 4, dtype=torch.float16))
    assert block_out[0].dtype == torch.bfloat16

    embedding = torch.randn(2, 4, dtype=torch.float16)
    final._apply_silu = False
    final._linear_dtype = torch.float16
    assert torch.equal(final._prepare_input(embedding), embedding)
    final._apply_silu = True
    assert torch.equal(
        final._prepare_input(embedding),
        torch.nn.functional.silu(embedding).to(torch.float16),
    )


def test_base_path_override_from_additional_config():
    pipeline = SimpleNamespace(additional_config={"minimax_h3_base_path": "/tmp/base"})
    assert pipeline_minimax_h3._fasth3_base_root_override(pipeline) == "/tmp/base"
    assert pipeline_minimax_h3._fasth3_base_root_override(SimpleNamespace(additional_config={})) is None
    with pytest.raises(ValueError, match="nonempty"):
        pipeline_minimax_h3._fasth3_base_root_override(SimpleNamespace(additional_config={"minimax_h3_base_path": " "}))


def test_omni_native_vae_resolution_accepts_a_local_base_root(tmp_path):
    base = tmp_path / "MiniMax-H3"
    ref2va = base / "Ref2VA"
    (ref2va / "video_vae").mkdir(parents=True)
    (ref2va / "audio_vae").mkdir()
    (ref2va / "model_index.json").write_text("{}", encoding="utf-8")
    (ref2va / "video_vae" / "config.json").write_text("{}", encoding="utf-8")
    (ref2va / "audio_vae" / "config.json").write_text("{}", encoding="utf-8")

    spec = FastH3OmniCheckpointSpec()
    assert spec.resolve_native_vaes(tmp_path / "model", base_root=base) == ref2va


def test_final_layer_keeps_fp32_modulated_hidden_for_fp16_modulation():
    class _Head(torch.nn.Module):
        def __init__(self, seen):
            super().__init__()
            self.seen = seen

        def forward(self, h):
            self.seen.append(h.detach().clone())
            return h, None

    shift = torch.full((2, 8), 0.25, dtype=torch.float16)
    scale = torch.full((2, 8), 0.5, dtype=torch.float16)
    seen_video: list[torch.Tensor] = []
    seen_audio: list[torch.Tensor] = []
    layer = object.__new__(MiniMaxH3FinalLayer)
    torch.nn.Module.__init__(layer)
    layer.pdd_steps = None
    layer.fused_pdd_heads = None
    layer.norm = lambda x: x
    layer.adaln_proj = lambda t: (shift, scale)
    layer.video_out = _Head(seen_video)
    layer.audio_out = _Head(seen_audio)

    x = torch.randn(2, 8, dtype=torch.bfloat16)
    layer.forward(
        x,
        t_emb=torch.zeros(2, 4),
        inverse_indices=torch.tensor([0, 1]),
    )

    expected = x.float() * 1.5 + 0.25
    assert seen_video[0].dtype == torch.float32
    torch.testing.assert_close(seen_video[0], expected)
    torch.testing.assert_close(seen_audio[0], expected)
