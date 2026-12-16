# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import weakref
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from tests.diffusion.models.cosmos3.multiview_fixtures import multiview_lidar_contract
from vllm_omni.platforms import current_omni_platform

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.cpu,
    pytest.mark.diffusion,
    pytest.mark.usefixtures("_single_rank_tensor_parallel"),
]


@pytest.fixture
def accelerator_device() -> torch.device:
    """Provide an accelerator device, skipping when none is available."""
    if current_omni_platform.get_device_count() == 0:
        pytest.skip("Accelerator required for this test")
    return current_omni_platform.get_torch_device(0)


def _tiny_cosmos3_config(**overrides):
    config = {
        "hidden_size": 8,
        "num_hidden_layers": 0,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "intermediate_size": 16,
        "vocab_size": 32,
        "latent_patch_size": 1,
        "latent_channel": 2,
        "rope_scaling": {"mrope_section": [1, 1, 0]},
    }
    config.update(overrides)
    return config


def _tiny_cosmos3_edge_config(**overrides):
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3_edge import (
        COSMOS3_EDGE_BACKBONE_TYPE,
    )

    config = _tiny_cosmos3_config(
        latent_patch_size=2,
        latent_channel=48,
        temporal_compression_factor=4,
        backbone_type=COSMOS3_EDGE_BACKBONE_TYPE,
        qk_norm_for_text=False,
    )
    config.update(overrides)
    return config


@pytest.mark.parametrize(
    ("config_kind", "expected_language", "expected_gen"),
    [
        ("flat", "transformer", "transformer"),
        ("transformer", "transformer", "transformer"),
        ("other_component", None, None),
        ("language_model", "language", None),
        ("gen_layers", None, "gen"),
        ("transformer_language_override", "language", "transformer"),
        ("transformer_gen_disabled", "transformer", None),
        ("independent_subcomponents", "language", "gen"),
    ],
)
def test_transformer_resolves_global_and_subcomponent_quant_configs(
    monkeypatch: pytest.MonkeyPatch,
    config_kind: str,
    expected_language: str | None,
    expected_gen: str | None,
) -> None:
    """Resolve pipeline-level defaults and Cosmos3 subcomponent overrides."""
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 import Cosmos3VFMTransformer
    from vllm_omni.quantization.component_config import ComponentQuantizationConfig

    received: list[tuple[str, object]] = []
    configs = {
        "transformer": object(),
        "language": object(),
        "gen": object(),
    }

    class _StubLanguageModel(nn.Module):
        def __init__(self, *, quant_config, **kwargs) -> None:
            del kwargs
            super().__init__()
            received.append(("language_model", quant_config))
            self.layers = nn.ModuleList()

    class _StubGenDecoderLayer(nn.Module):
        def __init__(self, *, quant_config, **kwargs) -> None:
            del kwargs
            super().__init__()
            received.append(("gen_layers", quant_config))

    monkeypatch.setattr(Cosmos3VFMTransformer, "_language_model_cls", _StubLanguageModel)
    monkeypatch.setattr(Cosmos3VFMTransformer, "_gen_layer_cls", _StubGenDecoderLayer)

    if config_kind == "flat":
        top_level_config = configs["transformer"]
    elif config_kind == "transformer":
        top_level_config = ComponentQuantizationConfig({"transformer": configs["transformer"]})
    elif config_kind == "other_component":
        top_level_config = ComponentQuantizationConfig({"vae": configs["transformer"]})
    elif config_kind == "language_model":
        top_level_config = ComponentQuantizationConfig({"language_model": configs["language"]})
    elif config_kind == "gen_layers":
        top_level_config = ComponentQuantizationConfig({"gen_layers": configs["gen"]})
    elif config_kind == "transformer_language_override":
        top_level_config = ComponentQuantizationConfig(
            {"transformer": configs["transformer"], "language_model": configs["language"]}
        )
    elif config_kind == "transformer_gen_disabled":
        top_level_config = ComponentQuantizationConfig({"transformer": configs["transformer"], "gen_layers": None})
    else:
        top_level_config = ComponentQuantizationConfig(
            {"language_model": configs["language"], "gen_layers": configs["gen"]}
        )

    Cosmos3VFMTransformer(
        SimpleNamespace(
            tf_model_config=_tiny_cosmos3_config(num_hidden_layers=1),
            dtype=torch.float32,
            quantization_config=top_level_config,
            custom_pipeline_args={},
            model_config={},
        )
    )

    assert received == [
        ("language_model", None if expected_language is None else configs[expected_language]),
        ("gen_layers", None if expected_gen is None else configs[expected_gen]),
    ]


def test_transformer_component_quant_reaches_real_linear(monkeypatch: pytest.MonkeyPatch) -> None:
    """#7323 regression: unwrap ComponentQuantizationConfig before ColumnParallelLinear.

    Passing the router through unchanged makes ``resolve(language_model.*)`` miss
    a ``transformer``-only map and raise ``ValueError: All linear layers should
    support quant method``. A leaf config must reach the real linear path after
    resolution. Attention backends are stubbed so this stays CPU-safe; MLP and
    QKV linears remain real ``ColumnParallelLinear`` instances.
    """
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 import (
        Cosmos3GatedMLP,
        Cosmos3VFMTransformer,
        _resolve_cosmos3_quant_configs,
    )
    from vllm_omni.quantization.component_config import ComponentQuantizationConfig

    class _LeafQuantConfig(QuantizationConfig):
        def get_name(self) -> str:
            return "test_leaf"

        def get_quant_method(self, layer, prefix):  # noqa: ANN001
            del layer, prefix
            return UnquantizedLinearMethod()

        @classmethod
        def get_supported_act_dtypes(cls):
            return [torch.float32]

        def get_min_capability(self) -> int:
            return 0

        @classmethod
        def from_config(cls, config):  # noqa: ANN001
            raise NotImplementedError

        def get_config_filenames(self) -> list[str]:
            return []

    class _StubFrameworkAttention(nn.Module):
        def __init__(self, *args, **kwargs) -> None:
            del args, kwargs
            super().__init__()

    monkeypatch.setattr(transformer_cosmos3, "build_attention", _StubFrameworkAttention)

    leaf = _LeafQuantConfig()
    router = ComponentQuantizationConfig({"transformer": leaf})

    with pytest.raises(ValueError, match="All linear layers should support quant method"):
        Cosmos3GatedMLP(
            hidden_size=8,
            intermediate_size=16,
            quant_config=router,
            prefix="language_model.layers.0.mlp",
        )

    language_qc, gen_qc = _resolve_cosmos3_quant_configs(router)
    assert language_qc is leaf
    assert gen_qc is leaf

    model = Cosmos3VFMTransformer(
        SimpleNamespace(
            tf_model_config=_tiny_cosmos3_config(num_hidden_layers=1),
            dtype=torch.float32,
            quantization_config=router,
            custom_pipeline_args={},
            model_config={},
        )
    )
    mlp = model.language_model.layers[0].mlp
    assert isinstance(mlp.gate_proj.quant_method, UnquantizedLinearMethod)
    assert isinstance(model.gen_layers[0].mlp.gate_proj.quant_method, UnquantizedLinearMethod)
    assert isinstance(
        model.language_model.layers[0].self_attn.to_q.quant_method,
        UnquantizedLinearMethod,
    )


def test_transformer_pathway_default_keeps_nested_layer_override() -> None:
    """Pathway leaf plus a more-specific key must still longest-prefix match."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 import (
        Cosmos3GatedMLP,
        _resolve_cosmos3_quant_configs,
    )
    from vllm_omni.quantization.component_config import ComponentQuantizationConfig

    class _TaggedLinearMethod(UnquantizedLinearMethod):
        def __init__(self, tag: str) -> None:
            super().__init__()
            self.tag = tag

    class _TaggedQuantConfig(QuantizationConfig):
        def __init__(self, tag: str) -> None:
            super().__init__()
            self.tag = tag

        def get_name(self) -> str:
            return self.tag

        def get_quant_method(self, layer, prefix):  # noqa: ANN001
            del layer, prefix
            return _TaggedLinearMethod(self.tag)

        @classmethod
        def get_supported_act_dtypes(cls):
            return [torch.float32]

        def get_min_capability(self) -> int:
            return 0

        @classmethod
        def from_config(cls, config):  # noqa: ANN001
            raise NotImplementedError

        def get_config_filenames(self) -> list[str]:
            return []

    pathway = _TaggedQuantConfig("pathway")
    mlp_override = _TaggedQuantConfig("mlp")
    language_qc, gen_qc = _resolve_cosmos3_quant_configs(
        ComponentQuantizationConfig(
            {
                "language_model": pathway,
                "gen_layers": pathway,
                "language_model.layers.0.mlp": mlp_override,
            }
        )
    )

    assert isinstance(language_qc, ComponentQuantizationConfig)
    assert language_qc.resolve("language_model.layers.0.mlp.gate_proj") is mlp_override
    assert language_qc.resolve("language_model.layers.0.self_attn.to_q") is pathway
    assert language_qc.resolve("language_model.layers.1.mlp.gate_proj") is pathway
    assert gen_qc is pathway

    mlp0 = Cosmos3GatedMLP(
        hidden_size=8,
        intermediate_size=16,
        quant_config=language_qc,
        prefix="language_model.layers.0.mlp",
    )
    mlp1 = Cosmos3GatedMLP(
        hidden_size=8,
        intermediate_size=16,
        quant_config=language_qc,
        prefix="language_model.layers.1.mlp",
    )
    assert mlp0.gate_proj.quant_method.tag == "mlp"
    assert mlp1.gate_proj.quant_method.tag == "pathway"


def test_mrope_position_ids_cover_text_video_sound_and_action() -> None:
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 import (
        compute_mrope_position_ids_action,
        compute_mrope_position_ids_sound,
        compute_mrope_position_ids_text,
        compute_mrope_position_ids_vision,
    )

    text_ids, text_offset = compute_mrope_position_ids_text(num_tokens=3, temporal_offset=5)
    assert text_ids.tolist() == [[5, 6, 7], [5, 6, 7], [5, 6, 7]]
    assert text_offset == 8

    vision_ids, vision_offset = compute_mrope_position_ids_vision(2, 2, 3, temporal_offset=10, fps=None)
    assert vision_ids.shape == (3, 12)
    assert vision_ids[0].tolist() == [10] * 6 + [11] * 6
    assert vision_offset == 12

    modulated_ids, modulated_offset = compute_mrope_position_ids_vision(
        2,
        1,
        1,
        temporal_offset=10,
        fps=12.0,
        base_fps=24.0,
        temporal_compression_factor=4,
    )
    torch.testing.assert_close(modulated_ids[0], torch.tensor([10.0, 12.0]))
    assert modulated_offset == 13

    sound_ids, sound_offset = compute_mrope_position_ids_sound(3, temporal_offset=10, sound_latent_fps=25.0)
    torch.testing.assert_close(sound_ids[0], torch.tensor([10.0, 10.96, 11.92]))
    assert sound_offset == 12

    action_ids, action_offset = compute_mrope_position_ids_action(3, temporal_offset=10, action_fps=None)
    assert action_ids.tolist() == [[11, 12, 13], [0, 0, 0], [0, 0, 0]]
    assert action_offset == 14


def test_timestep_embedder_stores_frequencies_in_fp32() -> None:
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 import (
        TimestepEmbedder,
    )

    embedder = TimestepEmbedder(hidden_size=8, frequency_embedding_size=16)

    assert embedder.freqs.dtype == torch.float32


@pytest.mark.parametrize("masked", [False, True])
@torch.no_grad()
def test_multiview_timestep_update_reuses_projection_output(masked: bool) -> None:
    from vllm_omni.diffusion.models.cosmos3.multiview_flex_attention import MaskItem
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3_multiview import (
        Cosmos3MultiviewVFMTransformer,
    )

    model = object.__new__(Cosmos3MultiviewVFMTransformer)
    nn.Module.__init__(model)
    model.latent_patch_size = 1
    model.rig_view_embed = nn.Embedding(2, 3)
    model.rig_view_embed.weight.data.zero_()
    model.rig_lidar_id = 1
    model.proj_in = nn.Linear(2, 3, bias=False)
    model.proj_in.weight.copy_(
        torch.tensor(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, -1.0],
            ]
        )
    )
    time = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    model._embed_timestep = lambda timestep, dtype: time.to(dtype)

    projected: list[torch.Tensor] = []
    projected_before: list[torch.Tensor] = []
    projected_versions: list[int] = []

    def capture_projection(module, args, output) -> None:
        del module, args
        projected.append(output)
        projected_before.append(output.clone())
        projected_versions.append(output._version)

    model.proj_in.register_forward_hook(capture_projection)
    camera = torch.arange(2 * 2 * 2 * 1 * 2, dtype=torch.float32).reshape(2, 2, 2, 1, 2)
    frame_mask = torch.tensor([[[[[0.0]], [[1.0]]]], [[[[1.0]], [[0.0]]]]]) if masked else None
    item = MaskItem(token_shape=(2, 1, 2), num_views=1)

    actual = model._embed_packed_streams(
        (item,),
        [camera],
        timestep=torch.tensor([0.25, 0.75]),
        camera=camera,
        noisy_frame_mask=frame_mask,
        rig_view_ids=torch.tensor([0]),
    )

    if frame_mask is None:
        expected = projected_before[0] + time.unsqueeze(1)
    else:
        token_mask = frame_mask[:, 0, :, 0, 0].repeat_interleave(2, dim=1).unsqueeze(-1)
        expected = projected_before[0] + time.unsqueeze(1) * token_mask
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # The projection hook retains the exact output object, so observing the
    # updated values here proves the timestep operation reused its storage.
    assert projected[0]._version > projected_versions[0]
    torch.testing.assert_close(projected[0], expected, rtol=0, atol=0)


@pytest.mark.parametrize("patch", [1, 2, (1, 2), (2, 1), (3, 2)])
def test_multiview_sensor_patchify_round_trips_rectangular_patches(patch) -> None:
    from vllm_omni.diffusion.models.cosmos3.multiview_packing import (
        patch_grid,
        patchify_sensor,
        spatial_patch_hw,
        unpatchify_sensor,
    )

    latent = torch.randn(2, 3, 4, 5, 7)  # odd H/W exercise the zero padding
    ph, pw = spatial_patch_hw(patch)
    hp, wp = patch_grid(5, 7, patch)
    tokens = patchify_sensor(latent, patch)

    assert (hp, wp) == (-(-5 // ph), -(-7 // pw))
    assert tokens.shape == (2, 4 * hp * wp, ph * pw * 3)
    torch.testing.assert_close(unpatchify_sensor(tokens, tuple(latent.shape[1:]), patch), latent, rtol=0, atol=0)
    # Feature layout is (ph, pw, C), matching the reference "cthpwq->thwpqc".
    padded = torch.nn.functional.pad(latent, (0, wp * pw - 7, 0, hp * ph - 5))
    reference = torch.einsum("bcthpwq->bthwpqc", padded.reshape(2, 3, 4, hp, ph, wp, pw)).reshape(2, -1, ph * pw * 3)
    torch.testing.assert_close(tokens, reference, rtol=0, atol=0)


def test_multiview_square_patch_accepts_int_and_pair() -> None:
    from vllm_omni.diffusion.models.cosmos3.multiview_packing import patchify_sensor, spatial_patch_hw

    latent = torch.randn(1, 2, 3, 4, 6)
    torch.testing.assert_close(patchify_sensor(latent, 2), patchify_sensor(latent, [2, 2]), rtol=0, atol=0)
    for bad in (0, (1,), (1, 0), (True, 1), 1.0):
        with pytest.raises(ValueError, match="patch size"):
            spatial_patch_hw(bad)


def test_multiview_camera_only_checkpoint_requires_rig_weights() -> None:
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3_multiview import Cosmos3MultiviewVFMTransformer

    model = object.__new__(Cosmos3MultiviewVFMTransformer)
    nn.Module.__init__(model)
    model.lidar_config = None
    with pytest.raises(ValueError, match="rig_view_embed.weight"):
        model.validate_loaded_weights({"transformer.proj_in.weight"})
    model.validate_loaded_weights({"transformer.rig_view_embed.weight"})


def test_multiview_positions_align_camera_subsets_and_lidar_capture_times() -> None:
    from vllm_omni.diffusion.models.cosmos3.multiview_flex_attention import MaskItem
    from vllm_omni.diffusion.models.cosmos3.multiview_packing import packed_position_ids

    # Two cameras sampled at 5 Hz share positions. LiDAR at 10 Hz advances
    # by half the camera stride and uses its own rectangular spatial grid.
    items = (
        MaskItem((6, 1, 1), 2, is_control=True, seconds_per_frame=0.2),
        MaskItem((6, 1, 1), 2, seconds_per_frame=0.2),
        MaskItem((5, 1, 2), 1, view_offset=2, is_lidar=True, seconds_per_frame=0.1),
    )
    positions, _ = packed_position_ids(items, text_origin=7, base_fps=20, camera_compression=4)
    torch.testing.assert_close(positions[0, :12], torch.tensor([7.0, 8.0, 9.0, 7.0, 8.0, 9.0] * 2))
    torch.testing.assert_close(positions[0, 12:], torch.tensor([7.0, 7.0, 7.5, 7.5, 8.0, 8.0, 8.5, 8.5, 9.0, 9.0]))
    single, _ = packed_position_ids(
        (MaskItem((3, 1, 1), 1, seconds_per_frame=0.2),),
        text_origin=7,
        base_fps=20,
        camera_compression=4,
    )
    torch.testing.assert_close(single, positions[:, :3])


def test_multiview_lidar_patch1_token_grid() -> None:
    from vllm_omni.diffusion.models.cosmos3.multiview_packing import patch_grid, patchify_sensor

    # V1.2 LiDAR latent: 128x1808 range image / 16 = 8x113, 128 channels.
    lidar = torch.zeros(1, 128, 3, 8, 113)
    assert patch_grid(8, 113, [1, 1]) == (8, 113)
    assert patch_grid(8, 113, 2) == (4, 57)
    assert patchify_sensor(lidar, (1, 1)).shape == (1, 3 * 8 * 113, 128)
    assert patchify_sensor(lidar, 2).shape == (1, 3 * 4 * 57, 512)


@pytest.mark.parametrize("physical_ids", [[0, 3], [3, 0]])
def test_add_rig_view_embedding_uses_physical_ids_per_camera_block(physical_ids: list[int]) -> None:
    from vllm_omni.diffusion.models.cosmos3.multiview_packing import add_rig_view_embedding

    embedding = nn.Embedding(5, 4)
    with torch.no_grad():
        embedding.weight.copy_(torch.arange(20, dtype=torch.float32).reshape(5, 4))
    per_view = 2 * 2 * 3  # two latent frames of a 2x3 token grid per camera
    hidden = torch.zeros(1, 2 * per_view, 4)

    out = add_rig_view_embedding(hidden, embedding(torch.tensor(physical_ids)), num_views=2)

    assert out is hidden
    for view, row in enumerate(physical_ids):
        block = hidden[0, view * per_view : (view + 1) * per_view]
        torch.testing.assert_close(block, embedding.weight[row].expand_as(block), rtol=0, atol=0)

    lidar = torch.zeros(1, 6, 4)
    add_rig_view_embedding(lidar, embedding.weight[4].unsqueeze(0), num_views=1)
    torch.testing.assert_close(lidar[0], embedding.weight[4].expand(6, 4), rtol=0, atol=0)

    with pytest.raises(ValueError, match="rows must be"):
        add_rig_view_embedding(torch.zeros(1, 6, 4), embedding.weight[:3], num_views=2)


@torch.no_grad()
def test_multiview_embed_adds_rig_rows_after_projection_and_before_timestep() -> None:
    from vllm_omni.diffusion.models.cosmos3.multiview_flex_attention import MaskItem
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3_multiview import (
        Cosmos3MultiviewVFMTransformer,
    )

    hidden_size, camera_channels, lidar_channels = 3, 2, 4
    model = object.__new__(Cosmos3MultiviewVFMTransformer)
    nn.Module.__init__(model)
    model.latent_patch_size = 1
    model.lidar_patch_hw = (1, 1)
    model.proj_in = nn.Linear(camera_channels, hidden_size, bias=False)
    model.lidar_proj_in = nn.Linear(lidar_channels, hidden_size, bias=False)
    model.rig_view_embed = nn.Embedding(12, hidden_size)
    model.rig_lidar_id = 11
    model.rig_view_embed.weight.copy_(torch.arange(36, dtype=torch.float32).reshape(12, 3) * 100)
    time = torch.tensor([[0.5, 0.25, 0.125]])
    model._embed_timestep = lambda timestep, dtype: time.to(dtype)

    views = 2
    camera = torch.randn(1, camera_channels, views * 2, 1, 2)  # 2 latent frames per view
    lidar = torch.randn(1, lidar_channels, 2, 1, 3)
    camera_shape, lidar_shape = (views * 2, 1, 2), (2, 1, 3)
    items = (
        MaskItem(camera_shape, views, is_control=True),
        MaskItem(camera_shape, views),
        MaskItem(lidar_shape, 1, view_offset=views, is_control=True, is_lidar=True),
        MaskItem(lidar_shape, 1, view_offset=views, is_lidar=True),
    )
    ids = torch.tensor([6, 0])  # a reordered subset keeps physical IDs
    streams = [camera, camera, lidar, lidar]

    actual = model._embed_packed_streams(items, streams, torch.tensor([0.5]), camera, None, ids)

    rows = model.rig_view_embed.weight
    camera_rig = torch.cat([rows[6].expand(4, -1), rows[0].expand(4, -1)])
    camera_tokens = model.proj_in(camera.permute(0, 2, 3, 4, 1).reshape(1, -1, camera_channels))[0]
    lidar_tokens = model.lidar_proj_in(lidar.permute(0, 2, 3, 4, 1).reshape(1, -1, lidar_channels))[0]
    expected = torch.cat(
        [
            camera_tokens + camera_rig,
            camera_tokens + camera_rig + time,
            lidar_tokens + rows[11],
            lidar_tokens + rows[11] + time,
        ]
    ).unsqueeze(0)
    torch.testing.assert_close(actual, expected)

    with pytest.raises(ValueError, match="physical camera IDs"):
        model._embed_packed_streams(items, streams, torch.tensor([0.5]), camera, None, None)


@torch.no_grad()
def test_multiview_embed_skips_timestep_on_lidar_condition_prefix() -> None:
    from vllm_omni.diffusion.models.cosmos3.multiview_flex_attention import MaskItem
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3_multiview import (
        Cosmos3MultiviewVFMTransformer,
    )

    model = object.__new__(Cosmos3MultiviewVFMTransformer)
    nn.Module.__init__(model)
    model.latent_patch_size = 1
    model.lidar_patch_hw = (1, 1)
    model.rig_view_embed = nn.Embedding(2, 3)
    model.rig_view_embed.weight.data.zero_()
    model.rig_lidar_id = 1
    model.proj_in = nn.Linear(2, 3, bias=False)
    model.lidar_proj_in = nn.Linear(4, 3, bias=False)
    time = torch.tensor([[1.0, 2.0, 3.0]])
    model._embed_timestep = lambda timestep, dtype: time.to(dtype)
    camera = torch.randn(1, 2, 2, 1, 1)
    lidar = torch.randn(1, 4, 3, 1, 2)  # three sweeps of two tokens each
    items = (MaskItem((2, 1, 1), 1), MaskItem((3, 1, 2), 1, view_offset=1, is_lidar=True))

    actual = model._embed_packed_streams(
        items, [camera, lidar], torch.tensor([0.5]), camera, None, torch.tensor([0]), lidar_condition_frames=1
    )

    lidar_tokens = model.lidar_proj_in(lidar.permute(0, 2, 3, 4, 1).reshape(1, -1, 4))[0]
    torch.testing.assert_close(actual[0, 2:4], lidar_tokens[:2])  # measured sweep: no timestep
    torch.testing.assert_close(actual[0, 4:], lidar_tokens[2:] + time)


def _tiny_multiview_deployment(**overrides) -> dict[str, Any]:
    lidar = multiview_lidar_contract()
    lidar["latent_channels"] = 4
    lidar["network_config"]["z_dim"] = 4
    deployment = {
        "cameras": ["a", "b"],
        "cross_view_past_window_seconds": 0.4,
        "inference_defaults": {
            "resolution": "480",
            "fps": 30.0,
            "num_steps": 35,
            "guidance": 6.0,
            "shift": 10.0,
            "control_guidance": 1.0,
            "emphasize_control_in_prompt": True,
            "guidance_interval": None,
            "control_guidance_interval": None,
            "normalize_cfg": False,
        },
        "lidar": lidar,
        "lidar_latent_patch_size_hw": [1, 1],
        "rig_view_embedding": {"num_embeddings": 3, "camera_ids": {"a": 0, "b": 1}, "lidar_id": 2},
    }
    deployment.update(overrides)
    return deployment


def test_multiview_transformer_builds_per_stream_lidar_patch_and_rig_table() -> None:
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3_multiview import (
        Cosmos3MultiviewVFMTransformer,
    )

    config = _tiny_cosmos3_config(
        latent_patch_size=2, backbone_type="cosmos3_multiview", multiview=_tiny_multiview_deployment()
    )
    model = Cosmos3MultiviewVFMTransformer(SimpleNamespace(tf_model_config=config, dtype=torch.float32))
    assert model.lidar_patch_hw == (1, 1)
    assert tuple(model.lidar_proj_in.weight.shape) == (8, 4)
    assert tuple(model.lidar_proj_out.weight.shape) == (4, 8)
    assert tuple(model.rig_view_embed.weight.shape) == (3, 8)
    assert model.rig_lidar_id == 2

    loaded = {
        "transformer.lidar_proj_in.weight",
        "transformer.lidar_proj_in.bias",
        "transformer.lidar_proj_out.weight",
        "transformer.lidar_proj_out.bias",
    }
    with pytest.raises(ValueError, match="rig_view_embed.weight"):
        model.validate_loaded_weights(loaded)
    model.validate_loaded_weights(loaded | {"transformer.rig_view_embed.weight"})


@pytest.mark.parametrize("with_control", [False, True])
def test_multiview_cache_phases_match_forward_and_skip_gen_layers(monkeypatch, with_control) -> None:
    from vllm_omni.diffusion.cache.teacache.extractors import extract_cosmos3_multiview_context
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3_multiview as multiview
    from vllm_omni.diffusion.models.cosmos3.multiview_flex_attention import MaskItem

    torch.manual_seed(0)
    config = _tiny_cosmos3_config(
        latent_patch_size=2, backbone_type="cosmos3_multiview", multiview=_tiny_multiview_deployment()
    )
    model = multiview.Cosmos3MultiviewVFMTransformer(SimpleNamespace(tf_model_config=config, dtype=torch.float32))
    camera, lidar = torch.randn(1, 2, 1, 4, 4), torch.randn(1, 4, 1, 1, 4)
    items = [MaskItem((1, 2, 2), 1), MaskItem((1, 1, 4), 1, is_lidar=True)]
    streams = [camera, lidar]
    if with_control:
        items.insert(0, MaskItem((1, 2, 2), 1, is_control=True))
        streams.insert(0, torch.randn_like(camera))
    embedding = torch.randn(1, sum(item.num_tokens for item in items), 8)
    prep = multiview._PackedPrepared(tuple(items), streams, "context", "final-context", embedding.clone)
    monkeypatch.setattr(model, "_packed_preprocess", lambda *args, **kwargs: prep)
    monkeypatch.setattr(model, "_shard_gen_inputs", lambda hidden: (hidden, ("cos", "sin")))
    monkeypatch.setattr(model, "gen_sp_gather", nn.Identity())
    calls = []

    def run_gen_layers(
        hidden_gen, *, freqs_gen=None, gather_output=True, multiview_layout=None, final_multiview_layout=None
    ):
        assert final_multiview_layout == "final-context"
        calls.append((freqs_gen, gather_output, multiview_layout))
        return hidden_gen + 2.0

    monkeypatch.setattr(model, "_run_gen_layers", run_gen_layers)
    mask = torch.ones(1, 1, 1, 1, 1)
    forward_args = (camera, torch.tensor([1.0]), torch.tensor([[1, 2]]), None, (), ())

    with torch.no_grad():
        full_output = model(*forward_args, noisy_frame_mask=mask)
        assert calls == [(None, True, "context")]

        ctx = extract_cosmos3_multiview_context(model, *forward_args, noisy_frame_mask=mask)
        execution_output = ctx.run_transformer_blocks()[0]
        assert calls[-1] == (("cos", "sin"), False, "context")
        residual = execution_output - ctx.hidden_states
        assert torch.equal(ctx.postprocess(execution_output), full_output)
        assert [latent is camera for latent in ctx.extra_states["sea_cache_latents"]] == [True]

        def fail_if_gen_layers_run(*args, **kwargs):
            raise AssertionError("SeaCache hit unexpectedly executed GEN layers")

        monkeypatch.setattr(model, "_run_gen_layers", fail_if_gen_layers_run)
        cached_ctx = extract_cosmos3_multiview_context(model, *forward_args, noisy_frame_mask=mask)
        assert torch.equal(cached_ctx.postprocess(cached_ctx.hidden_states + residual), full_output)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("lidar_width", [4, 5])
@pytest.mark.parallel
@torch.inference_mode()
def test_multiview_seacache_keeps_residuals_rank_local_under_sp(monkeypatch, rank, lidar_width) -> None:
    from vllm_omni.diffusion.attention import selector
    from vllm_omni.diffusion.cache.seacache import SeaCacheConfig, apply_sea_cache_hook
    from vllm_omni.diffusion.distributed import parallel_state, sp_sharding
    from vllm_omni.diffusion.distributed.sp_plan import SequenceParallelConfig
    from vllm_omni.diffusion.forward_context import get_forward_context, set_forward_context
    from vllm_omni.diffusion.hooks import sequence_parallel
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3_multiview as multiview
    from vllm_omni.diffusion.models.cosmos3.multiview_flex_attention import MaskItem

    world_size = 2
    torch.manual_seed(0)
    monkeypatch.setattr(transformer_cosmos3, "_get_ulysses_state", lambda: (1, 0, None))
    config = _tiny_cosmos3_config(
        latent_patch_size=2, backbone_type="cosmos3_multiview", multiview=_tiny_multiview_deployment()
    )
    model = multiview.Cosmos3MultiviewVFMTransformer(SimpleNamespace(tf_model_config=config, dtype=torch.float32))
    camera, lidar = torch.randn(1, 2, 1, 4, 4), torch.randn(1, 4, 1, 1, lidar_width)
    items = (MaskItem((1, 2, 2), 1), MaskItem((1, 1, lidar_width), 1, is_lidar=True))
    total_length = sum(item.num_tokens for item in items)
    shard_length = (total_length + world_size - 1) // world_size
    embedding = torch.randn(1, total_length, 8)
    prep = multiview._PackedPrepared(items, [camera, lidar], "context", None, embedding.clone)
    monkeypatch.setattr(model, "_packed_preprocess", lambda *args, **kwargs: prep)
    layer_inputs: list[tuple[int, ...]] = []

    class AddOne(nn.Module):
        def forward(self, hidden, *, freqs_cos, freqs_sin, **_):
            layer_inputs.append(tuple(hidden.shape))
            assert freqs_cos.shape[1] == freqs_sin.shape[1] == hidden.shape[1]
            return hidden + 1

    model.gen_layers = nn.ModuleList([AddOne(), AddOne()])
    model.cached_kv = [(torch.empty(0), torch.empty(0)) for _ in model.gen_layers]
    model.cached_freqs_gen = (torch.zeros(1, total_length, 1, 4), torch.zeros(1, total_length, 1, 4))
    mask = torch.ones(1, 1, 1, 1, 1)
    forward_args = (camera, torch.tensor([1.0]), torch.tensor([[1, 2]]), None, (), ())
    stack_output = []
    handle = model.gen_sp_gather.register_forward_pre_hook(lambda module, args: stack_output.append(args[0].clone()))
    expected = model(*forward_args, noisy_frame_mask=mask)
    handle.remove()
    assert layer_inputs == [(1, total_length, 8)] * 2

    class MaskBackend:
        @staticmethod
        def supports_attention_mask(spec):
            return True

    monkeypatch.setattr(transformer_cosmos3, "_get_ulysses_state", lambda: (world_size, rank, None))
    monkeypatch.setattr(parallel_state, "get_sequence_parallel_world_size", lambda: world_size)
    monkeypatch.setattr(parallel_state, "get_sequence_parallel_rank", lambda: rank)
    monkeypatch.setattr(parallel_state, "get_ring_parallel_world_size", lambda: 1)
    monkeypatch.setattr(sp_sharding, "get_sequence_parallel_world_size", lambda: world_size)
    monkeypatch.setattr(sp_sharding, "get_sequence_parallel_rank", lambda: rank)
    monkeypatch.setattr(selector, "get_attn_backend_for_capability", lambda **kwargs: MaskBackend())

    def gather(hidden, dim, validate):
        assert hidden.shape == (1, shard_length, 8)
        start = rank * shard_length
        valid_length = min(shard_length, total_length - start)
        torch.testing.assert_close(hidden[:, :valid_length], stack_output[0][:, start : start + valid_length])
        return torch.nn.functional.pad(stack_output[0], (0, 0, 0, -total_length % world_size))

    monkeypatch.setattr(sequence_parallel, "sp_gather", gather)
    sequence_parallel.apply_sequence_parallel(model, SequenceParallelConfig(ulysses_degree=world_size), model._sp_plan)
    metadata = SimpleNamespace(step=0)
    sea_hook = apply_sea_cache_hook(
        model,
        SeaCacheConfig(threshold=100.0, residual_order=0),
        current_step_callback=lambda: metadata.step,
        current_sigma_callback=lambda: 1.0,
        num_inference_steps_callback=lambda: 4,
    )
    sea_hook.state_manager.set_context("cond")
    layer_inputs.clear()
    for step in range(4):
        metadata.step = step
        with set_forward_context():
            output = model(*forward_args, noisy_frame_mask=mask)
            torch.testing.assert_close(output, expected)
            assert get_forward_context()._sp_shard_depth == 0
            residual = sea_hook.state_manager.get_state().history[-1][1]
            assert residual.shape == (1, shard_length, 8)
    assert layer_inputs == [(1, shard_length, 8)] * 4
    assert sea_hook.full_count == sea_hook.skip_count == 2


@pytest.mark.usefixtures("_cpu_sdpa_attention")
@torch.no_grad()
def test_multiview_seacache_runs_real_preprocess_and_matches_forward() -> None:
    from vllm_omni.diffusion.cache.seacache import SeaCacheConfig, apply_sea_cache_hook
    from vllm_omni.diffusion.data import OmniDiffusionConfig, TransformerConfig
    from vllm_omni.diffusion.models.cosmos3.multiview_flex_attention import MaskItem, MultiviewLayout
    from vllm_omni.diffusion.models.cosmos3.multiview_packing import pack_state
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3_multiview import Cosmos3MultiviewVFMTransformer

    torch.manual_seed(0)
    config = _tiny_cosmos3_config(
        num_hidden_layers=2,
        latent_patch_size=2,
        backbone_type="cosmos3_multiview",
        multiview=_tiny_multiview_deployment(),
    )
    od_config = OmniDiffusionConfig(
        model=None, tf_model_config=TransformerConfig.from_dict(config), dtype=torch.float32
    )
    model = Cosmos3MultiviewVFMTransformer(od_config).eval()
    for param in model.parameters():
        param.normal_(0, 0.5)
    camera, lidar = torch.randn(1, 2, 4, 4, 4), torch.randn(1, 4, 2, 1, 4)
    layout = MultiviewLayout(
        items=(
            MaskItem((4, 2, 2), 2, is_control=True, seconds_per_frame=0.2),
            MaskItem((4, 2, 2), 2, seconds_per_frame=0.2),
            MaskItem((2, 1, 4), 1, view_offset=2, is_control=True, is_lidar=True, seconds_per_frame=0.1),
            MaskItem((2, 1, 4), 1, view_offset=2, is_lidar=True, seconds_per_frame=0.1),
        ),
        cross_view_past_window_seconds=0.4,
        max_und_tokens=64,
    )
    packed = pack_state([camera, lidar])
    forward_kwargs = dict(
        hidden_states=packed,
        timestep=torch.tensor([500.0]),
        text_ids=torch.tensor([[1, 2, 3, 4, 5]]),
        multiview_layout=layout,
        packed_shapes=(tuple(camera.shape[1:]), tuple(lidar.shape[1:])),
        caption_lengths=(2, 3),
        control_latents=[torch.randn_like(camera)],
        lidar_control_latents=torch.randn_like(lidar),
        noisy_frame_mask=torch.tensor([0.0, 1.0, 0.0, 1.0]).reshape(1, 1, 4, 1, 1),
        rig_view_ids=torch.tensor([0, 1]),
    )
    layer_calls: list[int] = []
    for index, layer in enumerate(model.gen_layers):
        layer.register_forward_hook(lambda module, args, output, index=index: layer_calls.append(index))

    expected = model(**forward_kwargs)
    assert layer_calls == [0, 1]
    assert expected.shape == packed.shape

    num_steps = 6
    step = [0]
    hook = apply_sea_cache_hook(
        model,
        SeaCacheConfig(threshold=1e9, max_consecutive_cached=2),
        current_step_callback=lambda: step[0],
        current_sigma_callback=lambda: 1.0 - step[0] / num_steps,
        num_inference_steps_callback=lambda: num_steps,
    )
    model.reset_cache()
    layer_calls.clear()
    for index in range(num_steps):
        step[0] = index
        skipped = hook.skip_count
        hook.begin_step(("cond",))
        with hook.cache_context("cond"):
            output = model(**forward_kwargs)
        if hook.skip_count == skipped:
            assert torch.equal(output, expected)
        else:
            torch.testing.assert_close(output, expected, rtol=1e-6, atol=1e-6)
    assert hook.skip_count > 0
    assert hook.full_count + hook.skip_count == num_steps
    assert layer_calls == [0, 1] * hook.full_count


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("qk_norm_for_diffusion", False),
        ("qk_norm_for_text", False),
        ("position_embedding_type", "rotary"),
        ("unified_3d_mrope_reset_spatial_ids", False),
        ("joint_attn_implementation", "one_way"),
    ],
)
def test_validate_supported_config_rejects_unsupported_flags(key: str, value) -> None:
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 import Cosmos3VFMTransformer

    with pytest.raises(ValueError, match=f"{key}="):
        Cosmos3VFMTransformer._validate_supported_config({key: value})
    Cosmos3VFMTransformer._validate_supported_config({})
    Cosmos3VFMTransformer._validate_supported_config(None)


def test_edge_config_resolves_nemotron_defaults() -> None:
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3_edge import (
        Cosmos3EdgeVFMTransformer,
    )

    model = Cosmos3EdgeVFMTransformer(
        SimpleNamespace(
            tf_model_config=_tiny_cosmos3_edge_config(
                layer_norm_epsilon=1e-5,
                rope_scaling={},
                rope_parameters={"mrope_section": [24, 20, 20]},
            ),
            dtype=torch.float32,
        )
    )

    assert model.rms_norm_eps == 1e-5
    assert model.rope_theta == 100_000_000
    assert model.mrope_section == [24, 20, 20]
    assert model.latent_channel_size == 48
    assert model.latent_patch_size == 2
    assert model.temporal_compression_factor == 4


def test_edge_config_requires_backbone_type() -> None:
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3_edge import (
        Cosmos3EdgeVFMTransformer,
    )

    config = _tiny_cosmos3_edge_config()
    config.pop("backbone_type")

    with pytest.raises(ValueError, match="must declare backbone_type"):
        Cosmos3EdgeVFMTransformer(
            SimpleNamespace(
                tf_model_config=config,
                dtype=torch.float32,
            )
        )


def test_edge_und_and_gen_use_relu2_and_no_und_qk_norm() -> None:
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3_edge import (
        Cosmos3EdgeVFMTransformer,
        Cosmos3Relu2MLP,
    )

    model = Cosmos3EdgeVFMTransformer(
        SimpleNamespace(
            tf_model_config=_tiny_cosmos3_edge_config(
                num_hidden_layers=1,
                use_und_k_norm_for_gen=False,
            ),
            dtype=torch.float32,
        )
    )

    layer = model.language_model.layers[0]
    gen_layer = model.gen_layers[0]
    assert isinstance(layer.mlp, Cosmos3Relu2MLP)
    assert not hasattr(layer.mlp, "gate_proj")
    assert isinstance(gen_layer.mlp, Cosmos3Relu2MLP)
    assert not hasattr(gen_layer.mlp, "gate_proj")
    assert not hasattr(layer.self_attn, "norm_q")
    assert not hasattr(layer.self_attn, "norm_k")
    assert layer.self_attn.k_norm_und_for_gen is None


def test_edge_creates_gen_k_norm_when_enabled() -> None:
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 import RMSNorm
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3_edge import (
        Cosmos3EdgeVFMTransformer,
    )

    model = Cosmos3EdgeVFMTransformer(
        SimpleNamespace(
            tf_model_config=_tiny_cosmos3_edge_config(
                num_hidden_layers=1,
                qk_norm_for_diffusion=True,
                use_und_k_norm_for_gen=True,
            ),
            dtype=torch.float32,
        )
    )

    k_norm = model.language_model.layers[0].self_attn.k_norm_und_for_gen
    assert model.use_und_k_norm_for_gen is True
    assert isinstance(k_norm, RMSNorm)
    assert isinstance(model.gen_layers[0].cross_attention.norm_q, RMSNorm)
    assert isinstance(model.gen_layers[0].cross_attention.norm_k, RMSNorm)


def test_edge_supports_no_gen_qk_norm_variant() -> None:
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3_edge import (
        Cosmos3EdgeVFMTransformer,
    )

    model = Cosmos3EdgeVFMTransformer(
        SimpleNamespace(
            tf_model_config=_tiny_cosmos3_edge_config(
                num_hidden_layers=1,
                qk_norm_for_diffusion=False,
                use_und_k_norm_for_gen=False,
            ),
            dtype=torch.float32,
        )
    )

    assert model.qk_norm_for_diffusion is False
    assert model.language_model.layers[0].self_attn.k_norm_und_for_gen is None
    assert model.gen_layers[0].cross_attention.qk_norm is False
    assert not hasattr(model.gen_layers[0].cross_attention, "norm_q")
    assert not hasattr(model.gen_layers[0].cross_attention, "norm_k")


def test_edge_validates_required_relu2_weights() -> None:
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3_edge import (
        Cosmos3EdgeVFMTransformer,
    )

    model = object.__new__(Cosmos3EdgeVFMTransformer)
    nn.Module.__init__(model)
    model.num_hidden_layers = 1
    model.qk_norm_for_diffusion = True
    model.use_und_k_norm_for_gen = True

    complete = {
        "transformer.language_model.layers.0.mlp.up_proj.weight",
        "transformer.language_model.layers.0.mlp.down_proj.weight",
        "transformer.language_model.layers.0.self_attn.k_norm_und_for_gen.weight",
        "transformer.gen_layers.0.mlp.up_proj.weight",
        "transformer.gen_layers.0.mlp.down_proj.weight",
    }
    model.validate_loaded_weights(complete)

    mlp_weights = complete - {
        "transformer.language_model.layers.0.self_attn.k_norm_und_for_gen.weight",
    }
    for missing_weight in mlp_weights:
        with pytest.raises(ValueError, match="missing required weights"):
            model.validate_loaded_weights(complete - {missing_weight})

    missing_k_norm = complete - {"transformer.language_model.layers.0.self_attn.k_norm_und_for_gen.weight"}
    with pytest.raises(ValueError, match=r"self_attn\.k_norm_und_for_gen"):
        model.validate_loaded_weights(missing_k_norm)

    model.use_und_k_norm_for_gen = False
    model.validate_loaded_weights(missing_k_norm)


def test_edge_weight_validation_skips_pp_missing_layers(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.model_executor.models import utils as model_utils
    from vllm.model_executor.models.utils import PPMissingLayer

    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3_edge import (
        Cosmos3EdgeVFMTransformer,
    )

    def _make_stage(*, first: bool) -> Cosmos3EdgeVFMTransformer:
        model = object.__new__(Cosmos3EdgeVFMTransformer)
        nn.Module.__init__(model)
        model.num_hidden_layers = 2
        model.qk_norm_for_diffusion = True
        model.use_und_k_norm_for_gen = True
        # PP=2 layout from make_layers: each stage owns one GEN layer and the
        # UND backbone lives only on the first stage.
        model.language_model = nn.Linear(1, 1) if first else PPMissingLayer()
        model.gen_layers = nn.ModuleList(
            [nn.Linear(1, 1), PPMissingLayer()] if first else [PPMissingLayer(), nn.Linear(1, 1)]
        )
        return model

    first_stage = _make_stage(first=True)
    last_stage = _make_stage(first=False)

    # Simulate a stale cache lookup without mutating vLLM's process-global
    # id-keyed cache, which would leak the same failure into later tests.
    monkeypatch.setattr(model_utils, "get_pp_missing_layer_names", lambda _model: [])

    first_loaded = {
        f"transformer.language_model.layers.{i}.{suffix}.weight"
        for i in range(2)
        for suffix in ("mlp.up_proj", "mlp.down_proj", "self_attn.k_norm_und_for_gen")
    } | {
        "transformer.gen_layers.0.mlp.up_proj.weight",
        "transformer.gen_layers.0.mlp.down_proj.weight",
    }
    last_loaded = {
        "transformer.gen_layers.1.mlp.up_proj.weight",
        "transformer.gen_layers.1.mlp.down_proj.weight",
    }

    first_stage.validate_loaded_weights(first_loaded)
    last_stage.validate_loaded_weights(last_loaded)

    # Layers this stage owns are still required.
    with pytest.raises(ValueError, match=r"gen_layers\.1\.mlp\.up_proj"):
        last_stage.validate_loaded_weights(last_loaded - {"transformer.gen_layers.1.mlp.up_proj.weight"})
    with pytest.raises(ValueError, match=r"language_model\.layers\.1\.mlp\.down_proj"):
        first_stage.validate_loaded_weights(first_loaded - {"transformer.language_model.layers.1.mlp.down_proj.weight"})


def test_edge_gen_cached_k_is_normalized_but_reasoner_uses_raw_k() -> None:
    from vllm_omni.diffusion.models.cosmos3.norm import QKRMSNorm
    from vllm_omni.diffusion.models.cosmos3.rope import Cosmos3RotaryEmbedding
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3_edge import (
        Cosmos3EdgeCausalAttention,
    )

    class ScaleProjection(nn.Module):
        def __init__(self, scale: float) -> None:
            super().__init__()
            self.scale = scale

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.scale

    class IdentityOutput(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class RawKAttention(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            del v
            return q + k

    attn = object.__new__(Cosmos3EdgeCausalAttention)
    nn.Module.__init__(attn)
    attn.hidden_size = 4
    attn.num_heads = 2
    attn.num_kv_heads = 2
    attn.head_dim = 2
    attn.num_heads_local = 2
    attn.num_kv_heads_local = 2
    attn.to_q = ScaleProjection(1.0)
    attn.to_k = ScaleProjection(1.0)
    attn.to_v = ScaleProjection(1.0)
    attn.to_out = IdentityOutput()
    attn.k_norm_und_for_gen = QKRMSNorm(2, eps=1e-5)
    attn.rotary_embedding = Cosmos3RotaryEmbedding()
    attn.attn = RawKAttention()

    hidden_states = torch.tensor(
        [[[1.0, 2.0, 3.0, 4.0], [2.0, 1.0, 4.0, 3.0]]],
        dtype=torch.float32,
    )
    freqs_cos = torch.ones(1, 2, 1, 2)
    freqs_sin = torch.zeros(1, 2, 1, 2)

    reasoner_out, gen_k, gen_v = attn(hidden_states, freqs_cos, freqs_sin)
    attn.to_k.scale = 3.0
    scaled_reasoner_out, scaled_gen_k, scaled_gen_v = attn(hidden_states, freqs_cos, freqs_sin)

    torch.testing.assert_close(gen_k, scaled_gen_k)
    torch.testing.assert_close(gen_v, scaled_gen_v)
    assert not torch.allclose(reasoner_out, scaled_reasoner_out)


def test_transformer_sharding_offload_and_patch_round_trip_contracts() -> None:
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 import Cosmos3LanguageModel, Cosmos3VFMTransformer
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3_edge import (
        Cosmos3EdgeLanguageModel,
        Cosmos3EdgeVFMTransformer,
    )

    for transformer_cls, language_model_cls in (
        (Cosmos3VFMTransformer, Cosmos3LanguageModel),
        (Cosmos3EdgeVFMTransformer, Cosmos3EdgeLanguageModel),
    ):
        model = object.__new__(transformer_cls)
        nn.Module.__init__(model)
        model.language_model = nn.Module()
        model.language_model.layers = nn.ModuleList([nn.Linear(2, 2) for _ in range(2)])
        model.gen_layers = nn.ModuleList([nn.Linear(2, 2)])
        model.norm_moe_gen = nn.LayerNorm(2)

        matched = [
            name
            for name, module in model.named_modules()
            if any(condition(name, module) for condition in model._hsdp_shard_conditions)
        ]
        assert matched == ["language_model.layers.0", "language_model.layers.1", "gen_layers.0"]
        assert transformer_cls._layerwise_offload_blocks_attrs == ["gen_layers"]
        assert language_model_cls._layerwise_offload_blocks_attrs == ["layers"]
        assert transformer_cls._repeated_blocks == ["Cosmos3GenDecoderLayer"]

        model.latent_patch_size = 2
        model.latent_channel_size = 3
        latents = torch.arange(1 * 3 * 1 * 3 * 5, dtype=torch.float32).reshape(1, 3, 1, 3, 5)
        torch.testing.assert_close(
            model.unpatchify(model.patchify(latents, t=1, h=3, w=5), t=1, h=3, w=5),
            latents,
        )


def test_gen_sp_plan_auto_pads_hidden_states_and_rope_together() -> None:
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 import Cosmos3VFMTransformer

    prepare_plan = Cosmos3VFMTransformer._sp_plan["gen_sp_prepare"]
    assert set(prepare_plan) == {0, 1, 2}
    assert all(spec.auto_pad for spec in prepare_plan.values())
    assert [prepare_plan[index].split_dim for index in range(3)] == [1, 1, 1]


def test_gen_sp_prepare_resets_branch_local_padding_metadata() -> None:
    from vllm_omni.diffusion.forward_context import ForwardContext, override_forward_context
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 import Cosmos3GenSPPrepare

    ctx = ForwardContext(sp_padding_size=1, sp_original_seq_len=12121)
    hidden = torch.zeros(1, 4, 8)
    rope = torch.zeros(1, 4, 1, 2)
    with override_forward_context(ctx):
        output = Cosmos3GenSPPrepare()(hidden, rope, rope)

    assert output[0] is hidden
    assert output[1] is rope
    assert output[2] is rope
    assert ctx.sp_padding_size == 0
    assert ctx.sp_original_seq_len is None


@pytest.mark.parametrize(
    ("ulysses", "ring", "allgather", "padding", "suffix"),
    [(2, 1, 1, 1, 1), (2, 1, 1, 0, 0), (2, 2, 1, 1, 0), (2, 1, 2, 1, 0)],
)
@pytest.mark.parametrize("sparse", [False, True])
def test_sp_attention_padding_metadata(
    ulysses: int, ring: int, allgather: int, padding: int, suffix: int, sparse: bool
) -> None:
    from vllm_omni.diffusion.data import BlockSparseAttentionSpec
    from vllm_omni.diffusion.forward_context import ForwardContext, override_forward_context
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 import Cosmos3CrossAttention

    class RecordingAttention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.metadata: Any | None = None

        def for_layout(self, layout=None):
            assert layout is None
            return self

        def forward(self, query, key, value, metadata):
            del key, value
            self.metadata = metadata
            return query

    module = object.__new__(Cosmos3CrossAttention)
    nn.Module.__init__(module)
    module.num_heads_local = 2
    module.head_dim = 4
    recording_attention = RecordingAttention()
    if sparse:
        recording_attention.attn_spec = BlockSparseAttentionSpec(name="block_sparse")
    module.attn = recording_attention

    q = torch.zeros(1, 2, 2, 4)
    k = torch.zeros_like(q)
    v = torch.zeros_like(q)
    k_und = torch.zeros(1, 3, 2, 4)
    v_und = torch.zeros_like(k_und)
    parallel = SimpleNamespace(
        ulysses_degree=ulysses, ring_degree=ring, allgather_degree=allgather, ulysses_mode="strict"
    )
    ctx = ForwardContext(
        omni_diffusion_config=SimpleNamespace(parallel_config=parallel),
        sp_padding_size=padding,
        sp_original_seq_len=4 - padding,
    )
    with override_forward_context(ctx):
        output = module._forward_sp(q, k, v, k_und, v_und)

    assert output.shape == (1, 2, 8)
    metadata = recording_attention.metadata
    assert metadata is not None
    assert metadata.ulysses_suffix_padding == (0 if sparse else suffix)
    assert metadata.extra == {"protected_kv_prefix": 3, "ulysses_sp_padding": padding if sparse else 0}
    if padding and not suffix and not sparse:
        assert metadata.attn_mask.tolist() == [[True, True, True, False]]
        assert metadata.joint_attn_mask.tolist() == [[True, True, True]]
    else:
        assert metadata.attn_mask is None
        assert metadata.joint_attn_mask is None


def test_ulysses_suffix_padding_matches_unpadded_attention(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
    from vllm_omni.diffusion.attention.layer import Attention

    # Post-all-to-all tensors: three real GEN queries and two extra UND keys.
    q = torch.tensor([1.0, -1.0, 2.0, 99.0]).view(1, 4, 1, 1)
    k = torch.tensor([-2.0, 1.0, 0.0, 3.0, -1.0, 99.0]).view(1, 6, 1, 1)
    v = torch.tensor([11.0, 7.0, 2.0, 5.0, 3.0, 999.0]).view_as(k)
    expected = (q.flatten()[:3, None] * k.flatten()[None, :5]).softmax(-1) @ v.flatten()[:5]

    strategy = SimpleNamespace(
        name="ulysses",
        enabled=True,
        pre_attention=lambda q, k, v, md: (q, k, v, md, None),
        post_attention=lambda output, ctx: output,
    )
    layer = Attention(num_heads=1, head_size=1, softmax_scale=1.0, causal=False)
    monkeypatch.setattr(layer, "_get_active_parallel_strategy", lambda: strategy)

    def local_attention(q, k, v, metadata):
        assert (q.size(1), k.size(1), v.size(1)) == (3, 5, 5)
        return torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        ).transpose(1, 2)

    monkeypatch.setattr(layer, "_run_local_attention", local_attention)
    output = layer(q, k, v, AttentionMetadata(ulysses_suffix_padding=1))
    torch.testing.assert_close(output.flatten(), torch.cat((expected, torch.zeros(1))))


def test_ulysses_2d_mask_uses_key_length_with_kv_only_joint_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
    from vllm_omni.diffusion.attention.parallel import ulysses

    def fake_all_to_all(
        _group: object,
        tensor: torch.Tensor,
        _scatter_idx: int,
        _gather_idx: int,
        _use_sync: bool,
    ) -> torch.Tensor:
        return torch.cat([tensor, tensor], dim=1)[:, :, :1]

    monkeypatch.setattr(ulysses.SeqAllToAll4D, "apply", staticmethod(fake_all_to_all))
    strategy = ulysses.UlyssesParallelAttention(
        sp_group=SimpleNamespace(
            ulysses_group=object(),
            ulysses_world_size=2,
            ulysses_rank=0,
            ring_world_size=1,
        ),
        scatter_idx=2,
        gather_idx=1,
        use_sync=False,
    )
    query = torch.zeros(1, 2, 2, 4)
    key = torch.zeros_like(query)
    value = torch.zeros_like(query)
    joint_query = torch.zeros(1, 0, 2, 4)
    joint_key = torch.zeros(1, 3, 2, 4)
    metadata = AttentionMetadata(
        attn_mask=torch.tensor([[True, True, True, False]]),
        joint_attn_mask=torch.ones(1, 3, dtype=torch.bool),
        joint_query=joint_query,
        joint_key=joint_key,
        joint_value=torch.zeros_like(joint_key),
        joint_strategy="front",
    )

    query_out, key_out, _, metadata_out, _ = strategy.pre_attention(query, key, value, metadata)

    assert query_out.shape[1] == 4
    assert key_out.shape[1] == 7
    assert metadata_out is not None
    assert metadata_out.attn_mask.tolist() == [[True, True, True, True, True, True, False]]


def test_forward_returns_video_prediction(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3

    monkeypatch.setattr(transformer_cosmos3, "_get_ulysses_state", lambda: (1, 0, None))

    output = transformer_cosmos3.Cosmos3VFMTransformer(
        SimpleNamespace(tf_model_config=_tiny_cosmos3_config(), dtype=torch.float32)
    )(
        hidden_states=torch.zeros(1, 2, 1, 2, 2),
        timestep=torch.tensor([1.0]),
        text_ids=torch.tensor([[1, 2]], dtype=torch.long),
        text_mask=torch.ones(1, 2, dtype=torch.long),
        video_shape=(1, 2, 2),
        fps=24.0,
    )

    assert tuple(output.shape) == (1, 2, 1, 2, 2)


@pytest.mark.parametrize("use_graphs", [False, True])
def test_cache_execution_residual_spans_final_gen_norm(monkeypatch: pytest.MonkeyPatch, use_graphs: bool) -> None:
    from vllm_omni.diffusion.cache.teacache.extractors import extract_cosmos3_context
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3

    class TrackingNorm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            return hidden_states + 5.0

    monkeypatch.setattr(transformer_cosmos3, "_get_ulysses_state", lambda: (1, 0, None))
    model = transformer_cosmos3.Cosmos3VFMTransformer(
        SimpleNamespace(tf_model_config=_tiny_cosmos3_config(), dtype=torch.float32)
    )
    norm = TrackingNorm()
    model.norm_moe_gen = norm
    captured: dict[str, torch.Tensor] = {}

    def run_gen_layers(hidden_gen: torch.Tensor, **kwargs) -> torch.Tensor:
        del kwargs
        captured["input"] = hidden_gen.detach().clone()
        return hidden_gen + 2.0

    monkeypatch.setattr(model, "_run_gen_layers", run_gen_layers)
    if use_graphs:
        from vllm_omni.diffusion.cuda_graph import GraphedForward

        monkeypatch.setattr(current_omni_platform, "get_graphed_forward_cls", lambda: GraphedForward)
        model.enable_cuda_graphs(torch.device("cpu"))
    forward_kwargs = {
        "hidden_states": torch.zeros(1, 2, 1, 2, 2),
        "timestep": torch.tensor([1.0]),
        "text_ids": torch.tensor([[1, 2]], dtype=torch.long),
        "text_mask": torch.ones(1, 2, dtype=torch.long),
        "video_shape": (1, 2, 2),
        "fps": 24.0,
    }

    full_output = model(**forward_kwargs)

    assert norm.calls == 1
    norm.calls = 0

    ctx = extract_cosmos3_context(model, **forward_kwargs)
    execution_input = ctx.hidden_states.detach().clone()
    execution_output = ctx.run_transformer_blocks()[0]
    residual = execution_output - execution_input
    extracted_output = ctx.postprocess(execution_output)

    assert norm.calls == 1
    expected_residual = ((captured["input"] + 2.0) + 5.0) - captured["input"]
    assert torch.equal(residual, expected_residual)
    assert torch.equal(extracted_output, full_output)

    norm.calls = 0

    def fail_if_gen_layers_run(*args, **kwargs):
        del args, kwargs
        raise AssertionError("SeaCache hit unexpectedly executed GEN layers")

    monkeypatch.setattr(model, "_run_gen_layers", fail_if_gen_layers_run)

    cached_ctx = extract_cosmos3_context(model, **forward_kwargs)
    cached_output = cached_ctx.postprocess(cached_ctx.hidden_states + residual)

    assert norm.calls == 0
    if use_graphs:
        assert model._gen_graph.eager_calls == 2
    assert torch.equal(cached_output, full_output)
    for name in ("_seacache_skip", "_seacache_record", "_seacache_residual", "_seacache_last_residual"):
        assert not hasattr(model, name)


@pytest.mark.parametrize("sequence_length", [16, 17])
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("rank", [0, 3])
@pytest.mark.parametrize("seacache", [False, True])
@pytest.mark.parametrize("control_count", [0, 1, 2])
@pytest.mark.parallel
@torch.inference_mode()
def test_sp_releases_full_gen_embedding_during_stack(
    monkeypatch, sequence_length, batch, rank, seacache, control_count
) -> None:
    from vllm_omni.diffusion.attention import selector
    from vllm_omni.diffusion.cache.seacache import SeaCacheConfig, apply_sea_cache_hook
    from vllm_omni.diffusion.distributed import parallel_state, sp_sharding
    from vllm_omni.diffusion.distributed.sp_plan import SequenceParallelConfig
    from vllm_omni.diffusion.forward_context import get_forward_context, set_forward_context
    from vllm_omni.diffusion.hooks import sequence_parallel
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3

    full_refs: list[weakref.ReferenceType[torch.Tensor]] = []
    full_pointers: list[int] = []
    layer_calls = 0
    total_length = sequence_length * (control_count + 1)
    uses_sp = control_count <= 1

    class CheckingLayer(nn.Module):
        def forward(self, hidden, **kwargs):
            nonlocal layer_calls
            layer_calls += 1
            if full_refs:
                # Inspect lifetime inside the production stack while the
                # caller's prepared state is still live.
                assert full_refs[-1]() is None
                if layer_calls % 2 == 1:
                    assert hidden.untyped_storage().data_ptr() != full_pointers[-1]
                assert hidden.shape == (batch, (total_length + 3) // 4, 8)
                assert hidden.untyped_storage().nbytes() == hidden.numel() * hidden.element_size()
                assert kwargs["freqs_cos"].shape[1] == kwargs["freqs_sin"].shape[1] == hidden.shape[1]
            elif not uses_sp:
                assert hidden.shape == (batch, total_length, 8)
            return hidden + 1

    monkeypatch.setattr(transformer_cosmos3, "_get_ulysses_state", lambda: (1, 0, None))
    model = transformer_cosmos3.Cosmos3VFMTransformer(
        SimpleNamespace(tf_model_config=_tiny_cosmos3_config(), dtype=torch.float32)
    )
    model.gen_layers = nn.ModuleList([CheckingLayer(), CheckingLayer()])
    model.cached_kv = [(torch.empty(0), torch.empty(0)) for _ in model.gen_layers]
    inputs = {
        "hidden_states": torch.randn(batch, 2, 1, 1, sequence_length),
        "timestep": torch.ones(batch),
        "text_ids": torch.ones(batch, 2, dtype=torch.long),
        "text_mask": torch.ones(batch, 2, dtype=torch.long),
        "video_shape": (1, 1, sequence_length),
        "control_latents": [torch.randn(batch, 2, 1, 1, sequence_length) for _ in range(control_count)],
    }
    gathered_reference = []
    normalized_reference = []
    handle = model.gen_sp_gather.register_forward_pre_hook(
        lambda module, args: gathered_reference.append(args[0].clone())
    )
    norm_handle = model.norm_moe_gen.register_forward_hook(
        lambda module, args, output: normalized_reference.append(output.clone())
    )
    expected = model(**inputs)
    handle.remove()
    norm_handle.remove()

    class MaskBackend:
        @staticmethod
        def supports_attention_mask(spec):
            return True

    monkeypatch.setattr(transformer_cosmos3, "_get_ulysses_state", lambda: (4, rank, None))
    monkeypatch.setattr(parallel_state, "get_sequence_parallel_world_size", lambda: 4)
    monkeypatch.setattr(parallel_state, "get_sequence_parallel_rank", lambda: rank)
    monkeypatch.setattr(parallel_state, "get_ring_parallel_world_size", lambda: 1)
    monkeypatch.setattr(sp_sharding, "get_sequence_parallel_world_size", lambda: 4)
    monkeypatch.setattr(sp_sharding, "get_sequence_parallel_rank", lambda: rank)
    monkeypatch.setattr(selector, "get_attn_backend_for_capability", lambda **kwargs: MaskBackend())

    def gather(hidden, dim, validate):
        shard_length = hidden.shape[1]
        start = rank * shard_length
        valid_length = min(shard_length, total_length - start)
        reference = normalized_reference[0] if seacache else gathered_reference[0]
        torch.testing.assert_close(hidden[:, :valid_length], reference[:, start : start + valid_length])
        # Supply the other ranks' outputs without retaining the original input.
        return torch.nn.functional.pad(reference, (0, 0, 0, -total_length % 4))

    monkeypatch.setattr(sequence_parallel, "sp_gather", gather)
    sequence_parallel.apply_sequence_parallel(model, SequenceParallelConfig(ulysses_degree=4), model._sp_plan)

    def record_full_embedding(module, args):
        full_refs.append(weakref.ref(args[0]))
        full_pointers.append(args[0].untyped_storage().data_ptr())

    model.gen_sp_prepare.register_forward_pre_hook(record_full_embedding)
    metadata = SimpleNamespace(step=0)
    if seacache:
        sea_hook = apply_sea_cache_hook(
            model,
            SeaCacheConfig(threshold=100.0, residual_order=0),
            current_step_callback=lambda: metadata.step,
            current_sigma_callback=lambda: 1.0,
            num_inference_steps_callback=lambda: 4,
        )
        sea_hook.state_manager.set_context("cond")
    layer_calls = 0
    for step in range(4 if seacache else 2):
        metadata.step = step
        with set_forward_context():
            output = model(**inputs)
            torch.testing.assert_close(output, expected)
            assert get_forward_context()._sp_shard_depth == 0
            if seacache:
                if uses_sp:
                    assert full_refs[-1]() is None
                history = sea_hook.state_manager.get_state().history
                assert history
                residual = history[-1][1]
                assert residual.shape == (batch, (total_length + 3) // 4 if uses_sp else total_length, 8)
                assert residual.untyped_storage().nbytes() == residual.numel() * residual.element_size()
    assert layer_calls == 4
    assert len(full_refs) == ((4 if seacache else 2) if uses_sp else 0)
    if seacache:
        assert sea_hook.full_count == sea_hook.skip_count == 2


def test_no_cache_still_runs_final_gen_norm_once(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3

    class CountingNorm(nn.Module):
        def __init__(self, original: nn.Module) -> None:
            super().__init__()
            self.original = original
            self.calls = 0

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            return self.original(hidden_states)

    monkeypatch.setattr(transformer_cosmos3, "_get_ulysses_state", lambda: (1, 0, None))
    model = transformer_cosmos3.Cosmos3VFMTransformer(
        SimpleNamespace(tf_model_config=_tiny_cosmos3_config(), dtype=torch.float32)
    )
    norm = CountingNorm(model.norm_moe_gen)
    model.norm_moe_gen = norm

    output = model(
        hidden_states=torch.zeros(1, 2, 1, 2, 2),
        timestep=torch.tensor([1.0]),
        text_ids=torch.tensor([[1, 2]], dtype=torch.long),
        text_mask=torch.ones(1, 2, dtype=torch.long),
        video_shape=(1, 2, 2),
        fps=24.0,
    )

    assert norm.calls == 1
    assert tuple(output.shape) == (1, 2, 1, 2, 2)


@pytest.fixture
def npu_ffn_platform(monkeypatch):
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3 as tr

    platform = Mock(wraps=tr.current_omni_platform)
    platform.is_npu.return_value = True
    monkeypatch.setattr(tr, "current_omni_platform", platform)
    monkeypatch.setattr(tr, "build_attention", nn.Identity)


@pytest.mark.parametrize(
    ("options", "packed"),
    [
        pytest.param({}, True, id="ordinary"),
        pytest.param({"enable_layerwise_offload": True}, True, id="ordinary-layerwise"),
        pytest.param({"enable_distributed_layerwise_offload": True}, False, id="dit-dlo"),
        pytest.param({"enable_submodule_offload": True}, False, id="dit-submodule"),
        pytest.param(
            {
                "diffusion_offload_config": {
                    "mode": "layer",
                    "components": ["text_encoder"],
                    "layer_options": {"text_encoder": {"weight_transfer": "allgather"}},
                }
            },
            True,
            id="encoder-only-dlo",
        ),
        pytest.param({"hsdp_weight_load_strategy": "pre_sharded"}, True, id="hsdp-disabled"),
        pytest.param({"parallel_config": SimpleNamespace(use_hsdp=True)}, True, id="full-hsdp"),
        pytest.param(
            {"parallel_config": SimpleNamespace(use_hsdp=True), "hsdp_weight_load_strategy": "pre_sharded"},
            False,
            id="pre-sharded-hsdp",
        ),
    ],
)
def test_npu_ffn_loader_contract(options, packed, npu_ffn_platform, tmp_path):
    from safetensors.torch import save_file

    from vllm_omni.diffusion.model_loader.host_weight_plan import (
        build_checkpoint_binding_plan,
        build_checkpoint_mmap_plan,
    )
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3 as tr
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import Cosmos3OmniDiffusersPipeline

    cfg = SimpleNamespace(tf_model_config=_tiny_cosmos3_config(num_hidden_layers=1), dtype=torch.float32, **options)
    dit = tr.Cosmos3VFMTransformer(cfg)
    und, gen = dit.language_model.layers[0].mlp, dit.gen_layers[0].mlp
    if packed:
        assert type(und) is type(gen) is tr.Cosmos3NPUFusedGatedMLP
        return

    pipe = Cosmos3OmniDiffusersPipeline.__new__(Cosmos3OmniDiffusersPipeline)
    nn.Module.__init__(pipe)
    pipe.transformer = dit
    target = nn.Module()
    target.language_model = nn.Module()
    target.language_model.layers = nn.ModuleList([nn.Module()])
    target.language_model.layers[0].mlp = und
    target.gen_layers = nn.ModuleList([nn.Module()])
    target.gen_layers[0].mlp = gen
    weights, expected_keys = {}, {}
    for path, ckpt in (("language_model.layers.0.mlp", "mlp"), ("gen_layers.0.mlp", "mlp_moe_gen")):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            key = f"model.layers.0.{ckpt}.{proj}.weight"
            shape = (8, 16) if proj == "down_proj" else (16, 8)
            weights[key] = torch.zeros(shape, dtype=cfg.dtype)
            expected_keys[f"transformer.{path}.{proj}.weight"] = key
    save_file(weights, str(tmp_path / "model.safetensors"))
    args = dict(
        dit_modules=[("transformer", target)],
        sources=[SimpleNamespace(model_or_path=str(tmp_path), prefix="transformer.")],
        model_path=str(tmp_path),
        tensor_parallel_size=1,
        online_quantization=False,
    )
    if options.get("hsdp_weight_load_strategy") == "pre_sharded":
        result = build_checkpoint_binding_plan(pipe, **args)
    else:
        result = build_checkpoint_mmap_plan(pipe, use_hsdp=False, **args)
    assert result.plan is not None, result.fallback_reason
    assert type(und) is type(gen) is tr.Cosmos3GatedMLP
    assert {k: b.checkpoint_key for k, b in result.plan.bindings.items()} == expected_keys
    assert all(b.transform is None for b in result.plan.bindings.values())


@pytest.mark.parametrize("offload", ["enable_distributed_layerwise_offload", "enable_submodule_offload"])
@pytest.mark.parametrize("allgather", [False, True], ids=["rank-local", "allgather"])
def test_full_hsdp_ffn_offload(offload, allgather, npu_ffn_platform, monkeypatch, tmp_path):
    from safetensors.torch import save_file
    from vllm.config.load import LoadConfig

    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig, TransformerConfig
    from vllm_omni.diffusion.model_loader import diffusers_loader
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3 as tr
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import Cosmos3OmniDiffusersPipeline
    from vllm_omni.diffusion.offloader.base import OffloadConfig

    cfg = OmniDiffusionConfig(
        model=str(tmp_path),
        parallel_config=DiffusionParallelConfig(use_hsdp=True, hsdp_shard_size=2),
        hsdp_weight_load_strategy="full",
        dtype=torch.float32,
        dlo_use_allgather=allgather,
        **{offload: True},
    )
    if allgather:
        with pytest.raises(ValueError, match="AllGather is incompatible with HSDP"):
            OffloadConfig.from_od_config(cfg)
        return

    assert not OffloadConfig.from_od_config(cfg).dlo_use_allgather
    cfg.tf_model_config = TransformerConfig.from_dict(_tiny_cosmos3_config(num_hidden_layers=1))
    loader = diffusers_loader.DiffusersPipelineLoader(LoadConfig(), cfg)
    pipe = Cosmos3OmniDiffusersPipeline.__new__(Cosmos3OmniDiffusersPipeline)
    nn.Module.__init__(pipe)
    pipe.transformer = tr.Cosmos3VFMTransformer(cfg)
    pipe.weights_sources = [loader.ComponentSource(str(tmp_path), subfolder=None, revision=None, prefix="transformer.")]
    weights = {k: torch.ones_like(v) for k, v in pipe.transformer.named_parameters() if ".mlp." not in k}
    for part, value in (("mlp", 1.0), ("mlp_moe_gen", 4.0)):
        prefix = f"model.layers.0.{part}"
        weights[f"{prefix}.gate_proj.weight"] = torch.full((16, 8), value)
        weights[f"{prefix}.up_proj.weight"] = torch.full((16, 8), value + 1)
        weights[f"{prefix}.down_proj.weight"] = torch.full((8, 16), value + 2)
    save_file(weights, str(tmp_path / "model.safetensors"))

    def check_before_sharding(dit, config, *, target_device):
        for mlp, value in ((dit.language_model.layers[0].mlp, 1.0), (dit.gen_layers[0].mlp, 4.0)):
            assert isinstance(mlp, tr.Cosmos3NPUFusedGatedMLP)
            gate, up = mlp.gate_up_proj.weight.chunk(2)
            assert torch.all(gate == value)
            assert torch.all(up == value + 1)
            assert torch.all(mlp.down_proj.weight == value + 2)

    shard = Mock(side_effect=check_before_sharding)
    monkeypatch.setattr(loader, "_init_from_load_format", Mock(return_value=pipe))
    monkeypatch.setattr(diffusers_loader, "apply_hsdp_to_model", shard)
    for planner in ("build_checkpoint_binding_plan", "build_checkpoint_mmap_plan"):
        monkeypatch.setattr(diffusers_loader, planner, Mock(side_effect=AssertionError(planner)))
    loader.load_model("cpu", device=torch.device("cpu"))
    shard.assert_called_once()


@pytest.mark.parametrize("variant", ["auto", "bimanual"])
def test_sim_ffn_loader_contract(variant, npu_ffn_platform, monkeypatch):
    if variant == "auto":
        from vllm_omni.diffusion.models.cosmos3_nano_sim_auto import pipeline_cosmos3_nano_sim_auto as auto

        pipeline_cls = auto.Cosmos3NanoSimAutoPipeline
        transformer_cls = auto.Cosmos3NanoSimAutoTransformer
        manifest_cls = auto.Cosmos3NanoSimAutoManifest
    else:
        from vllm_omni.diffusion.models.cosmos3_nano_sim_bimanual import pipeline_cosmos3_nano_sim_bimanual as bimanual

        pipeline_cls = bimanual.Cosmos3NanoSimBimanualPipeline
        transformer_cls = bimanual.Cosmos3NanoSimBimanualTransformer
        manifest_cls = bimanual.Cosmos3NanoSimBimanualManifest

    manifest = Mock(
        temporal_compression_factor=4,
        latent_patch_size=1,
        latent_channels=2,
        max_action_dim=64,
        lidar=None,
        rig_view_embedding=None,
    )
    monkeypatch.setattr(manifest_cls, "from_od_config", Mock(return_value=manifest))
    cfg = SimpleNamespace(
        tf_model_config=_tiny_cosmos3_config(num_hidden_layers=1, action_gen=variant == "bimanual"),
        dtype=torch.float32,
    )
    pipe = pipeline_cls.__new__(pipeline_cls)
    nn.Module.__init__(pipe)
    pipe.transformer = transformer_cls(cfg, temporal_compression_factor=4)
    weights = {name: torch.ones_like(p) for name, p in pipe.named_parameters() if ".mlp." not in name}
    for i, path in enumerate(("mlp", "mlp_moe_gen")):
        for j, proj in enumerate(("gate_proj", "up_proj", "down_proj")):
            shape = (8, 16) if proj == "down_proj" else (16, 8)
            weights[f"transformer.model.layers.0.{path}.{proj}.weight"] = torch.full(shape, float(3 * i + j + 1))

    pipe.load_weights(iter(weights.items()))
    for i, layer in enumerate((pipe.transformer.language_model.layers[0], pipe.transformer.gen_layers[0])):
        for j, proj in enumerate(("gate_proj", "up_proj", "down_proj")):
            assert torch.all(getattr(layer.mlp, proj).weight == 3 * i + j + 1)


@pytest.mark.parametrize("dit_dlo", [False, True], ids=["ordinary", "dit-dlo"])
def test_edge_ffn_loader_contract(dit_dlo, npu_ffn_platform, monkeypatch):
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3_edge as edge

    monkeypatch.setattr(edge, "FrameworkAttention", nn.Identity)
    dit = edge.Cosmos3EdgeVFMTransformer(
        SimpleNamespace(
            tf_model_config=_tiny_cosmos3_edge_config(num_hidden_layers=1),
            dtype=torch.float32,
            enable_distributed_layerwise_offload=dit_dlo,
        )
    )
    assert type(dit.gen_layers[0].mlp) is type(dit.language_model.layers[0].mlp) is edge.Cosmos3Relu2MLP


def test_qwen_gen_mlp_remains_gated(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3 as tr
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 import Cosmos3GatedMLP, Cosmos3VFMTransformer

    monkeypatch.setattr(tr.current_omni_platform, "is_npu", lambda: False)
    monkeypatch.setattr(tr, "build_attention", nn.Identity)
    model = Cosmos3VFMTransformer(
        SimpleNamespace(tf_model_config=_tiny_cosmos3_config(num_hidden_layers=1), dtype=torch.float32)
    )

    assert isinstance(model.gen_layers[0].mlp, Cosmos3GatedMLP)
    assert hasattr(model.gen_layers[0].mlp, "gate_proj")


@pytest.mark.parametrize("edge", [False, True])
@pytest.mark.parametrize(
    "use_hsdp,strategy", [(False, "full"), (False, "pre_sharded"), (True, "full"), (True, "pre_sharded")]
)
def test_cosmos3_releases_blocks_only_for_pre_sharded_hsdp(edge, use_hsdp, strategy, monkeypatch):
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3, transformer_cosmos3_edge
    from vllm_omni.diffusion.models.utils import release_module_parameters_to_meta

    released = []

    def release_and_check(block):
        parameters = dict(block.named_parameters())
        metadata = {name: dict(parameter.__dict__) for name, parameter in parameters.items()}
        release_module_parameters_to_meta(block)
        for name, parameter in block.named_parameters():
            assert parameter is parameters[name]
            assert parameter.device.type == "meta"
            assert parameter.__dict__ == metadata[name]
        released.append(block)

    monkeypatch.setattr(transformer_cosmos3, "release_module_parameters_to_meta", release_and_check)
    monkeypatch.setattr(transformer_cosmos3_edge, "release_module_parameters_to_meta", release_and_check)
    model_cls = (
        transformer_cosmos3_edge.Cosmos3EdgeVFMTransformer if edge else transformer_cosmos3.Cosmos3VFMTransformer
    )
    config = _tiny_cosmos3_edge_config if edge else _tiny_cosmos3_config
    model = model_cls(
        SimpleNamespace(
            tf_model_config=config(num_hidden_layers=1),
            dtype=torch.float32,
            parallel_config=SimpleNamespace(use_hsdp=use_hsdp),
            hsdp_weight_load_strategy=strategy,
        )
    )
    blocks = [*model.language_model.layers, *model.gen_layers]
    expected_meta = use_hsdp and strategy == "pre_sharded"
    assert len(released) == (len(blocks) if expected_meta else 0)
    assert all((p.device.type == "meta") == expected_meta for block in blocks for p in block.parameters())
    assert model.time_embedder.linear_1.weight.device.type != "meta"
    assert all(buffer.device.type != "meta" for buffer in model.buffers())


def test_model_cpu_offload_swaps_back_to_generator(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3

    monkeypatch.setattr(transformer_cosmos3, "_get_ulysses_state", lambda: (1, 0, None))

    class ToyReasonerLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))

        def forward(self, hidden: torch.Tensor, freqs):
            del freqs
            kv = hidden.new_zeros(hidden.shape[0], hidden.shape[1], 1, 1)
            return hidden + self.weight.to(hidden.dtype), kv, kv

    class ToyGeneratorLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))

        def forward(self, hidden: torch.Tensor, **kwargs):
            del kwargs
            return hidden + self.weight.to(hidden.dtype)

    model = transformer_cosmos3.Cosmos3VFMTransformer(
        SimpleNamespace(tf_model_config=_tiny_cosmos3_config(), dtype=torch.float32)
    )
    model.language_model.layers = nn.ModuleList([ToyReasonerLayer()])
    model.gen_layers = nn.ModuleList([ToyGeneratorLayer()])
    model.enable_model_cpu_offload(device=torch.device("cpu"), pin_memory=False)

    assert model._model_cpu_offload_enabled
    assert set(model._model_cpu_offload_components()) == {"reasoner", "generator"}
    assert model.device == torch.device("cpu")

    output = model(
        hidden_states=torch.zeros(1, 2, 1, 2, 2),
        timestep=torch.tensor([1.0]),
        text_ids=torch.tensor([[1, 2]], dtype=torch.long),
        text_mask=torch.ones(1, 2, dtype=torch.long),
        video_shape=(1, 2, 2),
        fps=24.0,
    )

    assert tuple(output.shape) == (1, 2, 1, 2, 2)
    # The reasoner runs once then the generator component stays resident for GEN.
    assert model._active_model_cpu_offload_component == "generator"

    model.disable_model_cpu_offload()
    assert not model._model_cpu_offload_enabled


def test_model_cpu_offload_moves_reasoner_and_generator_between_cpu_and_device(
    monkeypatch: pytest.MonkeyPatch, accelerator_device: torch.device
) -> None:
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3

    monkeypatch.setattr(transformer_cosmos3, "_get_ulysses_state", lambda: (1, 0, None))

    model = transformer_cosmos3.Cosmos3VFMTransformer(
        SimpleNamespace(tf_model_config=_tiny_cosmos3_config(), dtype=torch.float32)
    )
    model.language_model.layers = nn.ModuleList([nn.Linear(2, 2)])
    model.gen_layers = nn.ModuleList([nn.Linear(2, 2)])
    model.to(accelerator_device)

    reasoner_param = model.language_model.layers[0].weight
    generator_param = model.gen_layers[0].weight

    model.enable_model_cpu_offload(device=accelerator_device, pin_memory=False)

    assert model._model_cpu_offload_enabled
    # On enable, every group is parked on CPU until a phase activates it.
    assert reasoner_param.device.type == "cpu"
    assert generator_param.device.type == "cpu"

    model._activate_model_cpu_offload_component("reasoner")
    assert reasoner_param.device == accelerator_device
    assert generator_param.device.type == "cpu"

    model._activate_model_cpu_offload_component("generator")
    assert reasoner_param.device.type == "cpu"
    assert generator_param.device == accelerator_device

    model.disable_model_cpu_offload()
    assert not model._model_cpu_offload_enabled
    # Disable restores both components onto the device.
    assert reasoner_param.device == accelerator_device
    assert generator_param.device == accelerator_device


def test_multi_control_attention_weights_target_outputs() -> None:
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 import Cosmos3CrossAttention

    class ControlValueAttention:
        def for_layout(self, layout=None):
            assert layout is None
            return self

        def __call__(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, metadata) -> torch.Tensor:
            assert metadata.extra["protected_kv_prefix"] == 1
            del k
            # Each per-control K/V layout is [text, control_i, target].
            return v[:, 1:2].expand(q.shape[0], q.shape[1], -1, -1)

    attention = SimpleNamespace(multi_control_attn=ControlValueAttention())
    q = torch.zeros(1, 3, 1, 1)
    k = torch.zeros_like(q)
    v = torch.tensor([[[[10.0]], [[20.0]], [[30.0]]]])
    text_kv = torch.zeros(1, 1, 1, 1)

    output = Cosmos3CrossAttention._forward_multi_control(
        attention,
        q,
        k,
        v,
        text_kv,
        text_kv,
        control_token_sizes=(1, 1),
        control_weights=(0.25, 0.75),
    )

    torch.testing.assert_close(output, torch.tensor([[[10.0], [20.0], [17.5]]]))


def test_forward_accepts_transfer_control_latents(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3

    monkeypatch.setattr(transformer_cosmos3, "_get_ulysses_state", lambda: (1, 0, None))

    model = transformer_cosmos3.Cosmos3VFMTransformer(
        SimpleNamespace(tf_model_config=_tiny_cosmos3_config(), dtype=torch.float32)
    )
    hidden_states = torch.zeros(1, 2, 1, 2, 2)
    output = model(
        hidden_states=hidden_states,
        timestep=torch.tensor([1.0]),
        text_ids=torch.tensor([[1, 2]], dtype=torch.long),
        text_mask=torch.ones(1, 2, dtype=torch.long),
        video_shape=(1, 2, 2),
        fps=24.0,
        control_latents=[torch.ones_like(hidden_states), torch.full_like(hidden_states, 2.0)],
        control_weights=[1.0, 3.0],
    )

    assert tuple(output.shape) == tuple(hidden_states.shape)
    with pytest.raises(ValueError, match="control_weights length"):
        model(
            hidden_states=hidden_states,
            timestep=torch.tensor([1.0]),
            text_ids=torch.tensor([[1, 2]], dtype=torch.long),
            text_mask=torch.ones(1, 2, dtype=torch.long),
            video_shape=(1, 2, 2),
            fps=24.0,
            control_latents=[torch.ones_like(hidden_states), torch.full_like(hidden_states, 2.0)],
            control_weights=[1.0],
        )
    with pytest.raises(ValueError, match="control latent shape"):
        model(
            hidden_states=hidden_states,
            timestep=torch.tensor([1.0]),
            text_ids=torch.tensor([[1, 2]], dtype=torch.long),
            text_mask=torch.ones(1, 2, dtype=torch.long),
            video_shape=(1, 2, 2),
            fps=24.0,
            control_latents=[torch.zeros(1, 2, 2, 2, 2)],
        )


def test_forward_gathers_gen_tokens_before_unpatchify(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3

    class RecordingGather(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def forward(self, hidden_gen: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            return hidden_gen

    monkeypatch.setattr(transformer_cosmos3, "_get_ulysses_state", lambda: (1, 0, None))
    model = transformer_cosmos3.Cosmos3VFMTransformer(
        SimpleNamespace(tf_model_config=_tiny_cosmos3_config(), dtype=torch.float32)
    )
    gather = RecordingGather()
    model.gen_sp_gather = gather

    output = model(
        hidden_states=torch.zeros(1, 2, 1, 2, 2),
        timestep=torch.tensor([1.0]),
        text_ids=torch.tensor([[1, 2]], dtype=torch.long),
        text_mask=torch.ones(1, 2, dtype=torch.long),
        video_shape=(1, 2, 2),
        fps=24.0,
    )

    assert gather.calls == 1
    assert tuple(output.shape) == (1, 2, 1, 2, 2)


def test_sound_and_action_modules_follow_config() -> None:
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 import Cosmos3VFMTransformer

    tiny = _tiny_cosmos3_config()
    no_modal = Cosmos3VFMTransformer(SimpleNamespace(tf_model_config=tiny, dtype=torch.float32))
    with_sound = Cosmos3VFMTransformer(
        SimpleNamespace(tf_model_config=tiny, dtype=torch.float32),
        sound_gen=True,
        sound_dim=5,
        sound_latent_fps=40.0,
    )
    with_action = Cosmos3VFMTransformer(
        SimpleNamespace(
            tf_model_config={**tiny, "action_gen": True, "max_action_dim": 6, "num_embodiment_domains": 9},
            dtype=torch.float32,
        )
    )

    assert no_modal.sound_gen is False
    assert no_modal.action_gen is False
    assert not hasattr(no_modal, "audio_proj_in")
    assert not hasattr(no_modal, "action_proj_in")
    assert with_sound.sound_dim == 5
    assert with_sound.sound_latent_fps == 40.0
    assert with_sound.audio_proj_in.in_features == 5
    assert with_action.action_dim == 6
    assert with_action.action_proj_in.num_domains == 9


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sound_gen": True},
        {"sound_gen": True, "sound_dim": 5},
        {"sound_gen": True, "sound_latent_fps": 40.0},
    ],
)
def test_transformer_requires_sound_dim_and_fps_when_sound_gen_true(kwargs: dict[str, Any]) -> None:
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 import Cosmos3VFMTransformer

    with pytest.raises(ValueError, match=r"requires an explicit sound_dim and sound_latent_fps"):
        Cosmos3VFMTransformer(
            SimpleNamespace(tf_model_config=_tiny_cosmos3_config(), dtype=torch.float32),
            **kwargs,
        )


def test_sound_and_action_pack_unpack_validate_shapes() -> None:
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 import Cosmos3VFMTransformer

    model = object.__new__(Cosmos3VFMTransformer)
    nn.Module.__init__(model)
    model.sound_dim = 3
    model.action_dim = 3

    sound = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4)
    action = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
    torch.testing.assert_close(model.unpack_sound(model.pack_sound(sound)), sound)
    torch.testing.assert_close(model.unpack_action(model.pack_action(action)), action)

    with pytest.raises(ValueError, match="channel mismatch"):
        model.pack_sound(torch.zeros(1, 4, 2))
    with pytest.raises(ValueError, match="dimension mismatch"):
        model.pack_action(torch.zeros(1, 2, 4))


@pytest.mark.parametrize(
    ("config", "transformer_kwargs", "extra_kwargs", "expected_shapes"),
    [
        (
            _tiny_cosmos3_config(),
            {"sound_gen": True, "sound_dim": 3, "sound_latent_fps": 24.0},
            {"sound_latents": torch.zeros(1, 3, 4)},
            [(1, 2, 1, 2, 2), (1, 3, 4)],
        ),
        (
            _tiny_cosmos3_config(action_gen=True, max_action_dim=3, num_embodiment_domains=4),
            {},
            {"action_latents": torch.zeros(1, 5, 3), "action_domain_ids": torch.tensor([2])},
            [(1, 2, 1, 2, 2), (1, 5, 3)],
        ),
    ],
)
def test_forward_returns_video_plus_optional_modality_predictions(
    monkeypatch: pytest.MonkeyPatch,
    config,
    transformer_kwargs,
    extra_kwargs,
    expected_shapes,
) -> None:
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3

    monkeypatch.setattr(transformer_cosmos3, "_get_ulysses_state", lambda: (1, 0, None))

    output = transformer_cosmos3.Cosmos3VFMTransformer(
        SimpleNamespace(tf_model_config=config, dtype=torch.float32),
        **transformer_kwargs,
    )(
        hidden_states=torch.zeros(1, 2, 1, 2, 2),
        timestep=torch.tensor([1.0]),
        text_ids=torch.tensor([[1, 2]], dtype=torch.long),
        text_mask=torch.ones(1, 2, dtype=torch.long),
        video_shape=(1, 2, 2),
        fps=24.0,
        action_noisy_mask=torch.ones(1, 5, 1),
        **extra_kwargs,
    )

    assert isinstance(output, tuple)
    assert [tuple(tensor.shape) for tensor in output] == expected_shapes


def test_forward_with_sound_odd_sequence_uses_auto_padding_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 as cosmos3_module

    model = cosmos3_module.Cosmos3VFMTransformer(
        SimpleNamespace(tf_model_config=_tiny_cosmos3_config(), dtype=torch.float32),
        sound_gen=True,
        sound_dim=3,
        sound_latent_fps=40.0,
    )
    monkeypatch.setattr(cosmos3_module, "_get_ulysses_state", lambda: (2, 0, None))

    output = model(
        hidden_states=torch.zeros(1, 2, 1, 1, 2),
        timestep=torch.tensor([1.0]),
        text_ids=torch.tensor([[1, 2]], dtype=torch.long),
        text_mask=torch.ones(1, 2, dtype=torch.long),
        video_shape=(1, 1, 2),
        fps=24.0,
        sound_latents=torch.zeros(1, 3, 1),
    )

    assert [tuple(tensor.shape) for tensor in output] == [(1, 2, 1, 1, 2), (1, 3, 1)]


def test_sound_latent_frames_padded_for_sequence_parallel(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.distributed import parallel_state
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3

    model = object.__new__(transformer_cosmos3.Cosmos3VFMTransformer)
    model.latent_patch_size = 2
    vs = (3, 16, 16)

    monkeypatch.setattr(parallel_state, "get_ulysses_parallel_world_size", lambda: 1)
    assert model.sound_latent_frames_for_sequence_parallel(video_shape=vs, sound_frames=97) == 97

    monkeypatch.setattr(parallel_state, "get_ulysses_parallel_world_size", lambda: 2)
    assert model.sound_latent_frames_for_sequence_parallel(video_shape=vs, sound_frames=97) == 98
    assert model.sound_latent_frames_for_sequence_parallel(video_shape=vs, sound_frames=98) == 98

    # ulysses=4, with a transfer control folded into the vision base.
    monkeypatch.setattr(parallel_state, "get_ulysses_parallel_world_size", lambda: 4)
    padded = model.sound_latent_frames_for_sequence_parallel(video_shape=vs, sound_frames=97, num_vision_items=2)
    assert (2 * 192 + padded) % 4 == 0


def test_compute_rope_freqs_places_text_video_action_and_sound_positions() -> None:
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 import Cosmos3VFMTransformer

    class FakeRotary:
        def __init__(self) -> None:
            self.position_ids: list[torch.Tensor] = []

        def __call__(self, x, position_ids):
            del x
            self.position_ids.append(position_ids.detach().cpu())
            batch, seq = position_ids.shape[1], position_ids.shape[2]
            return torch.zeros(batch, seq, 4), torch.ones(batch, seq, 4)

    rotary = FakeRotary()
    model = object.__new__(Cosmos3VFMTransformer)
    nn.Module.__init__(model)
    model.language_model = SimpleNamespace(rotary_emb=rotary)
    model.temporal_modality_margin = 100
    model.base_fps = 24.0
    model.temporal_compression_factor = 4
    model.temporal_compression_factor_sound = 1
    model.sound_latent_fps = 25.0
    model.enable_fps_modulation = False

    freqs_und, freqs_gen = model._compute_rope_freqs(
        text_mask=torch.tensor([[1, 1, 0], [1, 0, 0]], dtype=torch.long),
        t=2,
        hp=1,
        wp=1,
        fps=24.0,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    text_pos, vision_pos = rotary.position_ids
    assert text_pos[:, 0, :].tolist() == [[0, 1, 0], [0, 1, 0], [0, 1, 0]]
    assert vision_pos[0, 0].tolist() == [102, 103]
    assert freqs_und[0].shape == (2, 3, 1, 4)
    assert freqs_gen[0].shape == (2, 2, 1, 4)

    rotary.position_ids.clear()
    model._compute_rope_freqs(
        text_mask=torch.tensor([[1, 1]], dtype=torch.long),
        t=2,
        hp=1,
        wp=1,
        fps=24.0,
        device=torch.device("cpu"),
        dtype=torch.float32,
        t_action=2,
        action_start_frame_offset=1,
        t_sound=1,
    )

    _, gen_pos = rotary.position_ids
    assert gen_pos.shape == (3, 1, 5)
    assert gen_pos[0, 0].tolist() == [102, 103, 103, 104, 102]

    rotary.position_ids.clear()
    model._compute_rope_freqs(
        text_mask=torch.tensor([[1, 1]], dtype=torch.long),
        t=2,
        hp=1,
        wp=1,
        fps=24.0,
        device=torch.device("cpu"),
        dtype=torch.float32,
        num_vision_items=3,
        share_vision_temporal_positions=True,
    )
    _, shared_gen_pos = rotary.position_ids
    assert shared_gen_pos[0, 0].tolist() == [102, 103, 102, 103, 102, 103]

    rotary.position_ids.clear()
    model._compute_rope_freqs(
        text_mask=torch.tensor([[1, 1]], dtype=torch.long),
        t=2,
        hp=1,
        wp=1,
        fps=24.0,
        device=torch.device("cpu"),
        dtype=torch.float32,
        num_vision_items=3,
        share_vision_temporal_positions=False,
    )
    _, offset_gen_pos = rotary.position_ids
    assert offset_gen_pos[0, 0].tolist() == [102, 103, 104, 105, 106, 107]


@pytest.mark.parametrize(
    "overrides,expected",
    [
        ({"self": {"backend": "TORCH_SDPA"}}, ("SDPA", "SDPA", "SDPA")),
        ({"cross": {"backend": "TORCH_SDPA"}}, ("FLASH_ATTN", "FLASH_ATTN", "FLASH_ATTN")),
        (
            {
                "self": {"backend": "TORCH_SDPA"},
                "cross": {"backend": "TORCH_SDPA"},
                "cosmos3.gen": {"backend": "FLASH_ATTN"},
                "cosmos3.gen_multi_control": {"backend": "FLASH_ATTN"},
            },
            ("SDPA", "FLASH_ATTN", "FLASH_ATTN"),
        ),
    ],
)
def test_cosmos3_exact_roles_preserve_legacy_self_category(monkeypatch, overrides, expected):
    from vllm_omni.diffusion.attention import layer as layer_mod
    from vllm_omni.diffusion.attention import selector
    from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionBackend
    from vllm_omni.diffusion.attention.backends.sdpa import SDPABackend
    from vllm_omni.diffusion.attention.parallel.base import NoParallelAttention
    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.data import AttentionConfig
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 import Cosmos3VFMTransformer

    backends = {"FLASH_ATTN": FlashAttentionBackend, "TORCH_SDPA": SDPABackend}
    monkeypatch.setattr(selector, "_cached_get_backend_cls", lambda name, head_size: backends[name])
    monkeypatch.setattr(layer_mod, "build_parallel_attention_strategy", lambda **kwargs: NoParallelAttention())
    cfg = SimpleNamespace(
        tf_model_config=_tiny_cosmos3_config(
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=128,
            rope_scaling={"mrope_section": [24, 20, 20]},
        ),
        diffusion_attention_config=AttentionConfig(default={"backend": "FLASH_ATTN"}, per_role=overrides),
        parallel_config=SimpleNamespace(ring_degree=1),
        dtype=torch.bfloat16,
        diffusion_kv_cache_dtype=None,
        diffusion_kv_cache_skip_step_indices=None,
        diffusion_kv_cache_skip_layer_indices=None,
    )
    with set_current_diffusion_config(cfg):
        model = Cosmos3VFMTransformer(cfg)
    generation = model.gen_layers[0].cross_attention
    layers = (model.language_model.layers[0].self_attn.attn, generation.attn, generation.multi_control_attn)
    assert tuple(layer.role for layer in layers) == ("cosmos3.und", "cosmos3.gen", "cosmos3.gen_multi_control")
    assert all(layer.role_category == "self" for layer in layers)
    assert tuple(layer.attn_backend.get_name() for layer in layers) == expected


def test_shard_gen_prep_rejects_inputs_already_in_execution_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3

    monkeypatch.setattr(transformer_cosmos3, "_get_ulysses_state", lambda: (1, 0, None))
    model = transformer_cosmos3.Cosmos3VFMTransformer(
        SimpleNamespace(tf_model_config=_tiny_cosmos3_config(), dtype=torch.float32)
    )
    prep = model._gen_preprocess(
        torch.zeros(1, 2, 1, 2, 2),
        torch.tensor([1.0]),
        torch.tensor([[1, 2]], dtype=torch.long),
        torch.ones(1, 2, dtype=torch.long),
        (1, 2, 2),
    )

    sharded = model._shard_gen_prep(prep, defer_gather=True)
    assert sharded.freqs_gen is not None
    assert sharded.defer_gen_gather
    with pytest.raises(RuntimeError, match="already in the execution layout"):
        model._shard_gen_prep(sharded)
    # A deferred gather without sharding would gather a full-layout tensor.
    with pytest.raises(RuntimeError, match="_shard_gen_prep"):
        model._run_gen_stack(prep._replace(defer_gen_gather=True))


def test_transformer_builds_full_layer_replica_without_pp_init(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3

    model = transformer_cosmos3.Cosmos3VFMTransformer(
        SimpleNamespace(tf_model_config=_tiny_cosmos3_config(num_hidden_layers=2), dtype=torch.float32)
    )
    # No PP group was initialized: the transformer must still construct and
    # behave like a single-stage pipeline covering every layer.
    assert model.start_layer == 0
    assert model.end_layer == 2
    assert len(model.gen_layers) == 2
    assert all(not isinstance(layer, transformer_cosmos3.PPMissingLayer) for layer in model.gen_layers)

    assert isinstance(model.gen_sp_prepare, transformer_cosmos3.Cosmos3GenSPPrepare)


def test_model_cpu_offload_rejects_pipeline_parallel(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3

    model = transformer_cosmos3.Cosmos3VFMTransformer(
        SimpleNamespace(tf_model_config=_tiny_cosmos3_config(num_hidden_layers=2), dtype=torch.float32)
    )
    monkeypatch.setattr(transformer_cosmos3, "_pp_parallel_active", lambda: True)
    with pytest.raises(NotImplementedError, match="pipeline parallelism"):
        model.enable_model_cpu_offload(device=torch.device("cpu"), pin_memory=False)
    assert not getattr(model, "_model_cpu_offload_enabled", False)


def test_build_pp_intermediate_tensors_sends_und_cache_on_first_step_only() -> None:
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3

    model = transformer_cosmos3.Cosmos3VFMTransformer(
        SimpleNamespace(tf_model_config=_tiny_cosmos3_config(num_hidden_layers=2), dtype=torch.float32)
    )
    model.cached_kv = [(torch.zeros(1), torch.ones(1)) for _ in range(2)]
    model.cached_freqs_gen = (torch.zeros(1, 2, 1, 8), torch.ones(1, 2, 1, 8))
    model.reset_pp_step()
    hidden = torch.randn(1, 4, 8)

    first = model._build_pp_intermediate_tensors(hidden)
    assert torch.equal(first["hidden_gen"], hidden)
    assert torch.equal(first["freqs_cos"], model.cached_freqs_gen[0])
    assert torch.equal(first["freqs_sin"], model.cached_freqs_gen[1])
    assert torch.equal(first["cached_k_0"], model.cached_kv[0][0])
    assert torch.equal(first["cached_v_1"], model.cached_kv[1][1])

    second = model._build_pp_intermediate_tensors(hidden)
    assert set(second.tensors) == {"hidden_gen"}


def test_maybe_load_und_cache_and_prep_sizes_from_pp_intermediate_tensors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3

    monkeypatch.setattr(transformer_cosmos3, "_get_ulysses_state", lambda: (1, 0, None))

    model = transformer_cosmos3.Cosmos3VFMTransformer(
        SimpleNamespace(tf_model_config=_tiny_cosmos3_config(num_hidden_layers=2), dtype=torch.float32)
    )
    model.cached_kv = [(torch.zeros(1), torch.ones(1)) for _ in range(2)]
    model.cached_freqs_gen = (torch.zeros(1, 2, 1, 8), torch.ones(1, 2, 1, 8))
    model.reset_pp_step()
    hidden = torch.randn(1, 4, 8)
    its = model._build_pp_intermediate_tensors(hidden)

    receiver = transformer_cosmos3.Cosmos3VFMTransformer(
        SimpleNamespace(tf_model_config=_tiny_cosmos3_config(num_hidden_layers=2), dtype=torch.float32)
    )
    receiver._maybe_load_und_cache_from_intermediate_tensors(its)
    assert receiver.cached_kv is not None and len(receiver.cached_kv) == 2
    assert receiver.cached_freqs_gen == model.cached_freqs_gen

    action = torch.zeros(1, 3, 4)
    sound = torch.zeros(1, 3, 2)
    prep = receiver._prep_from_pp_intermediate_tensors(
        its,
        (1, 2, 2),
        action_latents=action,
        action_domain_ids=torch.tensor([0]),
        sound_latents=sound,
    )
    assert torch.equal(prep.hidden_gen, hidden)
    assert prep.freqs_gen is None
    assert (prep.t, prep.h, prep.w) == (1, 2, 2)
    # latent_patch_size=1: hp*wp == h*w
    assert prep.s_video == 1 * 2 * 2
    assert prep.s_action == 3
    assert prep.s_sound == 2
    assert prep.has_action and prep.has_sound and not prep.has_control


def test_run_gen_layers_rejects_cache_dit_wrapper_under_pp(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3

    monkeypatch.setattr(transformer_cosmos3, "_get_ulysses_state", lambda: (1, 0, None))
    model = transformer_cosmos3.Cosmos3VFMTransformer(
        SimpleNamespace(tf_model_config=_tiny_cosmos3_config(num_hidden_layers=2), dtype=torch.float32)
    )
    monkeypatch.setattr(transformer_cosmos3, "_pp_parallel_active", lambda: True)
    model.cached_kv = [(torch.zeros(1), torch.ones(1)) for _ in range(2)]
    freqs = (torch.zeros(1, 2, 1, 8), torch.ones(1, 2, 1, 8))
    model.cached_freqs_gen = freqs

    class PassthroughWrapper(nn.Module):
        def forward(self, hidden, **kwargs):
            return hidden

    # Cache-dit replaces gen_layers with a single grouped wrapper.
    model.gen_layers = nn.ModuleList([PassthroughWrapper()])

    model.start_layer, model.end_layer = 0, 1  # a PP rank slice
    with pytest.raises(NotImplementedError, match="Cache-Dit"):
        model._run_gen_layers(
            torch.randn(1, 2, 8),
            freqs_gen=freqs,
            gather_output=False,
        )

    # A full replica slice keeps the wrapper loop working.
    model.start_layer, model.end_layer = 0, 2
    hidden = torch.randn(1, 2, 8)
    torch.testing.assert_close(
        model._run_gen_layers(
            hidden,
            freqs_gen=freqs,
            gather_output=False,
        ),
        hidden,
    )


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("already_sharded", [False, True])
def test_shared_gen_stack_preserves_control_metadata_sharding_and_wrapped_outputs(grouped, already_sharded) -> None:
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 import Cosmos3VFMTransformer

    model = object.__new__(Cosmos3VFMTransformer)
    nn.Module.__init__(model)
    model.cached_kv = [(torch.tensor([i]), torch.tensor([i + 10])) for i in range(2)]
    model.cached_freqs_gen = (torch.tensor([20]), torch.tensor([30]))
    prepared = []
    gathered = []

    def prepare(hidden, cos, sin):
        prepared.append(hidden)
        return hidden + 1, cos, sin

    def gather(hidden):
        gathered.append(hidden)
        return hidden + 100

    model.gen_sp_prepare = prepare
    model.gen_sp_gather = gather

    class Layer(nn.Module):
        def __init__(self, index):
            super().__init__()
            self.index = index

        def forward(self, hidden, **kwargs):
            assert kwargs["control_token_sizes"] == (2, 3)
            assert kwargs["control_weights"] == (0.5, 1.5)
            if grouped:
                assert kwargs["cached_kv"] is model.cached_kv
                assert kwargs["freqs_gen"] == model.cached_freqs_gen
                return (hidden + 4,)
            assert kwargs["k_und"] is model.cached_kv[self.index][0]
            assert kwargs["v_und"] is model.cached_kv[self.index][1]
            return (hidden + 2,)

    model.gen_layers = nn.ModuleList([Layer(i) for i in range(1 if grouped else 2)])
    inputs = torch.zeros(1, 3, 4)
    kwargs = dict(control_token_sizes=(2, 3), control_weights=(0.5, 1.5))
    if already_sharded:
        kwargs["freqs_gen"] = model.cached_freqs_gen
    output = model._run_gen_layers(inputs, **kwargs)
    torch.testing.assert_close(output, torch.full_like(inputs, 104 if already_sharded else 105))
    assert len(prepared) == (0 if already_sharded else 1)
    assert len(gathered) == 1
    output = model._run_gen_layers(inputs, gather_output=False, **kwargs)
    torch.testing.assert_close(output, torch.full_like(inputs, 4 if already_sharded else 5))
    assert len(gathered) == 1


@pytest.mark.parametrize(("is_npu", "expected_layout"), [(True, "BSND"), (False, None)])
def test_gen_attention_qkv_layout(monkeypatch: pytest.MonkeyPatch, is_npu: bool, expected_layout: str | None) -> None:
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3 as model

    attention = Mock(side_effect=lambda **kwargs: nn.Identity())
    monkeypatch.setattr(model, "build_attention", attention)
    monkeypatch.setattr(model, "current_omni_platform", SimpleNamespace(is_npu=lambda: is_npu))
    options = dict(hidden_size=8, num_attention_heads=2, num_key_value_heads=1, head_dim=4, rms_norm_eps=1e-5)

    model.Cosmos3CrossAttention(**options)
    normal, multi_control = attention.call_args_list
    assert normal.kwargs.get("qkv_layout") == expected_layout
    assert multi_control.kwargs.get("qkv_layout") == expected_layout

    attention.reset_mock()
    model.Cosmos3CausalAttention(**options)
    attention.assert_called_once()
    assert attention.call_args.kwargs.get("qkv_layout") is None


@pytest.mark.parametrize("path", ["und", "gen", "gen_without_qk_norm", "edge"])
def test_attention_constructs_and_calls_qk_norm(monkeypatch: pytest.MonkeyPatch, path: str) -> None:
    """Exercise real constructors and forwards, with only attention math stubbed."""
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3 as model
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3_edge as edge
    from vllm_omni.diffusion.models.cosmos3.norm import QKRMSNorm

    monkeypatch.setattr(model, "build_attention", lambda **kwargs: nn.Identity())
    monkeypatch.setattr(edge, "FrameworkAttention", lambda **kwargs: nn.Identity())
    monkeypatch.setattr(model, "_is_sp_active", lambda: False)
    options = dict(hidden_size=8, num_attention_heads=2, num_key_value_heads=1, head_dim=4, rms_norm_eps=1e-5)
    if path == "und":
        attn = model.Cosmos3CausalAttention(**options)
    elif path == "edge":
        attn = edge.Cosmos3EdgeCausalAttention(**options, use_und_k_norm_for_gen=True)
    else:
        attn = model.Cosmos3CrossAttention(**options, qk_norm=path == "gen")

    class QueryAttention(nn.Module):
        def for_layout(self, layout=None):
            assert layout is None
            return self

        def forward(self, q, k, v, attn_metadata=None):
            return q

    attn.attn = QueryAttention()
    for name, size in (("to_q", 8), ("to_k", 4), ("to_v", 4), ("to_out", 8)):
        projection = nn.Linear(8, size, bias=False)
        with torch.no_grad():
            projection.weight.copy_(torch.linspace(-0.2, 0.3, size * 8).reshape(size, 8))
        setattr(attn, name, projection)
    if path == "edge":
        norms = [attn.k_norm_und_for_gen]
    elif path == "gen_without_qk_norm":
        assert not hasattr(attn, "norm_q") and not hasattr(attn, "norm_k")
        norms = []
    else:
        norms = [attn.norm_q, attn.norm_k]
    inputs = []
    for norm in norms:
        assert isinstance(norm, QKRMSNorm)
        norm.register_forward_pre_hook(lambda module, args: inputs.append(args[0].detach().clone()))
    x = torch.linspace(-1, 2, 24).reshape(1, 3, 8)
    before = x.clone()
    cos, sin = torch.ones(1, 3, 1, 4), torch.zeros(1, 3, 1, 4)
    if path in ("gen", "gen_without_qk_norm"):
        attn(x, torch.ones(1, 2, 1, 4), torch.ones(1, 2, 1, 4), cos, sin)
    else:
        attn(x, cos, sin)
    expected = (
        [attn.to_k(x).reshape(1, 3, 1, 4)]
        if path == "edge"
        else [attn.to_q(x).reshape(1, 3, 2, 4), attn.to_k(x).reshape(1, 3, 1, 4)]
    )
    if path == "gen_without_qk_norm":
        expected = []
    assert len(inputs) == len(norms)
    for actual, reference in zip(inputs, expected, strict=True):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    torch.testing.assert_close(x, before, rtol=0, atol=0)


@pytest.mark.parametrize("path", ["und", "gen", "edge"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_decoder_residual_norm_handoff_matches_unfused(path: str, dtype: torch.dtype) -> None:
    """Assert block wiring, norm tuple order, MLP input and no input mutation."""
    from vllm_omni.diffusion.models.cosmos3.norm import RMSNorm
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 import (
        Cosmos3GenDecoderLayer,
        Cosmos3UndDecoderLayer,
    )
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3_edge import Cosmos3EdgeUndDecoderLayer

    classes = {"und": Cosmos3UndDecoderLayer, "gen": Cosmos3GenDecoderLayer, "edge": Cosmos3EdgeUndDecoderLayer}
    layer = object.__new__(classes[path])
    nn.Module.__init__(layer)
    layer.input_layernorm = RMSNorm(4, eps=1e-5, dtype=dtype)
    layer.post_attention_layernorm = RMSNorm(4, eps=1e-5, dtype=dtype)
    with torch.no_grad():
        layer.post_attention_layernorm.weight.copy_(torch.tensor([0.5, -0.75, 1.25, 2.0], dtype=dtype))
    k, v = torch.full((1, 2, 1, 4), 3, dtype=dtype), torch.full((1, 2, 1, 4), 5, dtype=dtype)

    class CausalAttention(nn.Module):
        def forward(self, x, cos, sin):
            return x * 0.5 + 0.125, k, v

    class CrossAttention(nn.Module):
        def forward(
            self,
            x,
            *,
            k_und,
            v_und,
            freqs_cos,
            freqs_sin,
            control_token_sizes,
            control_weights,
            multiview_layout,
            attention_layout,
        ):
            assert attention_layout is None
            assert k_und is k and v_und is v
            return x * 0.5 + 0.125

    class MLP(nn.Module):
        def forward(self, x):
            return x * 0.25 - 0.5

    layer.self_attn = CausalAttention()
    layer.cross_attention = CrossAttention()
    layer.mlp = MLP()
    calls, mlp_inputs = [], []
    layer.post_attention_layernorm.register_forward_hook(lambda module, args, output: calls.append((args, output)))
    layer.mlp.register_forward_pre_hook(lambda module, args: mlp_inputs.append(args[0]))
    x = torch.linspace(-2, 3, 24).reshape(1, 6, 4).to(dtype)
    before = x.clone()
    weights = {name: parameter.detach().clone() for name, parameter in layer.named_parameters()}
    attn_out = layer.input_layernorm.forward_native(x) * 0.5 + 0.125
    updated = x + attn_out
    # Old unfused formula: add first in input dtype, then FP32 hidden norm.
    norm = layer.post_attention_layernorm
    fp32 = updated.float()
    normalized = (norm.weight.float() * (fp32 * torch.rsqrt(fp32.square().mean(-1, keepdim=True) + 1e-5))).to(dtype)
    expected = updated + (normalized * 0.25 - 0.5)
    cos, sin = torch.ones(1, 6, 1, 4), torch.zeros(1, 6, 1, 4)
    if path == "gen":
        actual = layer(x, k_und=k, v_und=v, freqs_cos=cos, freqs_sin=sin)
    else:
        actual, actual_k, actual_v = layer(x, (cos, sin))
        assert actual_k is k and actual_v is v
    assert len(calls) == 1 and len(mlp_inputs) == 1
    args, output = calls[0]
    assert len(args) == 2 and args[1] is x
    torch.testing.assert_close(args[0], attn_out, rtol=0, atol=0)
    torch.testing.assert_close(output[0], normalized, rtol=0, atol=0)
    torch.testing.assert_close(output[1], updated, rtol=0, atol=0)
    torch.testing.assert_close(mlp_inputs[0], normalized, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(x, before, rtol=0, atol=0)
    for name, parameter in layer.named_parameters():
        torch.testing.assert_close(parameter, weights[name], rtol=0, atol=0)


def test_multiview_gen_preserves_chunked_mlp_and_tp_reduction(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3_multiview as multiview

    layer = object.__new__(multiview.Cosmos3MultiviewGenDecoderLayer)
    nn.Module.__init__(layer)
    layer._mlp_chunk_size = 2
    layer.input_layernorm = nn.Identity()

    class CrossAttention(nn.Module):
        def forward(self, hidden_states, **kwargs):
            return hidden_states * 2

    layer.cross_attention = CrossAttention()
    layer.mlp = nn.Identity()
    layer.mlp.down_proj = nn.Identity()
    layer.mlp.down_proj.tp_size = 2
    events = []

    def chunked(hidden_states, chunk_size):
        events.append(("chunk", chunk_size))
        return hidden_states * 4

    def reduce(output):
        events.append(("reduce", None))
        return output * 2

    monkeypatch.setattr(layer, "_forward_mlp_chunked", chunked)
    monkeypatch.setattr(multiview, "tensor_model_parallel_all_reduce", reduce)
    x = torch.ones(1, 3, 4)
    k = v = torch.zeros(1, 3, 1, 4)
    cos, sin = torch.ones_like(k), torch.zeros_like(k)
    actual = layer(x, k_und=k, v_und=v, freqs_cos=cos, freqs_sin=sin)
    assert events == [("chunk", 2), ("reduce", None)]
    torch.testing.assert_close(actual, torch.full_like(x, 27))
    torch.testing.assert_close(x, torch.ones_like(x))


@pytest.fixture
def _cpu_sdpa_attention(monkeypatch: pytest.MonkeyPatch):
    """Build real GEN/UND attention layers that run on CPU through torch SDPA."""
    from vllm_omni.diffusion.attention import selector
    from vllm_omni.diffusion.attention.backends.registry import DiffusionAttentionBackendEnum
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3

    selector._cached_get_backend_cls.cache_clear()
    monkeypatch.setattr(
        current_omni_platform,
        "resolve_diffusion_attn_backend",
        lambda **kwargs: DiffusionAttentionBackendEnum.TORCH_SDPA.get_path(),
    )
    monkeypatch.setattr(transformer_cosmos3, "_get_ulysses_state", lambda: (1, 0, None))
    yield
    selector._cached_get_backend_cls.cache_clear()


@pytest.mark.usefixtures("_cpu_sdpa_attention")
@pytest.mark.parametrize("batch_size", [2, 3])
@pytest.mark.parametrize("config_kind", ["base", "edge"])
def test_gen_layers_broadcast_batch1_und_kv_to_gen_batch(config_kind, batch_size) -> None:
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 import Cosmos3VFMTransformer
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3_edge import Cosmos3EdgeVFMTransformer

    torch.manual_seed(0)
    if config_kind == "edge":
        model_cls, config = Cosmos3EdgeVFMTransformer, _tiny_cosmos3_edge_config(num_hidden_layers=2)
        latents, video_shape = torch.randn(batch_size, 48, 1, 4, 4), (1, 4, 4)
    else:
        model_cls, config = Cosmos3VFMTransformer, _tiny_cosmos3_config(num_hidden_layers=2)
        latents, video_shape = torch.randn(batch_size, 2, 1, 2, 2), (1, 2, 2)
    from vllm_omni.diffusion.data import OmniDiffusionConfig, TransformerConfig

    od_config = OmniDiffusionConfig(
        model=None, tf_model_config=TransformerConfig.from_dict(config), dtype=torch.float32
    )
    model = model_cls(od_config).eval()
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(0, 0.5)
    kwargs = dict(
        timestep=torch.tensor([500.0]),
        text_ids=torch.tensor([[1, 2, 3]]),
        text_mask=torch.ones(1, 3, dtype=torch.long),
        video_shape=video_shape,
        fps=24.0,
    )

    with torch.inference_mode():
        serial = []
        for row in latents.split(1):
            model.reset_cache()
            serial.append(model(hidden_states=row, **kwargs))
        serial = torch.cat(serial)

        model.reset_cache()
        batched = model(hidden_states=latents, **kwargs)
        # The cache keeps the batch-1 prompt encoding; only GEN sees the views.
        assert all(key.shape[0] == 1 and value.shape[0] == 1 for key, value in model.cached_kv)
        cached = model(hidden_states=latents, **kwargs)

    # Batch size can select a different CPU GEMM kernel (e.g. MKL on AVX-512),
    # so batched and serial fp32 results may differ in the last bits. Reusing
    # the batch-1 cache at the same batch size must be exact.
    torch.testing.assert_close(batched, serial, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(cached, batched, atol=0, rtol=0)


def test_broadcast_und_kv_expands_batch1_views_only() -> None:
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 import _broadcast_und_kv

    single = [(torch.randn(1, 3, 2, 4), torch.randn(1, 3, 2, 4)) for _ in range(2)]
    expanded = _broadcast_und_kv(single, 3)
    for (key, value), (out_key, out_value) in zip(single, expanded, strict=True):
        assert out_key.shape == (3, 3, 2, 4) and out_value.shape == (3, 3, 2, 4)
        assert out_key.data_ptr() == key.data_ptr() and out_value.data_ptr() == value.data_ptr()
        assert torch.equal(out_key[2], key[0]) and torch.equal(out_value[2], value[0])
    assert single[0][0].shape[0] == 1

    # Every other cache reaches the layers exactly as before.
    matching = [(torch.randn(2, 3, 2, 4), torch.randn(2, 3, 2, 4))]
    assert _broadcast_und_kv(matching, 2) is matching
    assert _broadcast_und_kv(matching, 3) is matching
    assert _broadcast_und_kv(single, 1) is single


def test_gen_stack_passes_broadcast_und_kv_to_layers() -> None:
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 import Cosmos3VFMTransformer

    model = object.__new__(Cosmos3VFMTransformer)
    nn.Module.__init__(model)
    model.cached_kv = [(torch.full((1, 3, 1, 2), float(i)), torch.full((1, 3, 1, 2), i + 10.0)) for i in range(2)]
    stored = model.cached_kv
    model.gen_sp_gather = lambda hidden: hidden
    seen: list[tuple[int, int]] = []

    class Layer(nn.Module):
        def __init__(self, index):
            super().__init__()
            self.index = index

        def forward(self, hidden, **kwargs):
            seen.append((kwargs["k_und"].shape[0], kwargs["v_und"].shape[0]))
            return hidden

    model.gen_layers = nn.ModuleList([Layer(i) for i in range(2)])
    freqs = (torch.zeros(1, 4, 1, 2), torch.zeros(1, 4, 1, 2))
    model._run_gen_layers(torch.zeros(2, 4, 8), freqs_gen=freqs)

    assert seen == [(2, 2), (2, 2)]
    assert model.cached_kv is stored
    assert all(key.shape[0] == 1 for key, _ in model.cached_kv)


@pytest.mark.parametrize("latent_frames", [1, 3])
@pytest.mark.parametrize("latent_height", [2, 3])
@torch.no_grad()
def test_graph_regions_preserve_pure_vision_embedding(
    monkeypatch: pytest.MonkeyPatch, latent_frames: int, latent_height: int
) -> None:
    from vllm_omni.diffusion.cuda_graph import GraphedForward
    from vllm_omni.diffusion.data import OmniDiffusionConfig, TransformerConfig
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3

    monkeypatch.setattr(transformer_cosmos3, "_get_ulysses_state", lambda: (1, 0, None))
    monkeypatch.setattr(current_omni_platform, "get_graphed_forward_cls", lambda: GraphedForward)
    model = transformer_cosmos3.Cosmos3VFMTransformer(
        OmniDiffusionConfig(tf_model_config=TransformerConfig.from_dict(_tiny_cosmos3_config()), dtype=torch.float32)
    ).eval()
    # vLLM's test linear parameters are deliberately uninitialized.
    for parameter in model.parameters():
        parameter.fill_(0.1)
    kwargs = dict(
        hidden_states=torch.ones(1, 2, latent_frames, latent_height, 2),
        timestep=torch.tensor([1.0]),
        text_ids=torch.tensor([[1, 2]]),
        text_mask=torch.ones(1, 2, dtype=torch.long),
        video_shape=(latent_frames, latent_height, 2),
    )
    expected = model(**kwargs)
    model.reset_cache()
    model.enable_cuda_graphs(torch.device("cpu"))
    # CPU passthrough exercises the same explicit-input region boundaries.
    first = model(**kwargs)
    second = model(**kwargs)
    assert torch.equal(expected, first) and torch.equal(expected, second)
    assert model._und_graph.eager_calls == 1
    assert model._gen_graph.eager_calls == 2
    assert model._embed_graph.eager_calls == 1


def test_gen_graph_uses_supplied_kv_instead_of_mutable_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.data import OmniDiffusionConfig, TransformerConfig
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3

    class ReadConditioning(nn.Module):
        def forward(self, hidden, *, k_und, v_und, freqs_cos, freqs_sin, **kwargs):
            return hidden + k_und + v_und + freqs_cos + freqs_sin

    model = transformer_cosmos3.Cosmos3VFMTransformer(
        OmniDiffusionConfig(tf_model_config=TransformerConfig.from_dict(_tiny_cosmos3_config()), dtype=torch.float32)
    )
    model.gen_layers = nn.ModuleList([ReadConditioning()])
    model.norm_moe_gen = nn.Identity()
    stale = torch.tensor([100.0])
    model.cached_kv = [(stale, stale)]
    fresh = torch.tensor([2.0])
    result = model._graph_gen_forward(
        hidden=torch.tensor([1.0]), kv=[(fresh, fresh)], freqs=(torch.tensor([3.0]), torch.tensor([4.0]))
    )
    assert result.item() == 12
    assert model.cached_kv[0][0] is stale


@torch.no_grad()
def test_gen_graph_replay_preserves_precision_schedule_across_requests(accelerator_device: torch.device) -> None:
    from vllm_omni.diffusion.data import OmniDiffusionConfig, TransformerConfig
    from vllm_omni.diffusion.models.cosmos3.mixed_precision import (
        Cosmos3MixedPrecisionConfig,
        Cosmos3MixedPrecisionRuntime,
    )
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 import Cosmos3VFMTransformer, _GenPrepared

    runtime = Cosmos3MixedPrecisionRuntime(Cosmos3MixedPrecisionConfig(first_steps=1, last_steps=1))

    def scheduled_forward(*, hidden, **kwargs):
        # A Python branch is fixed at capture time, as in the quantized linears.
        return hidden + (1 if runtime.use_high_precision("generation") else -1)

    graph = current_omni_platform.get_graphed_forward_cls()(scheduled_forward, device=accelerator_device)
    if not graph.enabled:
        pytest.skip("Device graph capture required")
    model = Cosmos3VFMTransformer(
        OmniDiffusionConfig(tf_model_config=TransformerConfig.from_dict(_tiny_cosmos3_config()), dtype=torch.float32)
    )
    model._gen_graph = graph
    model.mixed_precision_runtime = runtime
    model.cached_kv = []
    hidden = torch.ones(2, 4, device=accelerator_device)
    prep = _GenPrepared(
        hidden_gen=hidden,
        time_embed=hidden,
        t=1,
        h=1,
        w=1,
        s_video=1,
        s_control=0,
        s_action=0,
        s_sound=0,
        has_control=False,
        has_action=False,
        has_sound=False,
        action_domain_ids=None,
        ulysses_size=1,
        freqs_gen=(hidden, hidden),
        multi_control_token_sizes=None,
        multi_control_weights=None,
        use_multi_control_attention=False,
        defer_gen_gather=False,
    )
    # Include an all-A16 short request between requests that switch modes.
    for steps in (5, 2, 5):
        for step in range(steps):
            runtime.set_step(step, steps)
            hidden.add_(1)
            expected = scheduled_forward(hidden=hidden)
            actual = model._run_gen_stack(prep)
            assert torch.equal(actual, expected)
        runtime.reset()
    assert graph.captures == 2
    assert graph.replays == 12
    assert graph.eager_calls == 0


@pytest.mark.parametrize("mode", ["action", "sound", "control", "multi_control", "conditioned_video"])
@torch.no_grad()
def test_graph_regions_preserve_packed_modalities(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    from vllm_omni.diffusion.cuda_graph import GraphedForward
    from vllm_omni.diffusion.data import OmniDiffusionConfig, TransformerConfig
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3

    monkeypatch.setattr(transformer_cosmos3, "_get_ulysses_state", lambda: (1, 0, None))
    monkeypatch.setattr(current_omni_platform, "get_graphed_forward_cls", lambda: GraphedForward)
    model = transformer_cosmos3.Cosmos3VFMTransformer(
        OmniDiffusionConfig(
            tf_model_config=TransformerConfig.from_dict(
                _tiny_cosmos3_config(action_gen=True, max_action_dim=3, num_embodiment_domains=4)
            ),
            dtype=torch.float32,
        ),
        sound_gen=True,
        sound_dim=3,
        sound_latent_fps=24.0,
    ).eval()
    for parameter in model.parameters():
        parameter.fill_(0.1)
    kwargs = dict(
        hidden_states=torch.ones(1, 2, 1, 2, 2),
        timestep=torch.tensor([1.0]),
        text_ids=torch.tensor([[1, 2]]),
        text_mask=torch.ones(1, 2, dtype=torch.long),
        video_shape=(1, 2, 2),
    )
    if mode == "action":
        kwargs.update(
            action_latents=torch.ones(1, 5, 3),
            action_domain_ids=torch.tensor([2]),
            action_noisy_mask=torch.tensor([[[0.0], [1.0], [1.0], [1.0], [1.0]]]),
        )
    elif mode == "sound":
        kwargs["sound_latents"] = torch.ones(1, 3, 4)
    elif mode in ("control", "multi_control"):
        count = 2 if mode == "multi_control" else 1
        kwargs["control_latents"] = [kwargs["hidden_states"] * (i + 2) for i in range(count)]
        kwargs["control_weights"] = [1.0, 3.0][:count]
    else:
        kwargs["noisy_frame_mask"] = torch.zeros(1, 1, 1, 1, 1)

    expected = model(**kwargs)
    model.reset_cache()
    model.enable_cuda_graphs(torch.device("cpu"))
    first = model(**kwargs)
    second = model(**kwargs)
    torch.testing.assert_close(first, expected, rtol=0, atol=0)
    torch.testing.assert_close(second, expected, rtol=0, atol=0)
    assert model._und_graph.eager_calls == 1
    assert model._gen_graph.eager_calls == 2
    assert model._embed_graph.eager_calls == 0


@torch.no_grad()
def test_gen_graph_forwards_control_weights_and_gather_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.data import OmniDiffusionConfig, TransformerConfig
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3

    model = transformer_cosmos3.Cosmos3VFMTransformer(
        OmniDiffusionConfig(tf_model_config=TransformerConfig.from_dict(_tiny_cosmos3_config()), dtype=torch.float32)
    )
    model.norm_moe_gen = nn.Identity()
    calls = []

    def run(hidden, **kwargs):
        calls.append(kwargs)
        return hidden * kwargs["control_weights"][0]

    monkeypatch.setattr(model, "_run_gen_layers", run)
    for weights in ((0.25, 0.75), (0.75, 0.25)):
        result = model._graph_gen_forward(
            hidden=torch.ones(1),
            kv=[],
            freqs=(torch.zeros(1), torch.zeros(1)),
            control_token_sizes=(4, 4),
            control_weights=weights,
            gather_output=False,
        )
        assert result.item() == weights[0]
        assert calls[-1]["control_token_sizes"] == (4, 4)
        assert calls[-1]["control_weights"] == weights
        assert calls[-1]["gather_output"] is False


@pytest.mark.parametrize("use_graphs", [False, True])
@torch.inference_mode()
def test_seacache_hits_skip_graph_and_refresh_preserves_graphs(monkeypatch, use_graphs) -> None:
    from vllm_omni.diffusion.cache.seacache import SeaCacheConfig, apply_sea_cache_hook
    from vllm_omni.diffusion.cuda_graph import GraphedForward
    from vllm_omni.diffusion.data import OmniDiffusionConfig, TransformerConfig
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3

    monkeypatch.setattr(transformer_cosmos3, "_get_ulysses_state", lambda: (1, 0, None))
    monkeypatch.setattr(current_omni_platform, "get_graphed_forward_cls", lambda: GraphedForward)
    model = transformer_cosmos3.Cosmos3VFMTransformer(
        OmniDiffusionConfig(tf_model_config=TransformerConfig.from_dict(_tiny_cosmos3_config()), dtype=torch.float32)
    ).eval()
    for parameter in model.parameters():
        parameter.fill_(0.1)
    if use_graphs:
        model.enable_cuda_graphs(torch.device("cpu"))
    metadata = SimpleNamespace(step=0)
    hook = apply_sea_cache_hook(
        model,
        SeaCacheConfig(threshold=100.0, residual_order=0),
        current_step_callback=lambda: metadata.step,
        current_sigma_callback=lambda: 1.0,
        num_inference_steps_callback=lambda: 4,
    )
    stack_outputs = []
    handle = model.norm_moe_gen.register_forward_hook(
        lambda module, args, output: stack_outputs.append(output.detach().clone())
    )
    for request in range(2):
        model.reset_cache()
        hook.reset_state(model)
        hook.state_manager.set_context("cond")
        kwargs = dict(
            hidden_states=torch.full((1, 2, 1, 2, 2), float(request + 1)),
            timestep=torch.ones(1),
            text_ids=torch.tensor([[1, request + 2]]),
            text_mask=torch.ones(1, 2, dtype=torch.long),
            video_shape=(1, 2, 2),
        )
        outputs = []
        for step in range(4):
            metadata.step = step
            outputs.append(model(**kwargs).clone())
            assert len(stack_outputs) == request * 2 + (2 if step == 3 else 1)
        assert hook.full_count == hook.skip_count == 2
        # Reconstructing a cached residual introduces subtraction/addition
        # rounding even for identical inputs; this checks hit dispatch, not
        # exact parity between SeaCache and an uncached forward.
        for output in outputs[1:]:
            torch.testing.assert_close(output, outputs[0])
        if use_graphs:
            assert model._gen_graph.eager_calls == (request + 1) * 2
            assert model._und_graph.eager_calls == request + 1
    handle.remove()
