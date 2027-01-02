# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Contracts of the MiniMax-H3-Image pipeline that do not need real weights."""

from __future__ import annotations

import gc
import json
import weakref
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from vllm_omni.diffusion.data import DiffusionOutput, DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.diffusion_engine import DiffusionEngine
from vllm_omni.diffusion.models.minimax_h3 import image_vae, pipeline_minimax_h3
from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3_image as h3i
from vllm_omni.diffusion.models.minimax_h3.adaln_cache import MiniMaxH3RuntimeAdalnCache
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3DiTArchConfig
from vllm_omni.diffusion.models.minimax_h3.packed_sequence import minimax_h3_packed_sequence_ref2va_blocks
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

_RELEASE_PDD = {
    "num_inference_steps": 6,
    "sigmas": [1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724, 0.23200887441635132, 0.0],
}


@pytest.mark.parametrize(
    ("size", "area", "canvas"),
    [
        ((1024, 1024), 2048 * 2048, (2048, 2048)),
        # Matches the reference implementation's log for a 16:9 request.
        ((1280, 720), 2048 * 2048, (2720, 1536)),
        # At or above the area: only aligned to the 32px grid.
        ((4736, 3552), 2048 * 2048, (4736, 3552)),
        ((4000, 3000), 2048 * 2048, (4000, 3008)),
        ((1024, 1024), None, (1024, 1024)),
        ((1024, 1024), 32 * 32, (1024, 1024)),
    ],
)
def test_generation_canvas(size, area, canvas):
    assert h3i.minimax_h3_image_generation_canvas(*size, area) == canvas


@pytest.mark.parametrize("value", [1023, 4096 * 4096 + 1, True, 2.0e6, "4194304"])
def test_min_generation_area_rejects_out_of_range(value):
    with pytest.raises(OmniClientError):
        h3i.minimax_h3_validate_min_generation_area(value)


@pytest.mark.parametrize(
    ("size", "bounds", "expected"),
    [
        ((1024, 1024), (1024, 2048), None),
        ((1536, 2048), (1024, 2048), None),
        ((512, 768), (1024, 2048), (1024, 1536)),
        ((3000, 4000), (1024, 2048), (2048, 2720)),
        ((1500, 2000), (1024, 1024), (1024, 1376)),
    ],
)
def test_reference_short_edge_bounds(size, bounds, expected):
    assert h3i.minimax_h3_image_reference_size(*size, min_short_edge=bounds[0], max_short_edge=bounds[1]) == expected


def test_reference_grid_is_even_16px_cells():
    assert h3i.minimax_h3_image_reference_grid(1024, 1024) == (64, 64)
    assert h3i.minimax_h3_image_reference_grid(1050, 1000) == (62, 64)


def test_release_pdd_grid_and_run_sigmas():
    grid = h3i.minimax_h3_image_pdd_grid(_RELEASE_PDD)
    assert len(grid) == 7
    sigmas = h3i.minimax_h3_image_run_sigmas(grid)
    assert len(sigmas) == 7 and sigmas[0] == 1.0 and sigmas[-1] == 0.0
    # Each sigma survives the FP32 timestep round trip unchanged.
    timesteps = torch.tensor([1.0 - s for s in sigmas[:-1]], dtype=torch.float32)
    assert sigmas[:-1] == (1.0 - timesteps).tolist()


@pytest.mark.parametrize(
    "config",
    [
        {"num_inference_steps": 2, "sigmas": [1.0, 0.5]},
        {"num_inference_steps": 2, "sigmas": [1.0, 0.5, 0.1]},
        {"num_inference_steps": 2, "sigmas": [0.9, 0.5, 0.0]},
        {"num_inference_steps": 2, "sigmas": [1.0, 1.0, 0.0]},
        {"num_inference_steps": True, "sigmas": [1.0, 0.0]},
        {"num_inference_steps": 1, "sigmas": "1,0"},
    ],
)
def test_pdd_grid_rejects_invalid_configs(config):
    with pytest.raises(ValueError):
        h3i.minimax_h3_image_pdd_grid(config)


class _FakeTokenizer:
    special = {"<|vision_start|>": 900, "<|vision_end|>": 901, "<|image_pad|>": 902}

    def __call__(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return {"input_ids": [ord(char) for char in text]}

    def convert_tokens_to_ids(self, token):
        return self.special[token]


def test_presentation_labels_references_and_pads_to_eight():
    ids, tags, text_len = h3i.minimax_h3_image_presentation(_FakeTokenizer(), prompt="hi", image_token_counts=[3, 1])
    label1, label2 = [ord(c) for c in "Picture 1: "], [ord(c) for c in "Picture 2: "]
    expected = label1 + [900, 902, 902, 902, 901] + label2 + [900, 902, 901] + [ord("h"), ord("i")]
    assert text_len == len(expected) == tags.numel()
    assert ids.numel() % 8 == 0
    assert ids[:text_len].tolist() == expected
    assert ids[text_len:].tolist() == [0] * (ids.numel() - text_len)
    visual = [0] * 5
    assert tags.tolist() == [1] * len(label1) + visual + [1] * len(label2) + [0] * 3 + [1, 1]


def test_presentation_truncates_each_text_segment():
    ids, _, text_len = h3i.minimax_h3_image_presentation(_FakeTokenizer(), prompt="x" * 5000, image_token_counts=[])
    assert text_len == 4096 and ids.numel() == 4096


def test_packed_layout_accepts_audio_free_targets():
    packed = minimax_h3_packed_sequence_ref2va_blocks(
        text_len=10,
        latent_t=1,
        latent_h=8,
        latent_w=8,
        audio_t=0,
        ref_blocks=[{"kind": "image", "latent_h": 4, "latent_w": 6}],
        seq_len=64,
    )
    assert packed["audio_pos"].numel() == 0
    assert int((~packed["update_mask"]).sum()) == 4 * 6 // 4
    assert packed["img_pos"].numel() == 16 + 6
    with pytest.raises(ValueError, match="visual or audio"):
        minimax_h3_packed_sequence_ref2va_blocks(
            text_len=10, latent_t=0, latent_h=8, latent_w=8, audio_t=0, ref_blocks=[], seq_len=64
        )


@pytest.mark.parametrize("ref_grids", [[], [(4, 6)], [(4, 6), (8, 4), (2, 2)]])
def test_target_slice_matches_packed_update_mask(ref_grids):
    packed = minimax_h3_packed_sequence_ref2va_blocks(
        text_len=10,
        latent_t=1,
        latent_h=8,
        latent_w=8,
        audio_t=0,
        ref_blocks=[{"kind": "image", "latent_h": h, "latent_w": w} for h, w in ref_grids],
        seq_len=128,
    )
    n_cond = sum(h * w // 4 for h, w in ref_grids)
    h3i._require_reference_prefix(packed["update_mask"], n_cond)
    rows = torch.arange(packed["img_pos"].numel())
    mask = packed["update_mask"].view(-1).bool()
    assert torch.equal(rows[mask], rows[n_cond:])
    for wrong in (n_cond + 1, max(n_cond - 1, 0) if n_cond else 1):
        with pytest.raises(RuntimeError, match="reference rows"):
            h3i._require_reference_prefix(packed["update_mask"], wrong)


def test_euler_target_step_matches_shared_eta0_step():
    from vllm_omni.diffusion.models.minimax_h3.scheduling_minimax_h3_euler_ancestral import (
        minimax_h3_euler_eta0_step,
    )

    generator = torch.Generator().manual_seed(0)
    n_cond = 3
    rows = torch.randn(11, 64, generator=generator)
    velocity = torch.randn(11, 64, generator=generator).to(torch.bfloat16)
    anchors = rows[:n_cond].clone()
    sigmas = h3i.minimax_h3_image_run_sigmas(h3i.minimax_h3_image_pdd_grid(_RELEASE_PDD))
    for sigma_curr, sigma_next in zip(sigmas[:-1], sigmas[1:]):
        target = rows[n_cond:].clone()
        expected = minimax_h3_euler_eta0_step(
            target, target + sigma_curr * velocity[n_cond:].float(), sigma_curr=sigma_curr, sigma_next=sigma_next
        )
        h3i._euler_target_step(rows, velocity, n_cond, torch.tensor(sigma_curr - sigma_next))
        torch.testing.assert_close(rows[n_cond:], expected, rtol=1e-5, atol=1e-5)
        assert torch.equal(rows[:n_cond], anchors)


def test_arch_config_audio_enabled_contract():
    assert MiniMaxH3DiTArchConfig.from_mapping({"audio_enabled": False}).audio_enabled is False
    assert MiniMaxH3DiTArchConfig.from_mapping({}).audio_enabled is True
    with pytest.raises(ValueError, match="bool"):
        MiniMaxH3DiTArchConfig.from_mapping({"audio_enabled": 0})
    with pytest.raises(ValueError, match="pdd_steps"):
        MiniMaxH3DiTArchConfig.from_mapping({"audio_enabled": False, "pdd_steps": 32})


def test_text_encoder_root_resolution(tmp_path):
    base = tmp_path / "base"
    (base / "text_encoder").mkdir(parents=True)
    release = tmp_path / "release"
    release.mkdir()
    index: dict[str, Any] = {
        "text_encoder": [
            "transformers",
            "Qwen3VLForConditionalGeneration",
            {"pretrained_model_name_or_path": str(base), "subfolder": "text_encoder"},
        ]
    }
    assert h3i.MiniMaxH3ImagePipeline._resolve_text_encoder_root(index, release) == str(base)
    assert h3i.MiniMaxH3ImagePipeline._resolve_text_encoder_root({}, release) == str(release)
    # The Hub release bundles text_encoder/ while model_index.json still names
    # the base repository: the bundled copy wins and nothing is downloaded.
    (release / "text_encoder").mkdir()
    assert h3i.MiniMaxH3ImagePipeline._resolve_text_encoder_root(index, release) == str(release)
    index["text_encoder"][2]["subfolder"] = "encoder"
    with pytest.raises(ValueError, match="unsupported"):
        h3i.MiniMaxH3ImagePipeline._resolve_text_encoder_root(index, tmp_path)


def test_post_process_truncates_like_the_released_writer():
    post = h3i.get_minimax_h3_image_post_process_func(None)
    pixels = torch.tensor([0.0, 0.5, 254.9 / 255, 1.0]).view(1, 1, 1, 4).expand(1, 3, 1, 4)
    array = post(pixels, output_type="np")
    assert array.dtype.name == "uint8"
    assert array[0, 0, :, 0].tolist() == [0, 127, 254, 255]


def test_post_process_honors_request_output_type():
    engine = object.__new__(DiffusionEngine)
    engine.od_config = OmniDiffusionConfig(model_class_name="MiniMaxH3ImagePipeline")
    engine._init_process_hooks(engine.od_config)

    latent = torch.full((1, h3i._LATENT_CHANNELS, 1, 4, 6), 0.25)
    latent_request = OmniDiffusionRequest("a bicycle", OmniDiffusionSamplingParams(output_type="latent"), "latent")
    result = engine.postprocess_output(latent_request, DiffusionOutput(output=latent))[0]
    assert len(result.images) == 1
    assert result.images[0] is latent

    pixels = torch.tensor([17, 32, 255], dtype=torch.uint8).view(1, 1, 1, 3)
    pil_request = OmniDiffusionRequest("a bicycle", OmniDiffusionSamplingParams(), "pil")
    result = engine.postprocess_output(pil_request, DiffusionOutput(output=pixels))[0]
    assert len(result.images) == 1
    image = result.images[0]
    assert isinstance(image, Image.Image)
    assert image.getpixel((0, 0)) == (17, 32, 255)

    np_request = OmniDiffusionRequest("a bicycle", OmniDiffusionSamplingParams(output_type="np"), "np")
    result = engine.postprocess_output(np_request, DiffusionOutput(output=pixels))[0]
    assert len(result.images) == 1
    array = result.images[0]
    assert isinstance(array, np.ndarray)
    np.testing.assert_array_equal(array, pixels.numpy())


@pytest.mark.parametrize(
    ("length", "starts"),
    [
        (256, [0]),
        (200, [0]),
        (1024, [0, 192, 384, 576, 768]),
        (2048, [0, 176, 352, 528, 704, 880, 1056, 1232, 1408, 1600, 1792]),
    ],
)
def test_vae_tile_split(length, starts):
    got, lengths, overlaps = image_vae._split_tiles(length, 256, 64)
    assert got == starts
    if length <= 256:
        assert lengths == [length] and overlaps == []
    else:
        assert got[-1] + lengths[-1] == length
        assert all(o >= 64 and o % 16 == 0 for o in overlaps)


def test_vae_batches_tiles_in_order_with_a_short_final_batch():
    tiles = [torch.full((2, 1, 1, 1), value) for value in range(5)]
    batch_sizes = []

    def decode(tile_batch):
        batch_sizes.append(tile_batch.shape[0])
        return tile_batch + 1

    actual = image_vae._run_tiles(tiles, decode, None, tile_batch_size=3)
    assert batch_sizes == [6, 4]
    assert len(actual) == len(tiles)
    assert all(torch.equal(decoded, tile + 1) for decoded, tile in zip(actual, tiles, strict=True))


def test_vae_decode_latent_batched_matches_single_tile_with_uneven_final_batch():
    torch.manual_seed(0)
    with torch.device("cpu"):
        vae = image_vae.MiniMaxH3ImageVAE(_tiny_vae_config()).eval()
    for parameter in vae.decoder.parameters():
        parameter.data.normal_(0, 0.02)
    latent = torch.randn(1, 24, 1, 6, 8)
    num_tiles = len(image_vae._split_tiles(6 * 16, 32, 16)[0]) * len(image_vae._split_tiles(8 * 16, 32, 16)[0])
    batch_size = 6
    assert num_tiles > batch_size and num_tiles % batch_size != 0

    with torch.no_grad():
        vae.decode_tile_batch_size = 1
        ref = vae.decode_latent(latent)
        vae.decode_tile_batch_size = batch_size
        batched = vae.decode_latent(latent, use_cuda_graph=True)

    assert vae._decode_graphs is None
    torch.testing.assert_close(batched, ref, rtol=1e-5, atol=1e-5)


def test_vae_tiles_reassemble_identity():
    # Encoder inputs are cropped to the 16px grid.
    x = torch.arange(3 * 608 * 528, dtype=torch.float32).view(1, 3, 608, 528)
    y_idx, y_len, y_ov = image_vae._split_tiles(608, 256, 64)
    x_idx, x_len, x_ov = image_vae._split_tiles(528, 256, 64)
    rows = [[x[..., t : t + h, s : s + w] for s, w in zip(x_idx, x_len)] for t, h in zip(y_idx, y_len)]
    torch.testing.assert_close(image_vae._assemble_tiles(rows, y_ov, x_ov), x, rtol=1e-6, atol=0)


def _reference_loop_assemble_tiles(
    rows: list[list[torch.Tensor]],
    y_overlap: list[int],
    x_overlap: list[int],
    *,
    use_blended_left_neighbor: bool = False,
) -> torch.Tensor:
    ny, nx = len(rows), len(rows[0])
    last_row, last_col = ny - 1, nx - 1
    height = sum(row[0].shape[-2] - (y_overlap[i] if i < last_row else 0) for i, row in enumerate(rows))
    width = sum(tile.shape[-1] - (x_overlap[j] if j < last_col else 0) for j, tile in enumerate(rows[0]))
    output = rows[0][0].new_empty((*rows[0][0].shape[:-2], height, width))
    y_offset = 0
    for i, row in enumerate(rows):
        row_height = row[0].shape[-2] - (y_overlap[i] if i < last_row else 0)
        x_offset = 0
        vert_blended: list[torch.Tensor] = []
        for j, tile in enumerate(row):
            if i > 0:
                tile = image_vae._blend(rows[i - 1][j], tile, y_overlap[i - 1], dim=-2)
            vert_blended.append(tile)
            if j > 0:
                left = vert_blended[j - 1] if use_blended_left_neighbor else row[j - 1]
                tile = image_vae._blend(left, tile, x_overlap[j - 1], dim=-1)
            if i < last_row:
                tile = tile[..., : -y_overlap[i], :]
            if j < last_col:
                tile = tile[..., :, : -x_overlap[j]]
            output[..., y_offset : y_offset + tile.shape[-2], x_offset : x_offset + tile.shape[-1]].copy_(tile)
            x_offset += tile.shape[-1]
        y_offset += row_height
    return output


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    ("tile_shape", "y_ov", "x_ov"),
    [
        ((1, 3, 24, 32), [6, 10], [4, 12, 8]),
        ((1, 3, 32, 24), [16], [8, 12]),
        ((2, 3, 1, 16, 24), [10, 10, 7], [13, 13, 13, 12, 12]),
    ],
)
def test_vae_tiles_vectorized_assembly_matches_loop_reference(dtype, tile_shape, y_ov, x_ov):
    gen = torch.Generator().manual_seed(17)
    ny, nx = len(y_ov) + 1, len(x_ov) + 1
    rows = [[torch.randn(tile_shape, generator=gen, dtype=dtype) for _ in range(nx)] for _ in range(ny)]

    actual = image_vae._assemble_tiles(rows, y_ov, x_ov)
    expected = _reference_loop_assemble_tiles(rows, y_ov, x_ov)
    assert torch.equal(actual, expected)

    # Confirm the independent tiles actually exercise unblended-neighbor corner semantics.
    blended_neighbor = _reference_loop_assemble_tiles(rows, y_ov, x_ov, use_blended_left_neighbor=True)
    assert not torch.equal(actual, blended_neighbor)


@pytest.mark.parametrize(("y_ov", "x_ov"), [([], [4, 4]), ([4, 4], [])])
def test_vae_assembly_preserves_strided_input_tiles(y_ov, x_ov):
    tiles = torch.randn(len(y_ov) + 1, len(x_ov) + 1, 1, 3, 12, 16, generator=torch.Generator().manual_seed(17))
    original = tiles.clone()
    rows = [[tile[..., ::2] for tile in row] for row in tiles]
    expected = _reference_loop_assemble_tiles(rows, y_ov, x_ov)
    actual = image_vae._assemble_tiles(rows, y_ov, x_ov)
    assert torch.equal(actual, expected)
    assert torch.equal(tiles, original)


@pytest.mark.parametrize("latent_in", [False, True])
@pytest.mark.parametrize("gathered", [False, True])
def test_vae_tiled_honors_assembly_override(monkeypatch, latent_in, gathered):
    vae = image_vae.MiniMaxH3ImageVAE(_tiny_vae_config())
    side = 32 if latent_in else 2
    tiles = torch.randn(15, 1, 3, 1, side, side, generator=torch.Generator().manual_seed(17))
    outputs = tiles if gathered else list(tiles)
    monkeypatch.setattr(image_vae, "_run_tiles", lambda *args, **kwargs: outputs)
    sentinel = torch.tensor(42)

    def assemble(rows, y_overlap, x_overlap):
        assert isinstance(rows, list) and all(isinstance(row, list) for row in rows)
        assert [len(row) for row in rows] == [5, 5, 5]
        assert torch.equal(torch.stack([tile for row in rows for tile in row]), tiles)
        overlap = 16 if latent_in else 1
        assert y_overlap == [overlap] * 2 and x_overlap == [overlap] * 4
        return sentinel

    vae.assemble_tiles = assemble
    x = torch.zeros(1, 24, 1, 4, 6) if latent_in else torch.zeros(1, 3, 1, 64, 96)
    assert vae._tiled(x, torch.clone, latent_in=latent_in) is sentinel


def test_rank0_only_assembly_reuses_receive_storage(monkeypatch):
    vae = image_vae.MiniMaxH3ImageVAE(_tiny_vae_config())
    tiles = torch.randn(15, 1, 3, 1, 32, 32, generator=torch.Generator().manual_seed(17))
    rows = [list(row) for row in tiles.view(3, 5, *tiles.shape[1:])]
    expected = _reference_loop_assemble_tiles(rows, [16] * 2, [16] * 4)
    monkeypatch.setattr(image_vae, "_group_world", lambda group: (2, 0))
    storage = []

    monkeypatch.setattr(image_vae.dist, "get_global_rank", lambda group, rank: rank)
    monkeypatch.setattr(image_vae.dist, "P2POp", _FakeP2POp)

    def receive(ops):
        (op,) = ops
        assert op.peer == 1 and op.op is image_vae.dist.irecv
        op.tensor.copy_(tiles[8:])
        storage.append(op.tensor.untyped_storage().data_ptr())
        return [_CompletedReq()]

    assemble = image_vae._assemble_grid

    def check_grid(grid, y_overlap, x_overlap):
        assert [grid.data_ptr()] == storage
        return assemble(grid, y_overlap, x_overlap)

    monkeypatch.setattr(image_vae.dist, "batch_isend_irecv", receive)
    monkeypatch.setattr(image_vae, "_assemble_grid", check_grid)
    rank_zero = iter(tiles[:8])
    latent = torch.zeros(1, 24, 1, 4, 6)
    actual = vae._tiled(latent, lambda _: next(rank_zero), latent_in=True, group=object(), rank0_only=True)
    assert torch.equal(actual, expected)


def _tiny_vae_config() -> dict:
    return {
        "_class_name": "MiniMaxH3ImageVAE",
        "latent_channels": 24,
        "latents_mean": [0.1] * 24,
        "latents_std": [2.0] * 24,
        "vae_tile_size": 32,
        "vae_tile_overlap_min": 16,
        "vit_decoder_2d": True,
        "vit_decoder_kwargs": {
            "dim_head": 16,
            "heads": 2,
            "num_layers": 1,
            "rope_dim_ratio": 0.5,
            "rope_theta": 100.0,
            "norm_type": "rms_norm",
            "qk_norm_type": "rms_norm",
        },
    }


def test_vae_round_trip_shapes_and_fp32_statistics(tmp_path):
    from PIL import Image
    from safetensors.torch import save_file

    config = _tiny_vae_config()
    with torch.device("cpu"):
        model = image_vae.MiniMaxH3ImageVAE(config)
    (tmp_path / "config.json").write_text(json.dumps(config))
    save_file(
        {k: v.contiguous() for k, v in model.state_dict().items()},
        str(tmp_path / "diffusion_pytorch_model.safetensors"),
    )
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        # Built inside a BF16 default-dtype context, as the diffusion loader does.
        vae = image_vae.MiniMaxH3ImageVAE.from_pretrained(tmp_path)
    finally:
        torch.set_default_dtype(previous)
    assert all(p.dtype == torch.float32 for p in vae.parameters())
    assert vae.latents_std.dtype == torch.float32 and vae.pixel_std.dtype == torch.float32
    image = Image.fromarray((torch.rand(70, 50, 3) * 255).to(torch.uint8).numpy())
    latent = vae.encode_image_latent(image, generator=torch.Generator().manual_seed(0))
    # Cropped top-left to the 16px grid: 64x48 pixels -> 4x3 latent cells.
    assert latent.shape == (1, 24, 1, 4, 3)
    assert torch.equal(latent, latent.half().float())
    again = vae.encode_image_latent(image, generator=torch.Generator().manual_seed(0))
    assert torch.equal(latent, again)
    pixels = vae.decode_latent(vae.normalize_latent(latent))
    assert pixels.shape == (1, 3, 64, 48)
    assert pixels.dtype == torch.float32 and 0.0 <= pixels.min() and pixels.max() <= 1.0


def test_prepare_decoder_weights_keeps_fp32_rope_bases():
    with torch.device("cpu"):
        vae = image_vae.MiniMaxH3ImageVAE(_tiny_vae_config())
    ropes = [m for m in vae.decoder.modules() if isinstance(m, image_vae._RotaryEmbedding2d)]
    assert ropes
    expected = [m.inv_freq.clone() for m in ropes]

    vae.prepare_decoder_weights(torch.bfloat16)
    assert all(p.dtype == torch.bfloat16 for p in vae.decoder.parameters())
    for m, want in zip(ropes, expected):
        assert m.inv_freq.dtype == torch.float32
        torch.testing.assert_close(m.inv_freq, want, rtol=0, atol=0)

    # A second call must not recast the module and drop captured decode graphs.
    sentinel = object()
    vae._decode_graphs = sentinel
    vae.prepare_decoder_weights(torch.bfloat16)
    assert vae._decode_graphs is sentinel


def test_tile_graphs_avoids_reference_cycle_and_releases_explicitly():
    events: list[str] = []

    class _FakeStream:
        def synchronize(self) -> None:
            events.append("sync")

    class _FakeGraph:
        def reset(self) -> None:
            events.append("reset")

    with torch.device("cpu"):
        vae = image_vae.MiniMaxH3ImageVAE(_tiny_vae_config())
    graphs = image_vae._TileGraphs(vae._decode_tile, autocast_dtype=torch.bfloat16)
    graphs.entries[("shape",)] = [(_FakeGraph(), None, None, _FakeStream())]  # type: ignore[list-item]
    vae._decode_graphs = graphs

    vae.prepare_decoder_weights(torch.bfloat16)
    assert vae._decode_graphs is None
    assert graphs.entries == {}
    assert events == ["sync", "reset"]

    events.clear()
    graphs.max_shapes = 1
    graphs.entries[("evicted",)] = [(_FakeGraph(), None, None, _FakeStream())]  # type: ignore[list-item]
    graphs._capture = lambda _z: (_FakeGraph(), None, None, _FakeStream())  # type: ignore[method-assign]
    graphs._replicas(torch.zeros(1), 1)
    assert ("evicted",) not in graphs.entries
    assert events == ["sync", "reset"]

    vae._decode_graphs = image_vae._TileGraphs(vae._decode_tile, autocast_dtype=torch.bfloat16)
    dangling_graphs = vae._decode_graphs
    vae_ref = weakref.ref(vae)
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        del vae
        assert vae_ref() is None
    finally:
        if was_enabled:
            gc.enable()

    with pytest.raises(RuntimeError, match="collected"):
        _ = dangling_graphs.fn


def test_vae_rejects_non_image_configs():
    config = _tiny_vae_config()
    config["vit_decoder_2d"] = False
    with pytest.raises(ValueError, match="vit_decoder_2d"):
        image_vae.MiniMaxH3ImageVAE(config)
    config = _tiny_vae_config()
    config["vit_decoder_kwargs"]["norm_type"] = "layer_norm"
    with pytest.raises(ValueError, match="norm_type"):
        image_vae.MiniMaxH3ImageVAE(config)


def _reference_float_resize(pixels: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """The released resize: quantize, PIL LANCZOS, return ``uint8 / 255``."""
    import numpy as np
    from PIL import Image

    out = []
    for image in pixels:
        array = (image * 255).clamp(0, 255).to(torch.uint8).permute(1, 2, 0).numpy()
        resized = Image.fromarray(array).resize((width, height), Image.Resampling.LANCZOS)
        out.append(torch.from_numpy(np.asarray(resized).copy()).permute(2, 0, 1))
    return torch.stack(out).float().div_(255)


def test_uint8_output_path_matches_the_released_float_path():
    torch.manual_seed(0)
    pixels = torch.rand(1, 3, 96, 64)
    post = h3i.get_minimax_h3_image_post_process_func(None)
    expected = post(_reference_float_resize(pixels, 50, 70), output_type="np")
    resized = h3i.minimax_h3_resize_image_output(h3i.minimax_h3_quantize_image(pixels), 50, 70)
    assert resized.dtype == torch.uint8
    assert (post(resized, output_type="np") == expected).all()
    # Without a resize the writer quantizes the decoded floats directly.
    assert (post(h3i.minimax_h3_quantize_image(pixels), output_type="np") == post(pixels, output_type="np")).all()


@pytest.mark.parametrize(("world", "count"), [(4, 121), (4, 6), (3, 7), (4, 3), (2, 15), (2, 16), (8, 441)])
@pytest.mark.parametrize("batch_size", [1, 3, 8])
def test_tiles_spread_over_ranks_keep_their_order(monkeypatch, world, count, batch_size):
    tiles = [torch.full((1, 2), float(index)) for index in range(count)]

    def fn(tile):
        return tile * 10 + 1

    expected = [fn(tile) for tile in tiles]
    results = []
    for rank in range(world):
        monkeypatch.setattr(image_vae, "_group_world", lambda group, rank=rank: (world, rank))

        def all_gather(out, inp, group=None):
            per_rank = inp.shape[0]
            shards = [torch.stack(expected[peer::world]) for peer in range(world)]
            assert torch.equal(inp[: len(shards[rank])], shards[rank])
            out.fill_(torch.nan)
            for peer, shard in enumerate(shards):
                out[peer * per_rank : peer * per_rank + len(shard)] = shard

        monkeypatch.setattr(image_vae.dist, "all_gather_into_tensor", all_gather)
        batches = []

        def decode(batch):
            batches.append(batch[:, 0].tolist())
            return fn(batch)

        results.append(image_vae._run_tiles(tiles, decode, group=object(), tile_batch_size=batch_size))
        indices = list(range(count)) if count < world else list(range(rank, count, world))
        assert batches == [indices[i : i + batch_size] for i in range(0, len(indices), batch_size)]
    for got in results:
        assert len(got) == count
        assert all(torch.equal(a, b) for a, b in zip(got, expected))


@pytest.mark.parametrize(("rank", "count"), [(0, 9), (1, 9), (0, 1), (1, 1)])
def test_batched_vae_tiles_sync_oom_before_gather(monkeypatch, rank, count):
    tiles = [torch.ones(1, 2) for _ in range(count)]
    error_group = object()
    monkeypatch.setattr(image_vae, "_group_world", lambda group: (2, rank))

    def decode(batch):
        if rank == 0:
            raise torch.OutOfMemoryError("CUDA memory exhausted")
        return batch

    def all_reduce(status, op, group):
        assert group is error_group
        assert status.item() == (1 if rank == 0 else 0)
        status.fill_(1)

    def all_gather(*args, **kwargs):
        pytest.fail("A rank entered tile gather after a peer ran out of memory")

    monkeypatch.setattr(image_vae.dist, "all_reduce", all_reduce)
    monkeypatch.setattr(image_vae.dist, "all_gather_into_tensor", all_gather)
    with pytest.raises(torch.OutOfMemoryError, match="MiniMax H3 image VAE tiles failed"):
        image_vae._run_tiles(tiles, decode, object(), tile_batch_size=8, error_group=error_group)


class _CompletedReq:
    def wait(self) -> None:
        return None


class _FakeP2POp:
    def __init__(self, op, tensor, peer, group=None):
        self.op = op
        self.tensor = tensor
        self.peer = peer
        self.group = group


def _fail_direct_p2p(*args, **kwargs):
    pytest.fail("rank0_only gather should use dist.batch_isend_irecv rather than unbatched isend/irecv")


@pytest.mark.parametrize(
    ("world", "count", "batch_size"),
    [(2, 9, 1), (2, 11, 3), (4, 15, 2), (4, 5, 1), (2, 1, 1), (2, 1, 4), (4, 2, 1), (4, 2, 4), (8, 441, 8)],
)
def test_rank0_only_tiles_p2p_gather_matches_single_rank(monkeypatch, world, count, batch_size):
    tiles = [torch.full((1, 2), float(index)) for index in range(count)]
    batches: list[list[list[float]]] = [[] for _ in range(world)]

    def make_fn(rank: int):
        def fn(x):
            batches[rank].append(x[:, 0].tolist())
            return x * 10 + 1

        return fn

    expected = [tile * 10 + 1 for tile in tiles]
    # Simulate non-zero ranks sending chunks into per-peer queues, then rank 0 receiving them.
    in_flight: dict[int, list[torch.Tensor]] = {peer: [] for peer in range(1, world)}

    monkeypatch.setattr(image_vae.dist, "get_global_rank", lambda group, r: r)
    monkeypatch.setattr(image_vae.dist, "P2POp", _FakeP2POp)
    monkeypatch.setattr(image_vae.dist, "isend", _fail_direct_p2p)
    monkeypatch.setattr(image_vae.dist, "irecv", _fail_direct_p2p)
    monkeypatch.setattr(
        image_vae.dist,
        "all_gather_into_tensor",
        lambda *args, **kwargs: pytest.fail("rank0_only must not call all_gather_into_tensor"),
    )

    for rank in range(1, world):
        monkeypatch.setattr(image_vae, "_group_world", lambda group, rank=rank: (world, rank))

        def peer_batch(ops, rank=rank):
            assert len(ops) == 1
            op = ops[0]
            assert op.op is image_vae.dist.isend and op.peer == 0
            in_flight[rank].append(op.tensor.clone())
            return [_CompletedReq()]

        monkeypatch.setattr(image_vae.dist, "batch_isend_irecv", peer_batch)
        out = image_vae._run_tiles(tiles, make_fn(rank), group=object(), tile_batch_size=batch_size, rank0_only=True)
        assert out is None
        if rank >= count:
            assert not batches[rank]
            assert not in_flight[rank]
        else:
            assert len(in_flight[rank]) == 1

    monkeypatch.setattr(image_vae, "_group_world", lambda group: (world, 0))
    rank0_batch_calls = 0

    def rank0_batch(ops):
        nonlocal rank0_batch_calls
        rank0_batch_calls += 1
        assert len(ops) == min(world - 1, count - 1)
        reqs = []
        for op in ops:
            assert op.op is image_vae.dist.irecv
            assert op.peer < count, f"Rank 0 must not post irecv for empty peer {op.peer}"
            sent = in_flight[op.peer].pop(0)
            assert op.tensor.shape == sent.shape
            op.tensor.copy_(sent)
            reqs.append(_CompletedReq())
        return reqs

    monkeypatch.setattr(image_vae.dist, "batch_isend_irecv", rank0_batch)
    got = image_vae._run_tiles(tiles, make_fn(0), group=object(), tile_batch_size=batch_size, rank0_only=True)
    assert got is not None and len(got) == count
    assert rank0_batch_calls == (1 if count > 1 else 0)
    assert all(torch.equal(a, b) for a, b in zip(got, expected))
    assert all(not chunks for chunks in in_flight.values())
    for rank, shard in enumerate(torch.tensor_split(torch.arange(count), world)):
        assert batches[rank] == [batch.tolist() for batch in shard.split(batch_size) if batch.numel()]


@pytest.mark.parametrize("tile_batch_size", [1, 4])
@pytest.mark.parametrize("inject_oom", [False, True])
def test_rank0_only_fewer_tiles_than_world_with_error_group(monkeypatch, tile_batch_size, inject_oom):
    world, count = 4, 2
    tiles = [torch.full((1, 2), float(index)) for index in range(count)]
    error_group = object()
    expected = [tile * 5 + 2 for tile in tiles]
    in_flight: dict[int, list[torch.Tensor]] = {peer: [] for peer in range(1, world)}
    barrier_ranks: list[int] = []

    monkeypatch.setattr(image_vae.dist, "get_global_rank", lambda group, r: r)
    monkeypatch.setattr(image_vae.dist, "P2POp", _FakeP2POp)
    monkeypatch.setattr(image_vae.dist, "isend", _fail_direct_p2p)
    monkeypatch.setattr(image_vae.dist, "irecv", _fail_direct_p2p)
    monkeypatch.setattr(
        image_vae.dist,
        "all_gather_into_tensor",
        lambda *args, **kwargs: pytest.fail("rank0_only must not call all_gather_into_tensor"),
    )

    for rank in range(world - 1, -1, -1):
        monkeypatch.setattr(image_vae, "_group_world", lambda group, rank=rank: (world, rank))

        def decode(batch, rank=rank):
            assert rank < count, f"Empty peer rank {rank} must not decode"
            if inject_oom and rank == 0:
                raise torch.OutOfMemoryError("CUDA memory exhausted")
            return batch * 5 + 2

        def all_reduce(status, op, group, rank=rank):
            assert group is error_group
            barrier_ranks.append(rank)
            if inject_oom:
                assert status.item() == (1 if rank == 0 else 0)
                status.fill_(1)
            else:
                assert status.item() == 0

        def batch_p2p(ops, rank=rank):
            assert not inject_oom
            reqs = []
            for op in ops:
                if rank == 0:
                    assert op.op is image_vae.dist.irecv and op.peer < count
                    sent = in_flight[op.peer].pop(0)
                    op.tensor.copy_(sent)
                else:
                    assert op.op is image_vae.dist.isend and rank < count and op.peer == 0
                    in_flight[rank].append(op.tensor.clone())
                reqs.append(_CompletedReq())
            return reqs

        monkeypatch.setattr(image_vae.dist, "all_reduce", all_reduce)
        monkeypatch.setattr(image_vae.dist, "batch_isend_irecv", batch_p2p)
        if inject_oom:
            with pytest.raises(torch.OutOfMemoryError, match="MiniMax H3 image VAE tiles failed"):
                image_vae._run_tiles(
                    tiles,
                    decode,
                    group=object(),
                    tile_batch_size=tile_batch_size,
                    error_group=error_group,
                    rank0_only=True,
                )
        else:
            out = image_vae._run_tiles(
                tiles,
                decode,
                group=object(),
                tile_batch_size=tile_batch_size,
                error_group=error_group,
                rank0_only=True,
            )
            if rank == 0:
                assert out is not None and len(out) == count
                assert all(torch.equal(a, b) for a, b in zip(out, expected))
            else:
                assert out is None

    assert sorted(barrier_ranks) == list(range(world))
    assert all(not chunks for chunks in in_flight.values())


@pytest.mark.parametrize("tile_batch_size", [1, 4])
@pytest.mark.parametrize(("rank", "count"), [(0, 9), (1, 9)])
@pytest.mark.parametrize("oom_stage", ["decode", "rank0_recv_buf", "peer_send_buf"])
def test_rank0_only_tiles_sync_oom_before_p2p(monkeypatch, tile_batch_size, rank, count, oom_stage):
    tiles = [torch.ones(1, 2) for _ in range(count)]
    error_group = object()
    monkeypatch.setattr(image_vae, "_group_world", lambda group: (2, rank))
    monkeypatch.setattr(image_vae.dist, "get_global_rank", lambda group, r: r)

    failing_rank = 1 if oom_stage == "peer_send_buf" else 0
    decode_calls = 0

    def decode(batch):
        nonlocal decode_calls
        decode_calls += 1
        if oom_stage == "decode" and rank == failing_rank:
            raise torch.OutOfMemoryError("CUDA memory exhausted")
        return batch

    if oom_stage == "rank0_recv_buf" and rank == 0:
        orig_new_empty = torch.Tensor.new_empty

        def fail_new_empty(self, size, *args, **kwargs):
            if tuple(size) == (count, 1, 2):
                raise torch.OutOfMemoryError("CUDA memory exhausted during rank-0 gather buffer allocation")
            return orig_new_empty(self, size, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "new_empty", fail_new_empty)

    if oom_stage == "peer_send_buf" and rank == 1:
        orig_stack = torch.stack

        def fail_stack(tensors, *args, **kwargs):
            if "out" not in kwargs:
                raise torch.OutOfMemoryError("CUDA memory exhausted during peer send buffer allocation")
            return orig_stack(tensors, *args, **kwargs)

        monkeypatch.setattr(image_vae.torch, "stack", fail_stack)

    def all_reduce(status, op, group):
        assert group is error_group
        assert status.item() == (1 if rank == failing_rank else 0)
        status.fill_(1)

    def fail_p2p(*args, **kwargs):
        pytest.fail("A rank entered P2P gather after a peer ran out of memory")

    monkeypatch.setattr(image_vae.dist, "all_reduce", all_reduce)
    monkeypatch.setattr(image_vae.dist, "P2POp", fail_p2p)
    monkeypatch.setattr(image_vae.dist, "batch_isend_irecv", fail_p2p)
    monkeypatch.setattr(image_vae.dist, "isend", fail_p2p)
    monkeypatch.setattr(image_vae.dist, "irecv", fail_p2p)
    with pytest.raises(torch.OutOfMemoryError, match="MiniMax H3 image VAE tiles failed"):
        image_vae._run_tiles(
            tiles, decode, object(), tile_batch_size=tile_batch_size, error_group=error_group, rank0_only=True
        )
    if oom_stage != "decode":
        assert decode_calls > 0


def test_decode_latent_rank0_only_returns_none_on_non_rank0(monkeypatch):
    torch.manual_seed(0)
    with torch.device("cpu"):
        vae = image_vae.MiniMaxH3ImageVAE(_tiny_vae_config()).eval()
    latent = torch.randn((1, 24, 1, 4, 4), dtype=torch.float32)

    ref_pixels = vae.decode_latent(latent, group=None, rank0_only=False)
    assert ref_pixels is not None

    in_flight: list[torch.Tensor] = []
    monkeypatch.setattr(image_vae.dist, "get_global_rank", lambda group, r: r)
    monkeypatch.setattr(image_vae.dist, "broadcast", lambda tensor, src, group=None: None)
    monkeypatch.setattr(image_vae.dist, "P2POp", _FakeP2POp)
    monkeypatch.setattr(image_vae.dist, "isend", _fail_direct_p2p)
    monkeypatch.setattr(image_vae.dist, "irecv", _fail_direct_p2p)

    def peer_batch(ops):
        assert len(ops) == 1 and ops[0].op is image_vae.dist.isend and ops[0].peer == 0
        in_flight.append(ops[0].tensor.clone())
        return [_CompletedReq()]

    monkeypatch.setattr(image_vae.dist, "batch_isend_irecv", peer_batch)

    # Non-rank0 sends its tiles and skips assembly/postprocess.
    monkeypatch.setattr(image_vae, "_group_world", lambda group: (2, 1))
    orig_assemble = image_vae._assemble_tiles
    monkeypatch.setattr(
        image_vae,
        "_assemble_tiles",
        lambda *args, **kwargs: pytest.fail("Non-rank0 must skip tile assembly under rank0_only=True"),
    )
    out_r1 = vae.decode_latent(latent, group=object(), rank0_only=True)
    assert out_r1 is None
    assert len(in_flight) == 1

    # Rank 0 receives peer tiles and produces bit-identical pixels to single-rank decode.
    monkeypatch.setattr(image_vae, "_assemble_tiles", orig_assemble)
    monkeypatch.setattr(image_vae, "_group_world", lambda group: (2, 0))

    def rank0_batch(ops):
        assert len(ops) == 1 and ops[0].op is image_vae.dist.irecv
        sent = in_flight.pop(0)
        assert ops[0].tensor.shape == sent.shape
        ops[0].tensor.copy_(sent)
        return [_CompletedReq()]

    monkeypatch.setattr(image_vae.dist, "batch_isend_irecv", rank0_batch)
    out_r0 = vae.decode_latent(latent, group=object(), rank0_only=True)
    assert out_r0 is not None
    assert torch.equal(out_r0, ref_pixels)
    assert not in_flight


@pytest.mark.parametrize("decoder_tiling", [True, False])
def test_decode_latent_rank0_only_returns_none_when_fewer_tiles_than_world_or_untiled(monkeypatch, decoder_tiling):
    torch.manual_seed(0)
    with torch.device("cpu"):
        vae = image_vae.MiniMaxH3ImageVAE(_tiny_vae_config()).eval()
    vae.decoder_tiling = decoder_tiling
    # 4x4 latent produces fewer than 8 tiles under _tiny_vae_config() when tiled.
    latent = torch.randn((1, 24, 1, 4, 4), dtype=torch.float32)

    ref_pixels = vae.decode_latent(latent, group=None, rank0_only=False)
    assert ref_pixels is not None

    world = 8 if decoder_tiling else 2
    in_flight: dict[int, list[torch.Tensor]] = {peer: [] for peer in range(1, world)}
    monkeypatch.setattr(image_vae.dist, "get_global_rank", lambda group, r: r)
    monkeypatch.setattr(image_vae.dist, "broadcast", lambda tensor, src, group=None: None)
    monkeypatch.setattr(image_vae.dist, "P2POp", _FakeP2POp)
    monkeypatch.setattr(image_vae.dist, "isend", _fail_direct_p2p)
    monkeypatch.setattr(image_vae.dist, "irecv", _fail_direct_p2p)
    orig_assemble = image_vae._assemble_tiles
    monkeypatch.setattr(
        image_vae,
        "_assemble_tiles",
        lambda *args, **kwargs: pytest.fail("Non-rank0 must skip tile assembly under rank0_only=True"),
    )
    if not decoder_tiling:
        orig_decode_tile = vae._decode_tile
        monkeypatch.setattr(
            vae,
            "_decode_tile",
            lambda *args, **kwargs: pytest.fail("Non-rank0 must skip untiled decode under rank0_only=True"),
        )

    for rank in range(1, world):
        monkeypatch.setattr(image_vae, "_group_world", lambda group, rank=rank: (world, rank))

        def peer_batch(ops, rank=rank):
            assert len(ops) == 1 and ops[0].op is image_vae.dist.isend and ops[0].peer == 0
            in_flight[rank].append(ops[0].tensor.clone())
            return [_CompletedReq()]

        monkeypatch.setattr(image_vae.dist, "batch_isend_irecv", peer_batch)
        assert vae.decode_latent(latent, group=object(), rank0_only=True) is None

    monkeypatch.setattr(image_vae, "_assemble_tiles", orig_assemble)
    if not decoder_tiling:
        monkeypatch.setattr(vae, "_decode_tile", orig_decode_tile)
    monkeypatch.setattr(image_vae, "_group_world", lambda group: (world, 0))

    def rank0_batch(ops):
        reqs = []
        for op in ops:
            assert op.op is image_vae.dist.irecv
            sent = in_flight[op.peer].pop(0)
            assert op.tensor.shape == sent.shape
            op.tensor.copy_(sent)
            reqs.append(_CompletedReq())
        return reqs

    monkeypatch.setattr(image_vae.dist, "batch_isend_irecv", rank0_batch)
    out_r0 = vae.decode_latent(latent, group=object(), rank0_only=True)
    assert out_r0 is not None
    assert torch.equal(out_r0, ref_pixels)
    assert all(not chunks for chunks in in_flight.values())


@pytest.mark.parametrize(
    ("size", "target"),
    [
        ((256, 256), (128, 128)),
        ((340, 192), (160, 90)),
        ((200, 200), (99, 101)),
        ((64, 40), (128, 77)),
        ((256, 64), (7, 64)),
    ],
)
def test_device_lanczos_matches_pillow(size, target):
    import numpy as np
    from PIL import Image

    from vllm_omni.diffusion.models.minimax_h3.image_resize import resize_lanczos_uint8

    array = np.random.default_rng(2).integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    expected = np.asarray(Image.fromarray(array).resize(target, Image.Resampling.LANCZOS))
    got = resize_lanczos_uint8(torch.from_numpy(array.copy()).permute(2, 0, 1)[None], *target)
    assert np.array_equal(got[0].permute(1, 2, 0).numpy(), expected)


def test_post_process_accepts_hwc_uint8():
    post = h3i.get_minimax_h3_image_post_process_func(None)
    chw = h3i.minimax_h3_quantize_image(torch.rand(1, 3, 20, 30))
    hwc = chw.permute(0, 2, 3, 1).contiguous()
    assert (post(hwc, output_type="np") == post(chw, output_type="np")).all()


def test_rope_follows_position_device_when_buffer_is_offloaded():
    # Model CPU offload keeps the DiT's inv_freq on the host until its forward
    # hook runs, but the denoise loop builds the rope table before that forward.
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3Rope

    rope = MiniMaxH3Rope(16)
    rope.inv_freq.copy_(torch.arange(16, dtype=torch.float32))
    positions = torch.zeros(1, 4, 3, device="meta")

    freqs = rope(positions)

    assert freqs.device.type == "meta" and freqs.shape == (4, 96)


def test_retained_cores_reject_sleep_before_loading_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(h3i, "get_local_device", lambda: torch.device("cpu"))
    config = OmniDiffusionConfig(
        model=str(tmp_path),
        enable_sleep_mode=True,
        additional_config={"minimax_h3_retain_resident_cores": True},
    )
    with pytest.raises(ValueError, match="minimax_h3_retain_resident_cores.*sleep"):
        h3i.MiniMaxH3ImagePipeline(od_config=config)


@pytest.mark.parametrize("image", [False, True])
def test_h3_attention_defaults_and_sdpa_override(mocker, image):
    from tests.diffusion.models.minimax_h3.test_minimax_h3_quantization import _FakeLinear
    from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks
    from vllm_omni.platforms.npu.models import minimax_h3_image_kernels as kernels

    mocker.patch.object(blocks, "QKVParallelLinear", _FakeLinear)
    mocker.patch.object(blocks, "RowParallelLinear", _FakeLinear)
    build = mocker.patch.object(blocks, "build_attention")
    build.return_value.attn_backend.get_name.return_value = "SDPA"
    cls = kernels.MiniMaxH3ImageNPUAttention if image else blocks.MiniMaxH3Attention
    arch = MiniMaxH3DiTArchConfig(num_attention_heads=2, attention_head_dim=64, hidden_size=128)
    attention = cls(arch, None, prefix="blocks.0.attn")
    attention.configure_enrc_partitions()
    assert attention.enrc_partitions == 1
    overrides = build.call_args.kwargs["impl_overrides"]
    assert "FASTVIDEO_VSA" in overrides
    assert overrides.get("SDPA") is (kernels._MiniMaxH3ImageNPUSDPA if image else None)


@pytest.mark.parametrize(
    "device,ulysses,triton,settings,reuse,nz",
    [
        ("npu", 1, False, {}, True, True),
        ("310p", 1, False, {}, True, True),
        ("npu", 1, True, {"diffusion_kv_cache_dtype": "fp8"}, False, True),
        ("npu", 1, True, {"diffusion_kv_cache_skip_steps": "0"}, False, True),
        ("npu", 1, True, {"lora_path": "adapter"}, True, False),
        ("npu", 2, True, {"additional_config": {"npu_disable_internal_format": True}}, True, False),
        ("npu", 4, True, {}, True, True),
        ("npu", 8, True, {}, True, True),
        ("npu", 2, False, {"enable_cpu_offload": True}, True, False),
        ("npu", 1, True, {"enable_sleep_mode": True}, True, False),
        ("npu", 1, True, {"quantization_config": {"transformer": {"method": "fp8"}}}, False, False),
        ("cpu", 1, True, {}, False, False),
    ],
)
def test_image_dispatch_is_independent_per_operation(
    tmp_path, mocker, monkeypatch, device, ulysses, triton, settings, reuse, nz
):
    from vllm_omni.platforms.npu.models import minimax_h3_image_kernels as kernels

    release = {"partition": "image", "tasks": ["t2i"], "pdd_fused_heads": "heads"}
    index = {"_class_name": "MiniMaxH3ImagePipeline", "_minimax_h3": release}
    (tmp_path / "model_index.json").write_text(json.dumps(index))
    (tmp_path / "pdd_config.json").write_text(json.dumps(_RELEASE_PDD))
    config = OmniDiffusionConfig(
        model=str(tmp_path),
        dtype=torch.bfloat16,
        parallel_config=DiffusionParallelConfig(ulysses_degree=ulysses, data_parallel_size=1),
        **settings,
    )
    monkeypatch.setattr(h3i, "HAS_TRITON", triton)
    npu = device in ("npu", "310p")
    mocker.patch("vllm_omni.platforms.npu._310p.is_310p", return_value=device == "310p")
    local_device = mocker.Mock(spec=torch.device, type="npu" if npu else device)
    mocker.patch.object(h3i, "get_local_device", return_value=local_device)
    mocker.patch.object(h3i, "_dit_rank_world", return_value=(None, 0, ulysses))
    mocker.patch.object(h3i, "set_torch_threads_for_runtime")
    for name in ("_resolve_model_root", "_resolve_text_encoder_root", "_build_text_encoder_group"):
        mocker.patch.object(h3i.MiniMaxH3ImagePipeline, name, return_value=tmp_path)
    mocker.patch.object(h3i.MiniMaxH3ImagePipeline, "setup_diffusion_pipeline_profiler")
    for name in ("Qwen2TokenizerFast", "Qwen3VLProcessor", "MiniMaxH3Qwen3VLEncoder", "MiniMaxH3ImageVAE"):
        mocker.patch.object(h3i, name)
    dit = mocker.patch.object(h3i, "MiniMaxH3DiTModel")
    dit.return_value.arch.audio_enabled = False
    dit.return_value._diffusers_weights = False
    dit.return_value.independently_managed_offload_paths.return_value = ()
    dit.return_value.adaln_cache.online_checkpoint = False
    vae = h3i.MiniMaxH3ImageVAE.from_pretrained.return_value.to.return_value
    vae.assemble_tiles = image_vae._assemble_tiles
    prepare = mocker.patch.object(kernels, "prepare_image_dit_weights")
    pipe = h3i.MiniMaxH3ImagePipeline(od_config=config)
    pipe.post_load_weights()

    assert pipe._reuse_refined_text is reuse
    expected_attention = kernels.MiniMaxH3ImageNPUAttention if device == "npu" else h3i.MiniMaxH3Attention
    assert dit.call_args.kwargs["attention_cls"] is expected_attention
    assert (pipe.vae.assemble_tiles is not image_vae._assemble_tiles) is (npu and triton)
    assert prepare.called is nz

    if npu and not settings and ulysses == 1:
        dit.return_value._diffusers_weights = True
        assert not h3i.MiniMaxH3ImagePipeline(od_config=config)._reuse_refined_text
        config.additional_config = {"minimax_h3_reuse_refined_text": True}
        with pytest.raises(ValueError, match="native unquantized"):
            h3i.MiniMaxH3ImagePipeline(od_config=config)


def test_offload_plan_streams_encoder_and_keeps_graph_replayed_vae_resident():
    plan = h3i.MiniMaxH3ImagePipeline._offload_plan
    assert plan.encoder_block_attrs == {"text_encoder": ("vision.blocks", "text_model.layers")}
    assert plan.resident_dit_paths == frozenset({"transformer"})
    # The image VAE replays CUDA graphs that capture its weight addresses.
    assert "vae" not in plan.on_demand_component_paths
    assert h3i.MiniMaxH3ImagePipeline._resident_dit_layers_on_device is not None


@pytest.fixture
def tiny_encoder_group(monkeypatch):
    from transformers import Qwen3VLConfig
    from vllm.model_executor import parameter as parameter_module

    from vllm_omni.diffusion.models.minimax_h3 import encoder as encoder_module

    config = Qwen3VLConfig(
        image_token_id=250,
        text_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "vocab_size": 256,
        },
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "depth": 1,
            "num_heads": 4,
            "patch_size": 2,
            "temporal_patch_size": 1,
            "out_hidden_size": 32,
            "num_position_embeddings": 16,
            "spatial_merge_size": 2,
            "deepstack_visual_indexes": [],
        },
    )
    monkeypatch.setattr(Qwen3VLConfig, "from_pretrained", lambda *args, **kwargs: config)

    monkeypatch.setattr(encoder_module, "MINIMAX_H3_QWEN3VL_HIDDEN_DIM", config.text_config.hidden_size)
    monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_world_size", lambda: 1)
    return pipeline_minimax_h3._SingleRankEncoderGroup(rank=0)


@dataclass(frozen=True)
class _EncoderShard:
    rank_in_group: int
    world_size: int


@pytest.mark.parametrize(
    ("config_kwargs", "loader_device", "language_device"),
    [
        pytest.param({}, "meta", "meta", id="inherit-device"),
        pytest.param({}, "cpu", "cpu", id="inherit-cpu"),
        pytest.param({"enable_layerwise_offload": True}, "meta", "cpu", id="legacy-layer"),
        pytest.param({"enable_submodule_offload": True}, "meta", "cpu", id="legacy-submodule"),
        pytest.param({"enable_cpu_offload": True}, "meta", "cpu", id="legacy-module"),
        pytest.param({"enable_distributed_layerwise_offload": True}, "meta", "cpu", id="legacy-distributed-layer"),
        pytest.param({"diffusion_offload_config": {"mode": "layer", "components": ["dit"]}}, "cpu", "meta", id="dit"),
        pytest.param(
            {
                "diffusion_offload_config": {
                    "mode": "layer",
                    "components": ["dit"],
                    "layer_options": {"dit": {"resident_layers": 1}},
                }
            },
            "cpu",
            "meta",
            id="dit-dlo",
        ),
        pytest.param(
            {"diffusion_offload_config": {"mode": "module", "components": ["dit"]}}, "cpu", "meta", id="module-dit"
        ),
        pytest.param(
            {"diffusion_offload_config": {"mode": "layer", "components": ["text_encoder"]}}, "meta", "cpu", id="text"
        ),
        pytest.param(
            {"diffusion_offload_config": {"mode": "layer", "components": ["dit", "text_encoder"]}},
            "meta",
            "cpu",
            id="both",
        ),
        pytest.param(
            {"diffusion_offload_config": {"mode": "module", "components": ["text_encoder"]}},
            "meta",
            "cpu",
            id="module-text",
        ),
    ],
)
@pytest.mark.parametrize(("rank", "tp_size"), [(0, 1), (1, 2), (1, 1)], ids=["single", "shard", "outside"])
def test_language_tower_initialization(
    tmp_path, monkeypatch, tiny_encoder_group, config_kwargs, loader_device, language_device, rank, tp_size
):
    index = {
        "_class_name": "MiniMaxH3ImagePipeline",
        "_minimax_h3": {"partition": "image", "tasks": ["t2i", "edit"], "pdd_fused_heads": "heads.safetensors"},
    }
    (tmp_path / "model_index.json").write_text(json.dumps(index))
    (tmp_path / "pdd_config.json").write_text(json.dumps(_RELEASE_PDD))
    parallel = DiffusionParallelConfig(ulysses_degree=2, text_encoder_tp_size=tp_size)
    config = OmniDiffusionConfig(model=str(tmp_path), parallel_config=parallel, **config_kwargs)
    transformer = torch.nn.Module()
    transformer.arch = MiniMaxH3DiTArchConfig(audio_enabled=False)
    transformer._diffusers_weights = False
    transformer.adaln_cache = MiniMaxH3RuntimeAdalnCache()
    transformer.independently_managed_offload_paths = lambda: ()
    monkeypatch.setattr(h3i, "MiniMaxH3DiTModel", lambda od_config, quant_config, attention_cls: transformer)
    monkeypatch.setattr(h3i.Qwen2TokenizerFast, "from_pretrained", lambda *args, **kwargs: None)
    monkeypatch.setattr(h3i.Qwen3VLProcessor, "from_pretrained", lambda *args, **kwargs: None)
    monkeypatch.setattr(h3i.MiniMaxH3ImageVAE, "from_pretrained", lambda *args, **kwargs: torch.nn.Module())
    monkeypatch.setattr(h3i, "get_local_device", lambda: torch.device("meta"))
    monkeypatch.setattr(h3i, "_dit_rank_world", lambda: (None, rank, 2))
    monkeypatch.setattr(
        pipeline_minimax_h3,
        "init_world_group",
        lambda *, ranks, **kwargs: _EncoderShard(ranks.index(rank), len(ranks)),
    )

    with torch.device(loader_device):
        pipeline = h3i.MiniMaxH3ImagePipeline(od_config=config)

    encoder = pipeline.text_encoder
    assert encoder.device_target.type == "meta"
    assert encoder.encoder_group.rank_in_group == (rank if rank < tp_size else -1)
    assert any(source.prefix == "text_encoder." for source in pipeline.weights_sources) == (rank < tp_size)
    if rank >= tp_size:
        assert not encoder.is_loaded
        assert not list(encoder.parameters())
        return
    assert encoder.text_model.embed_tokens.weight.shape[0] == 256 // tp_size
    assert {weight.device.type for weight in encoder.text_model.parameters()} == {language_device}
    assert {weight.device.type for weight in encoder.vision.parameters()} == {loader_device}
    inv_freq = encoder.vision.rotary_pos_emb._inv_freq
    assert inv_freq.dtype == torch.float32
    assert inv_freq.device.type == "cpu"
    torch.testing.assert_close(inv_freq, torch.tensor([1.0, 0.01]), rtol=0, atol=0)


def test_resident_language_linears_are_processed_in_place(tiny_encoder_group, monkeypatch):
    from vllm.config import LoadConfig
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod

    target = torch.device("meta")
    encoder = h3i.MiniMaxH3Qwen3VLEncoder(
        "unused", device=target, load_model=True, encoder_group=tiny_encoder_group, text_model_init_device=target
    )
    linears = [module for module in encoder.text_model.modules() if isinstance(module, LinearBase)]
    assert linears
    processed = []
    process = UnquantizedLinearMethod.process_weights_after_loading

    def record_device(method, layer):
        processed.append((layer, layer.weight.device))
        return process(method, layer)

    monkeypatch.setattr(UnquantizedLinearMethod, "process_weights_after_loading", record_device)

    loader = h3i.DiffusersPipelineLoader(LoadConfig(), od_config=OmniDiffusionConfig())
    loader._process_weights_after_loading(encoder, torch.device("cpu"))
    assert processed == [(layer, target) for layer in linears]
    assert all(layer.weight.device == target for layer in linears)


def test_language_tower_init_scope_preserves_cpu_reference_encoding(tiny_encoder_group):
    from vllm.config import LoadConfig

    cpu = torch.device("cpu")
    inherited = h3i.MiniMaxH3Qwen3VLEncoder(
        "unused", device=cpu, load_model=True, encoder_group=tiny_encoder_group
    ).eval()
    explicit = h3i.MiniMaxH3Qwen3VLEncoder(
        "unused", device=cpu, load_model=True, encoder_group=tiny_encoder_group, text_model_init_device=cpu
    ).eval()
    generator = torch.Generator().manual_seed(17)
    with torch.no_grad():
        for weight in inherited.parameters():
            weight.copy_(torch.rand(weight.shape, generator=generator) * 0.1)
    explicit.load_state_dict(inherited.state_dict())
    loader = h3i.DiffusersPipelineLoader(LoadConfig(), od_config=OmniDiffusionConfig())
    loader._process_weights_after_loading(inherited, cpu)
    loader._process_weights_after_loading(explicit, cpu)
    ids = torch.tensor([10, 250, 11])
    image = torch.arange(48, dtype=torch.float32).reshape(4, 12) / 48
    image_grid = torch.tensor([[1, 2, 2]])
    expected = inherited.encode_ids(ids, pixel_values=image, image_grid_thw=image_grid)
    actual = explicit.encode_ids(ids, pixel_values=image, image_grid_thw=image_grid)
    assert torch.isfinite(expected).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("config_kwargs", "expected_device"),
    [
        ({}, None),
        pytest.param({"enable_layerwise_offload": True}, "cpu", id="legacy-layer"),
        pytest.param({"enable_cpu_offload": True}, "cpu", id="legacy-module"),
        pytest.param({"enable_distributed_layerwise_offload": True}, "cpu", id="legacy-distributed-layer"),
        ({"diffusion_offload_config": {"mode": "layer", "components": ["dit"]}}, "meta"),
        ({"diffusion_offload_config": {"mode": "layer", "components": ["text_encoder"]}}, "cpu"),
        ({"diffusion_offload_config": {"mode": "layer", "components": ["dit", "text_encoder"]}}, "cpu"),
        ({"diffusion_offload_config": {"mode": "module", "components": ["text_encoder"]}}, "cpu"),
    ],
)
def test_encoder_initialization_respects_component_offload(monkeypatch, tmp_path, config_kwargs, expected_device):
    from vllm_omni.diffusion.models.minimax_h3.adaln_cache import MiniMaxH3RuntimeAdalnCache

    index = {
        "_class_name": "MiniMaxH3ImagePipeline",
        "_minimax_h3": {"partition": "image", "tasks": ["t2i", "edit"], "pdd_fused_heads": "heads.safetensors"},
    }
    (tmp_path / "model_index.json").write_text(json.dumps(index))
    (tmp_path / "pdd_config.json").write_text(json.dumps(_RELEASE_PDD))
    config = OmniDiffusionConfig(model=str(tmp_path), **config_kwargs)
    transformer = torch.nn.Module()
    transformer.arch = MiniMaxH3DiTArchConfig(audio_enabled=False)
    transformer._diffusers_weights = False
    transformer.independently_managed_offload_paths = lambda: ()
    transformer.adaln_cache = MiniMaxH3RuntimeAdalnCache()
    monkeypatch.setattr(h3i, "MiniMaxH3DiTModel", lambda od_config, quant_config, attention_cls: transformer)
    monkeypatch.setattr(h3i.Qwen2TokenizerFast, "from_pretrained", lambda path, subfolder, local_files_only: None)
    monkeypatch.setattr(h3i.Qwen3VLProcessor, "from_pretrained", lambda path, subfolder, local_files_only: None)
    monkeypatch.setattr(h3i, "get_local_device", lambda: torch.device("meta"))
    monkeypatch.setattr(h3i, "_dit_rank_world", lambda: (None, 0, 1))
    monkeypatch.setattr(h3i.MiniMaxH3ImagePipeline, "_build_text_encoder_group", lambda self, size: None)
    monkeypatch.setattr(
        h3i.MiniMaxH3ImagePipeline, "_resolve_text_encoder_root", staticmethod(lambda index, root: str(root))
    )
    text_init_devices: list[torch.device | None] = []
    target_devices: list[torch.device] = []

    class EncoderConstructionReachedError(Exception):
        pass

    def record_encoder_placement(model_path, *, device, load_model, encoder_group, text_model_init_device=None):
        assert load_model
        text_init_devices.append(text_model_init_device)
        target_devices.append(device)
        raise EncoderConstructionReachedError

    monkeypatch.setattr(h3i, "MiniMaxH3Qwen3VLEncoder", record_encoder_placement)
    with torch.device("meta"), pytest.raises(EncoderConstructionReachedError):
        h3i.MiniMaxH3ImagePipeline(od_config=config)

    assert text_init_devices == [torch.device(expected_device) if expected_device is not None else None]
    assert target_devices == [torch.device("meta")]


@pytest.mark.parametrize("text_init_device", [None, torch.device("cpu")])
def test_text_init_device_only_changes_text_tower_placement(monkeypatch, text_init_device):
    from transformers import Qwen3VLConfig
    from vllm.model_executor import parameter as parameter_module

    from vllm_omni.diffusion.models.minimax_h3 import encoder as encoder_module
    from vllm_omni.diffusion.models.minimax_h3.encoder import MiniMaxH3Qwen3VLEncoder

    config = Qwen3VLConfig(
        text_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "vocab_size": 256,
        },
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "depth": 1,
            "num_heads": 4,
            "patch_size": 2,
            "temporal_patch_size": 1,
            "out_hidden_size": 32,
            "num_position_embeddings": 16,
            "spatial_merge_size": 2,
            "deepstack_visual_indexes": [],
        },
    )
    monkeypatch.setattr(Qwen3VLConfig, "from_pretrained", lambda *args, **kwargs: config)
    monkeypatch.setattr(encoder_module, "_tp_range", lambda group: (0, 1))
    monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_world_size", lambda: 1)
    with torch.device("meta"):
        encoder = MiniMaxH3Qwen3VLEncoder(
            "unused", device=torch.device("meta"), load_model=True, text_model_init_device=text_init_device
        )

    expected_text_device = "cpu" if text_init_device is not None else "meta"
    assert encoder.text_model.embed_tokens.weight.device.type == expected_text_device
    assert next(encoder.vision.parameters()).device.type == "meta"


@pytest.mark.parametrize(
    ("size", "ok"), [((1024, 8192), True), ((8192, 1024), True), ((32, 16384), False), ((9000, 1000), False)]
)
def test_reference_aspect_ratio_is_bounded(size, ok):
    # Short edges are resized to 1024px, so an unbounded aspect ratio turns a tiny
    # 32x16384 upload into a 1024x524288 Qwen/VAE input.
    from PIL import Image

    image = Image.new("RGB", size, (128, 64, 32))
    if ok:
        assert h3i._load_reference(image).size == size
    else:
        with pytest.raises(OmniClientError, match="aspect ratio"):
            h3i._load_reference(image)


def test_reference_loading_reads_path_upright_once(tmp_path):
    from PIL import Image

    path = tmp_path / "ref.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees clockwise on display
    Image.new("RGB", (64, 48), (10, 20, 30)).save(path, exif=exif)
    image = h3i._load_reference(str(path))
    assert image.size == (48, 64) and image.mode == "RGB"
    assert image.getexif().get(0x0112) in (None, 1)


class _RecordingEncoder:
    def __init__(self):
        self.calls: list[str] = []

    def load_to_device(self):
        self.calls.append("load")

    def offload_to_cpu(self):
        self.calls.append("offload")

    def encode_ids(self, ids, **vision):
        self.calls.append("encode")
        return torch.zeros(ids.shape[0], 4, dtype=torch.bfloat16)


@pytest.mark.parametrize("offloaded", [True, False])
def test_offloaded_text_encoder_is_released_after_the_encode(monkeypatch, offloaded):
    pipe = h3i.MiniMaxH3ImagePipeline.__new__(h3i.MiniMaxH3ImagePipeline)
    torch.nn.Module.__init__(pipe)
    pipe.text_encoder = _RecordingEncoder()
    pipe.tokenizer = None
    pipe._dit_rank = 0
    pipe.text_encoder_tp_size = 1
    pipe.device = torch.device("cpu")
    monkeypatch.setattr(
        h3i, "minimax_h3_image_presentation", lambda *a, **k: (torch.zeros(5, dtype=torch.long), torch.zeros(5), 3)
    )
    monkeypatch.setattr(h3i, "_broadcast_tensor", lambda tensor, **k: tensor)
    monkeypatch.setattr(h3i.MiniMaxH3ImagePipeline, "_uses_manual_component_offload", lambda self, c: offloaded)

    hidden, _ = pipe._encode_text("a prompt", [])

    assert hidden.shape == (3, 4)
    assert pipe.text_encoder.calls == (["load", "encode", "offload"] if offloaded else ["load", "encode"])


class _HookableRecordingEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.calls: list[str] = []

    def load_to_device(self):
        self.calls.append("load")

    def offload_to_cpu(self):
        self.calls.append("offload")

    def encode_ids(self, ids, **vision):
        self.calls.append("encode")
        return torch.zeros(ids.shape[0], 4, dtype=torch.bfloat16)

    def forward(self, ids, **vision):
        self.calls.append("forward")
        return self.encode_ids(ids, **vision)


def test_encode_text_triggers_sequential_offload_hook(monkeypatch):
    from vllm_omni.diffusion.offloader import (
        OffloadConfig,
        OffloadStrategy,
        has_sequential_offload_hook,
        sequential_backend,
    )
    from vllm_omni.diffusion.offloader.sequential_backend import (
        ModelLevelOffloadBackend,
        SequentialOffloadHook,
    )

    pipe = h3i.MiniMaxH3ImagePipeline.__new__(h3i.MiniMaxH3ImagePipeline)
    torch.nn.Module.__init__(pipe)
    pipe.transformer = torch.nn.Linear(2, 2)
    pipe.text_encoder = _HookableRecordingEncoder()
    pipe.tokenizer = None
    pipe._dit_rank = 0
    pipe.text_encoder_tp_size = 1
    pipe.device = torch.device("cpu")
    monkeypatch.setattr(
        h3i, "minimax_h3_image_presentation", lambda *a, **k: (torch.zeros(5, dtype=torch.long), torch.zeros(5), 3)
    )
    monkeypatch.setattr(h3i, "_broadcast_tensor", lambda tensor, **k: tensor)
    monkeypatch.setattr(h3i.MiniMaxH3ImagePipeline, "_uses_manual_component_offload", lambda self, c: False)
    monkeypatch.setattr(sequential_backend.current_omni_platform, "synchronize", lambda: None)
    monkeypatch.setattr(sequential_backend.current_omni_platform, "get_free_memory", lambda: 0)

    backend = ModelLevelOffloadBackend(
        config=OffloadConfig(strategy=OffloadStrategy.MODEL_LEVEL, pin_cpu_memory=False),
        device=torch.device("cpu"),
    )
    backend.enable(pipe)
    assert getattr(pipe, "_model_cpu_offload_modules", None) is None
    assert has_sequential_offload_hook(pipe.text_encoder)

    events = pipe.text_encoder.calls
    orig_to_cpu = SequentialOffloadHook._to_cpu
    orig_to_gpu = SequentialOffloadHook._to_gpu

    def _module_name(module: torch.nn.Module) -> str:
        if module is pipe.transformer:
            return "transformer"
        if module is pipe.text_encoder:
            return "text_encoder"
        return type(module).__name__

    def _recording_to_cpu(self, module: torch.nn.Module) -> None:
        events.append(f"evict:{_module_name(module)}")
        orig_to_cpu(self, module)

    def _recording_to_gpu(self, module: torch.nn.Module) -> None:
        events.append(f"load_to_device:{_module_name(module)}")
        orig_to_gpu(self, module)

    monkeypatch.setattr(SequentialOffloadHook, "_to_cpu", _recording_to_cpu)
    monkeypatch.setattr(SequentialOffloadHook, "_to_gpu", _recording_to_gpu)

    hidden, _ = pipe._encode_text("a prompt", [])
    assert hidden.shape == (3, 4)
    assert events == ["evict:transformer", "load_to_device:text_encoder", "forward", "encode"]

    backend.disable()
    assert not has_sequential_offload_hook(pipe.text_encoder)
    events.clear()
    hidden, _ = pipe._encode_text("a prompt", [])
    assert hidden.shape == (3, 4)
    assert events == ["load", "encode"]


@pytest.mark.parametrize("rank,encoder_tp", [(0, 4), (1, 4), (3, 2)])
def test_ascend_encoder_still_uses_rank_zero_broadcast(monkeypatch, mocker, rank, encoder_tp):
    pipe = h3i.MiniMaxH3ImagePipeline.__new__(h3i.MiniMaxH3ImagePipeline)
    torch.nn.Module.__init__(pipe)
    pipe.od_config = OmniDiffusionConfig()
    pipe._dit_rank = rank
    pipe.text_encoder_tp_size = encoder_tp
    pipe.device = mocker.Mock(spec=torch.device, type="npu")
    pipe.text_encoder = _RecordingEncoder()
    encode = mocker.spy(pipe.text_encoder, "encode_ids")
    monkeypatch.setattr(h3i.MiniMaxH3ImagePipeline, "_uses_manual_component_offload", lambda self, c: False)
    shared = torch.ones(3, 4, dtype=torch.bfloat16)
    broadcast = mocker.patch.object(h3i, "_broadcast_tensor", return_value=shared)
    ids = torch.zeros(5, dtype=torch.long)
    hidden, tags = pipe._encode_text("prompt", [], prepared=(ids, ids, 3, {}))

    assert hidden is shared and tags is ids
    broadcast.assert_called_once()
    if rank < encoder_tp:
        encode.assert_called_once_with(ids, return_on_device=True)
        assert broadcast.call_args.args[0].shape == (3, 4)
    else:
        encode.assert_not_called()
        assert broadcast.call_args.args[0] is None


def test_reference_limit_matches_model_metadata():
    from vllm_omni.diffusion.model_metadata import get_diffusion_model_metadata

    assert h3i.MINIMAX_H3_IMAGE_MAX_REFERENCES == 16
    metadata = get_diffusion_model_metadata("MiniMaxH3ImagePipeline")
    assert metadata.max_multimodal_image_inputs == h3i.MINIMAX_H3_IMAGE_MAX_REFERENCES


@pytest.mark.parametrize("count", [1, 16, 17])
def test_request_reference_limit_and_order(count):
    from PIL import Image

    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    pipe = h3i.MiniMaxH3ImagePipeline.__new__(h3i.MiniMaxH3ImagePipeline)
    torch.nn.Module.__init__(pipe)
    pipe.num_steps = 6
    pipe.supported_tasks = {"t2i", "edit"}
    pipe.min_generation_area = 2048 * 2048
    images = [Image.new("RGB", (32, 32), (i, 0, 0)) for i in range(count)]
    request = DiffusionRequestBatch(
        requests=[
            OmniDiffusionRequest(
                prompt={"prompt": "Combine the reference images.", "multi_modal_data": {"image": images}},
                sampling_params=OmniDiffusionSamplingParams(seed=42, generator_device="cpu"),
                request_id="reference-limit",
            )
        ]
    )
    if count > 16:
        with pytest.raises(OmniClientError, match="at most 16"):
            pipe._parse_request(request)
    else:
        parsed = pipe._parse_request(request)
        assert len(parsed["references"]) == count
        assert [image.getpixel((0, 0))[0] for image in parsed["references"]] == list(range(count))
        assert parsed["steps"] == 6
        assert parsed["canvas"] == (2048, 2048)


@pytest.mark.parametrize("ascend", [False, True])
def test_editing_refined_text_reuse_at_request_boundary(monkeypatch, ascend):
    import contextlib
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer as h3
    from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch

    class _LinearStub(torch.nn.Module):
        def __init__(self, out_dim: int):
            super().__init__()
            self.out_dim = out_dim

        def forward(self, x):
            y = x[..., : self.out_dim].to(torch.bfloat16)
            if y.shape[-1] < self.out_dim:
                y = torch.nn.functional.pad(y, (0, self.out_dim - y.shape[-1]))
            return y, None

    class _CountingRefiner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, x, **kwargs):
            self.calls += 1
            return x + x.mean(dim=0, keepdim=True) + x.square() / 64

    class _MiniTransformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedder = object.__new__(h3.MiniMaxH3DiTModel)
            torch.nn.Module.__init__(self.embedder)
            self.embedder.hidden_size = 4
            self.embedder.video_patch_proj = _LinearStub(4)
            self.embedder.audio_patch_proj = None
            self.embedder.condition_proj = _LinearStub(4)
            self.embedder.token_refiner = _CountingRefiner()
            self.embedder.time_embedder = torch.nn.Identity()
            self.seen_refined_text: list[Any] = []

        def forward(self, *, pdd_step, refined_text=None, adaln_step=None, **kwargs):
            self.seen_refined_text.append(refined_text)
            img_pos = kwargs["img_pos_info"]["position_ids"]
            audio_pos = kwargs["audio_pos_info"]["position_ids"]
            text_pos = kwargs["text_pos_info"]["position_ids"]
            refiner_packed = kwargs["refiner_packed_seq_params"]
            seq_len = kwargs["x"].shape[1]
            embeddings, _ = self.embedder._embed(
                x=kwargs["x"],
                audio_x=kwargs["audio_x"],
                text_embeddings_selected=kwargs["prompt_embeds"],
                unique_timesteps=kwargs["unique_timesteps"],
                img_pos=img_pos,
                audio_pos=audio_pos,
                text_pos=text_pos,
                refiner_cu_seqlens=refiner_packed["cu_seqlens_q"],
                refiner_max_seqlen=refiner_packed["max_seqlen_q"],
                seq_len=seq_len,
                device=kwargs["x"].device,
                local_span=(0, seq_len),
                refined_text=refined_text,
            )
            text_summary = embeddings.index_select(0, text_pos).float().mean(dim=0, keepdim=True)
            img_embed = embeddings.index_select(0, img_pos).float()
            row_signal = (img_embed + text_summary + 0.1 * (pdd_step + 1)).mean(dim=-1, keepdim=True)
            velocity = row_signal.expand(img_pos.numel(), h3i._LATENT_CHANNELS * 4).to(torch.bfloat16)
            return velocity, None

    pipe = h3i.MiniMaxH3ImagePipeline.__new__(h3i.MiniMaxH3ImagePipeline)
    torch.nn.Module.__init__(pipe)
    pipe.transformer = _MiniTransformer()
    pipe.num_steps = 3
    pipe.pdd_sigmas = (1.0, 0.7, 0.3, 0.0)
    pipe.supported_tasks = {"t2i", "edit"}
    pipe.min_generation_area = 32 * 32
    pipe.device = torch.device("cpu")
    pipe.od_config = OmniDiffusionConfig()
    pipe._prefill_adaln = False
    pipe._online_adaln = False
    pipe._reuse_refined_text = False
    pipe._resident_dit_layers_on_device = contextlib.nullcontext
    pipe._encode_references = lambda refs, grids, gen: [
        torch.full((h * w // 4, h3i._LATENT_CHANNELS * 4), 0.25, dtype=torch.float32) for h, w in grids
    ]

    if ascend:
        # Exercise NPU edit dispatch but keep the tiny denoiser on CPU.
        pipe.device = SimpleNamespace(type="npu")

        @contextlib.contextmanager
        def _cpu_denoise():
            with monkeypatch.context() as patch:
                patch.setattr(pipe, "device", torch.device("cpu"))
                yield

        pipe._resident_dit_layers_on_device = _cpu_denoise

    prepared_inputs = (torch.zeros(4), torch.ones(4), 4, dict[str, torch.Tensor]())
    pipe._prepare_text_inputs = lambda prompt, references: prepared_inputs

    def _encode_text(prompt, references, *, prepared=None):
        assert prepared is (prepared_inputs if ascend else None)
        base = float(len(prompt)) * 0.25
        hidden = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4) * 0.05 + base
        return hidden, torch.ones(4, dtype=torch.long)

    pipe._encode_text = _encode_text
    pipe.eval()

    ref_img = Image.new("RGB", (64, 64), (10, 20, 30))

    def _make_edit_req(prompt: str, req_id: str) -> DiffusionRequestBatch:
        return DiffusionRequestBatch(
            requests=[
                OmniDiffusionRequest(
                    prompt={"prompt": prompt, "multi_modal_data": {"image": [ref_img]}},
                    sampling_params=OmniDiffusionSamplingParams(
                        width=64,
                        height=64,
                        num_inference_steps=3,
                        seed=42,
                        generator_device="cpu",
                        output_type="latent",
                    ),
                    request_id=req_id,
                )
            ]
        )

    def _run(req: DiffusionRequestBatch, *, reuse: bool):
        pipe._reuse_refined_text = reuse
        pipe.transformer.embedder.token_refiner.calls = 0
        pipe.transformer.seen_refined_text.clear()
        out = pipe.forward(req)
        return out.output, pipe.transformer.embedder.token_refiner.calls, list(pipe.transformer.seen_refined_text)

    monkeypatch.setattr(h3i, "is_forward_context_available", lambda: False)
    req1 = _make_edit_req("turn the bike red", "edit-1")
    out_off, calls_off, slots_off = _run(req1, reuse=False)
    executor = vars(pipe).get("_text_executor")
    assert (executor is not None) is ascend
    out_on, calls_on, slots_on = _run(req1, reuse=True)
    assert calls_off == 3 and all(slot is None for slot in slots_off)
    assert calls_on == 1 and slots_on[0] is not None and all(slot is slots_on[0] for slot in slots_on)
    assert torch.equal(out_on, out_off)

    # Either attention schedule disables reuse so token_refiner runs on every step.
    monkeypatch.setattr(h3i, "is_forward_context_available", lambda: True)
    for ctx in (
        SimpleNamespace(attention_schedule={0: "sparse"}, attention_sigma_schedule=None),
        SimpleNamespace(attention_schedule=None, attention_sigma_schedule=[(0.5, "sparse")]),
    ):
        monkeypatch.setattr(h3i, "get_forward_context", lambda ctx=ctx: ctx)
        out_sched, calls_sched, slots_sched = _run(req1, reuse=True)
        assert calls_sched == 3 and all(slot is None for slot in slots_sched)
        assert torch.equal(out_sched, out_off)

    # A second editing request allocates a fresh cache and never reuses request 1's refined text.
    monkeypatch.setattr(h3i, "is_forward_context_available", lambda: False)
    req2 = _make_edit_req("make the sky green at night", "edit-2")
    out2_off, calls2_off, _ = _run(req2, reuse=False)
    out2_on, calls2_on, slots2_on = _run(req2, reuse=True)
    assert calls2_off == 3 and calls2_on == 1
    assert slots2_on[0] is not None and slots2_on[0] is not slots_on[0]
    assert torch.equal(out2_on, out2_off)
    assert not torch.equal(out2_on, out_on)

    assert vars(pipe).get("_text_executor") is executor


def _make_stub_denoise_pipeline(transformer: Any) -> h3i.MiniMaxH3ImagePipeline:
    from contextlib import nullcontext
    from types import SimpleNamespace

    pipe = h3i.MiniMaxH3ImagePipeline.__new__(h3i.MiniMaxH3ImagePipeline)
    torch.nn.Module.__init__(pipe)
    pipe.device = torch.device("cpu")
    pipe.transformer = transformer
    pipe.pdd_sigmas = h3i.minimax_h3_image_pdd_grid(_RELEASE_PDD)
    pipe._prefill_adaln = False
    pipe._online_adaln = False
    pipe._reuse_refined_text = False
    pipe.od_config = OmniDiffusionConfig()
    pipe.progress_bar = lambda total: nullcontext(SimpleNamespace(update=lambda *a, **k: None))
    return pipe


def test_denoise_publishes_and_clears_forward_context_progress():
    from vllm_omni.diffusion.forward_context import get_forward_context, set_forward_context

    seen: list[tuple[int | None, int | None, float | None, float | None]] = []

    class _RecordingDiT:
        def prepare_rope_table(self, *args: Any, **kwargs: Any) -> None:
            return None

        def __call__(self, **kwargs: Any) -> tuple[torch.Tensor, None]:
            ctx = get_forward_context()
            seen.append((ctx.denoise_step_idx, ctx.total_denoise_steps, ctx.denoise_sigma, ctx.denoise_timestep))
            return torch.zeros((4, 96)), None

    pipe = _make_stub_denoise_pipeline(_RecordingDiT())
    expected_sigmas = h3i.minimax_h3_image_run_sigmas(pipe.pdd_sigmas)

    with set_forward_context(vllm_config=None, omni_diffusion_config=pipe.od_config):
        pipe._denoise(
            hidden=torch.zeros((2, 5120)),
            text_tags=torch.zeros((2,), dtype=torch.long),
            grids=[],
            anchors=torch.zeros((0, 96)),
            target_noise=torch.zeros((4, 96)),
            latent_h=4,
            latent_w=4,
            num_steps=6,
        )
        ctx = get_forward_context()
        after = (ctx.denoise_step_idx, ctx.total_denoise_steps, ctx.denoise_sigma, ctx.denoise_timestep)

    assert len(seen) == 6
    for step, (step_idx, total_steps, sigma, timestep) in enumerate(seen):
        assert step_idx == step
        assert total_steps == 6
        assert sigma is None
        assert timestep == pytest.approx(expected_sigmas[step])
    assert after == (None, None, None, None)


def test_denoise_clears_forward_context_progress_on_error():
    from vllm_omni.diffusion.forward_context import get_forward_context, set_forward_context

    class _FailingDiT:
        def prepare_rope_table(self, *args: Any, **kwargs: Any) -> None:
            return None

        def __call__(self, *, pdd_step: int, **kwargs: Any) -> tuple[torch.Tensor, None]:
            if pdd_step == 2:
                raise RuntimeError("boom")
            return torch.zeros((4, 96)), None

    pipe = _make_stub_denoise_pipeline(_FailingDiT())

    with set_forward_context(vllm_config=None, omni_diffusion_config=pipe.od_config):
        with pytest.raises(RuntimeError, match="boom"):
            pipe._denoise(
                hidden=torch.zeros((2, 5120)),
                text_tags=torch.zeros((2,), dtype=torch.long),
                grids=[],
                anchors=torch.zeros((0, 96)),
                target_noise=torch.zeros((4, 96)),
                latent_h=4,
                latent_w=4,
                num_steps=6,
            )
        ctx = get_forward_context()
        assert (ctx.denoise_step_idx, ctx.total_denoise_steps, ctx.denoise_sigma, ctx.denoise_timestep) == (
            None,
            None,
            None,
            None,
        )
