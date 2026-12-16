# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU coverage for paired MiniMax-H3 temporal decode and the spatial tile order."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from vllm_omni.diffusion.models.minimax_h3.chunked_decode import _decode_pair
from vllm_omni.diffusion.models.minimax_h3.temporal_chunks import decode_temporal_chunks
from vllm_omni.diffusion.models.minimax_h3.vae import MiniMaxH3VideoVAE

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _adapter(tiles=28):
    vae = object.__new__(MiniMaxH3VideoVAE)
    vae.parallel_size = 8
    vae.pair_decode_tiles = True
    vae.model = SimpleNamespace(
        parallel_tiling=True,
        decoder_tiling=True,
        stack_tiling=False,
        _run_tile_tasks=lambda: None,
        vae_ratio=1,
        split_tiles=lambda extent, decode: (list(range(extent)), [1] * extent, []),
    )
    return vae, torch.empty(1, 1, 8, 1, tiles)


@pytest.mark.parametrize("tiles, expected", [(4, False), (8, False), (12, True), (27, False), (28, True), (32, False)])
def test_only_pair_grids_with_an_equal_combined_share(tiles, expected):
    vae, latent = _adapter(tiles)
    assert vae.can_pair_decode_tiles(latent) is expected


def test_pairing_respects_the_decoder_contract():
    vae, latent = _adapter()
    assert not vae.can_pair_decode_tiles(latent.expand(2, -1, -1, -1, -1))
    for obj, name, value in (
        (vae, "pair_decode_tiles", False),
        (vae, "stack_decode_tiles", False),
        (vae, "max_stacked_decode_tiles", 3),
        (vae.model, "decoder_tiling", False),
        (vae.model, "parallel_tiling", False),
        (vae.model, "isolated_last_frame", True),
        (vae.model, "_run_tile_tasks", None),
    ):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(obj, name, value, raising=False)
            assert not vae.can_pair_decode_tiles(latent)
    vae.model.split_tiles = lambda size, decode: ([0], [1], []) if size == 1 else (list(range(28)), [2] * 28, [])
    assert not vae.can_pair_decode_tiles(latent)


@pytest.mark.parametrize("fail", [False, True])
def test_pair_gathers_in_clip_order_and_restores_the_checkpoint(monkeypatch, fail):
    group = object()
    clips = torch.arange(56).reshape(2, 1, 1, 1, 28)
    expected = clips * 3
    sent = []
    model = _adapter()[0].model
    original = model._run_tile_tasks

    def gather(output, local, *, group):
        if fail:
            raise RuntimeError("gather failed")
        sent.append(local)
        output.copy_(expected.reshape_as(output))

    def decode(inputs):
        assert not model.parallel_tiling
        tiles = inputs.split(1, dim=-1)
        results = model._run_tile_tasks(tiles, list(range(28)), forward, True)
        return torch.cat(results, dim=-1)

    def forward(batch):
        sizes.append(len(batch))
        return batch * 3

    model._adaptive_decode = decode
    monkeypatch.setattr(dist, "get_world_size", lambda group: 8)
    monkeypatch.setattr(dist, "get_rank", lambda group: len(sent))
    monkeypatch.setattr(dist, "all_gather_into_tensor", gather)
    for _ in range(8):
        sizes: list[int] = []
        if fail:
            with pytest.raises(RuntimeError, match="gather failed"):
                _decode_pair(model, group, clips)
        else:
            assert torch.equal(_decode_pair(model, group, clips), expected)
        assert sizes == [4, 3]
        assert model.parallel_tiling is True
        assert model._run_tile_tasks is original
    if not fail:
        assert torch.equal(torch.cat(sent).reshape_as(expected), expected)


@pytest.mark.parametrize("length", [3, 8, 13, 17])
def test_paired_temporal_decode_preserves_overlap_tail_and_padding(length):
    calls = []

    def decode(z):
        calls.append(len(z))
        return z.repeat_interleave(4, dim=2)

    model = SimpleNamespace(
        use_3d_conv=True,
        token_drop=3,
        tokens_chunk_size=5,
        token_overlap=2,
        vae_ratio_t=4,
        frame_pre_padding=3,
        frame_overlap=5,
        isolated_first_frame=False,
        isolated_last_frame=False,
        _decode_temporal_output_frame_plan=lambda z, head, tail, n, pad: (0, 0, n * 17 + 5 - pad * 4),
        _adaptive_decode=decode,
        blend=lambda old, new, n, dim: torch.cat((old + new[:, :, :n], new[:, :, n:]), dim=dim),
    )
    latent = torch.arange(length).reshape(1, 1, -1, 1, 1)
    reference: list[torch.Tensor] = []
    decode_temporal_chunks(model, latent, reference.append)
    count = len(calls)
    calls.clear()
    actual: list[torch.Tensor] = []
    decode_temporal_chunks(model, latent, actual.append, decode_pair=decode)
    assert calls == [2] * (count // 2) + [1] * (count % 2)
    assert len(actual) == len(reference)
    for frames, baseline in zip(actual, reference):
        assert torch.equal(frames, baseline)
