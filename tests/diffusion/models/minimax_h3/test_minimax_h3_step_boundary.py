# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU regressions for the MiniMax-H3 denoise step boundary.

The step boundary used to read back several finiteness reductions and copy two
scalar sigmas to the device per step, and it projected the audio head over every
video row. These tests pin the arithmetic and the row selection that the
replacement relies on, without a GPU.
"""

import pytest
import torch

from vllm_omni.diffusion import sampler as sampler_mod
from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks
from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer as h3

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _Linear(torch.nn.Linear):
    def __init__(self, in_features, out_features, *, params_dtype, bias=True, **kwargs):
        super().__init__(in_features, out_features, bias=bias, dtype=params_dtype)

    def forward(self, x):
        return super().forward(x), None


def _final_layer(monkeypatch):
    monkeypatch.setattr(h3, "ColumnParallelLinear", _Linear)
    monkeypatch.setattr(blocks, "ColumnParallelLinear", _Linear)
    arch = h3.MiniMaxH3DiTArchConfig(hidden_size=8, time_embed_dim=4, audio_latents_dim=4, final_adaln_out_features=16)
    layer = h3.MiniMaxH3FinalLayer(arch, None, prefix="final_layer")
    return arch, layer


def test_selective_audio_rows_match_the_full_projection(monkeypatch):
    arch, layer = _final_layer(monkeypatch)
    torch.manual_seed(0)
    rows, timesteps = 6, 2
    x = torch.randn(rows, arch.hidden_size)
    t_emb = torch.randn(timesteps, arch.time_embed_dim)
    inverse = torch.tensor([0, 1, 1, 0, 1, 0])
    audio_rows = torch.tensor([1, 3, 5])

    video_all, audio_all = layer(x, t_emb=t_emb, inverse_indices=inverse)
    video_sel, audio_sel = layer(x, t_emb=t_emb, inverse_indices=inverse, audio_row_indices=audio_rows)
    assert torch.equal(video_all, video_sel)
    assert audio_sel.shape == (audio_rows.numel(), arch.audio_latents_dim)
    assert torch.equal(audio_all.index_select(0, audio_rows), audio_sel)


def test_selective_audio_rows_can_be_empty(monkeypatch):
    arch, layer = _final_layer(monkeypatch)
    x = torch.randn(3, arch.hidden_size)
    t_emb = torch.randn(1, arch.time_embed_dim)
    video, audio = layer(
        x,
        t_emb=t_emb,
        inverse_indices=torch.zeros(3, dtype=torch.long),
        audio_row_indices=torch.tensor([], dtype=torch.long),
    )
    assert video.shape == (3, layer.video_out.weight.shape[0])
    assert audio.shape == (0, arch.audio_latents_dim)


def test_euler_ratio_keeps_float32_rounding():
    torch.manual_seed(0)
    state = torch.randn(4, 3)
    denoised = torch.randn(4, 3)
    curr, nxt = 0.7, 0.3
    ratio = torch.tensor(nxt, dtype=torch.float32) / torch.tensor(curr, dtype=torch.float32)
    expected = (ratio * state + (1.0 - ratio) * denoised).to(dtype=state.dtype)
    out = sampler_mod.euler_eta0_step(state, denoised, sigma_curr=curr, sigma_next=nxt)
    assert torch.equal(out, expected)


def test_finite_check_rejects_non_finite_values():
    good = torch.ones(3)
    sampler_mod.require_finite_tensor(good, "state")
    with pytest.raises(ValueError, match="must be finite"):
        sampler_mod.require_finite_tensor(torch.tensor([float("nan")]), "state")


def test_pos_ids_keeps_identity_for_a_flat_long_tensor():
    ids = torch.arange(5, dtype=torch.long)
    assert h3.MiniMaxH3DiTModel._pos_ids({"position_ids": ids}, "k") is ids


def test_pos_ids_still_flattens_other_inputs():
    ids = torch.arange(6, dtype=torch.int32).view(2, 3)
    flat = h3.MiniMaxH3DiTModel._pos_ids({"position_ids": ids}, "k")
    assert flat.tolist() == [0, 1, 2, 3, 4, 5]
    assert flat.dtype == torch.long


def test_embed_row_indices_reuses_the_selection():
    model = object.__new__(h3.MiniMaxH3DiTModel)
    img = torch.arange(8)
    audio = torch.tensor([2, 5])
    text = torch.tensor([0])
    first = model._embed_row_indices(img_pos=img, audio_pos=audio, text_pos=text, seq_len=8, local_span=(0, 4))
    second = model._embed_row_indices(img_pos=img, audio_pos=audio, text_pos=text, seq_len=8, local_span=(0, 4))
    assert second is first
    other = model._embed_row_indices(img_pos=img, audio_pos=audio, text_pos=text, seq_len=8, local_span=(4, 4))
    assert other is not first
    assert other[2].tolist() == [0, 1, 2, 3]


def test_precompute_step_timesteps_serves_the_sampler_values():
    from vllm_omni.diffusion.models.minimax_h3.denoise_loop import MiniMaxH3DenoiseBranch

    branch = object.__new__(MiniMaxH3DenoiseBranch)
    branch.locked_audio_rows = None
    branch.device = torch.device("cpu")
    branch.timestep_groups_present = (0, 1, 2, 3, 4)
    branch.timestep_group_dev = torch.tensor([0, 0, 1, 2, 3])
    branch.static_kwargs = {}
    branch._upload = lambda host: host
    sigmas = [0.7, 0.0005, 0.0]
    branch.precompute_step_timesteps(
        sigmas_video=sigmas,
        sigmas_audio=sigmas,
        imgvid_cond_timestep=0.999,
        audio_ref_cond_timestep=1.0,
    )
    key = (1.0 - 0.7, 1.0 - 0.7, 0.999, 1.0)
    unique, inverse = branch.unique_step_timesteps(
        t_video=key[0], t_audio=key[1], imgvid_cond_timestep=key[2], audio_ref_cond_timestep=key[3]
    )
    cached = branch._precomputed_step_ts[key]
    assert unique is cached[0]
    assert inverse is cached[1]
    late_t = 1.0 - 0.0005
    late_key = (late_t, late_t, late_t, 1.0)
    late_unique, late_inverse = branch.unique_step_timesteps(
        t_video=late_key[0], t_audio=late_key[1], imgvid_cond_timestep=late_key[2], audio_ref_cond_timestep=late_key[3]
    )
    assert late_unique is branch._precomputed_step_ts[late_key][0]
    assert late_inverse is branch._precomputed_step_ts[late_key][1]
    fallback_unique, fallback_inverse = branch.unique_step_timesteps(
        t_video=0.7, t_audio=0.7, imgvid_cond_timestep=0.999, audio_ref_cond_timestep=1.0
    )
    assert fallback_unique is not unique
    assert fallback_inverse.shape == inverse.shape
    assert getattr(cached[0], "_h3_host_key") is not None


def test_final_audio_row_indices_reuses_the_selection():
    model = object.__new__(h3.MiniMaxH3DiTModel)
    audio = torch.tensor([1, 5, 6])
    first = model._final_audio_row_indices(audio_pos=audio, seq_len=8, local_span=(4, 4), device=torch.device("cpu"))
    second = model._final_audio_row_indices(audio_pos=audio, seq_len=8, local_span=(4, 4), device=torch.device("cpu"))
    assert second is first
    assert first[0].tolist() == [1, 2]
    assert first[1].tolist() == [1, 2]
