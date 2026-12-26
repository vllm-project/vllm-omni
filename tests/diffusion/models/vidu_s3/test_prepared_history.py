# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Avatar decode with real paged history and CPU stand-ins for accelerator kernels."""

import pytest
import torch
from torch import nn

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _attention_only_backbone(variant):
    from vllm_omni.diffusion.models.vidu_s3 import dense_backbone as mini
    from vllm_omni.diffusion.models.vidu_s3 import moe_backbone as pro

    class AttentionOnlyBlock(mini.ViduS3BackboneBlock):
        def prepare_conditions(self, caption, audio, refs, *args, caption_kv):
            current = mini.KV(audio[:, None], -audio[:, None])
            return caption, audio, refs, mini.Conditions(None, current, caption_kv), current

        def forward_avatar(self, video, step, *args, **kwargs):
            return self.self_attention(video, *args, **kwargs)

        def avatar(self, video, audio, refs, caption, step, pos, history, **kwargs):
            return self.self_attention.avatar(video, audio, refs, caption, pos, history, **kwargs)

    cls = mini.ViduS3DenseBackbone if variant == "mini" else pro.ViduS3MoEBackbone
    model = object.__new__(cls)
    nn.Module.__init__(model)
    model.task, model.device, model.dtype = "avatar", torch.device("cpu"), torch.bfloat16
    model.num_heads, model.rope_interpolate_factor = 1, 1.0
    model.timesteps = (0.0, 0.5, 0.75, 1.0)
    model.dac_channels = model.speech_channels = 1
    model.patch_embed = nn.Sequential(nn.Linear(1, 16, dtype=model.dtype))
    model.a_embed = nn.Linear(2, 16, dtype=model.dtype)
    model.final_layer = lambda x, step: x[:, :1]
    block = AttentionOnlyBlock()
    if variant == "mini":
        model.cp_group = None
        model.sink_chunks, model.window_chunks = 2, 1
        block.self_attention = mini.DenseAttention(
            16, 1, avatar=True, last=True, quantized=False, dtype=model.dtype, reference_embeddings=1
        )
    else:
        model.tp_group = None
        model.timestep_indices = {t: i for i, t in enumerate(model.timesteps)}
        model.sink_frames, model.cache_frames = 4, 7
        block.self_attention = pro.MoEAttention(16, 1, 4, avatar=True, last=True, quantized=False)
        block.self_attention.k_layernorm.weight.fill_(2)
        block.self_attention.a_k_layernorm.weight.fill_(3)
    block.self_attention.r_embed.weight[0].fill_(5)
    model.vidu_blocks = nn.ModuleList([block])
    return model


@pytest.mark.parametrize("variant", ["mini", "pro"])
@torch.inference_mode()
def test_avatar_prepares_history_once_per_chunk(monkeypatch, variant):
    from tests.diffusion.ar_diffusion.test_segmented_kv import make_cache, make_state
    from vllm_omni.diffusion.models.vidu_s3 import dense_backbone, moe_backbone
    from vllm_omni.diffusion.models.vidu_s3.kernels.rope import RotaryPhases
    from vllm_omni.diffusion.models.vidu_s3.kv_history import ViduS3PagedHistory
    from vllm_omni.diffusion.models.vidu_s3.utils import ViduS3AvatarBackboneRequest
    from vllm_omni.experimental.ar_diffusion.capability import ARDiffusionSegmentedKVSpec

    rotations, attention_inputs = [], []

    def phases(start, length):
        positions = torch.arange(start, start + length, dtype=torch.bfloat16)[:, None]
        return RotaryPhases(positions, torch.zeros_like(positions), (2,))

    def rotate(key, table, *, out=None, add_bias=None, norm_weight=None, apply_norm=False, norm_bf16_gain=False):
        if table.cos[0, 0] == 0:
            rotations.append(len(key))
            assert apply_norm == norm_bf16_gain == (variant == "pro")
        if apply_norm:
            key = key * norm_weight
        result = key + table.cos[:, None]
        if add_bias is not None:
            result = result + add_bias
        return result if out is None else out.copy_(result)

    def attend(q, k, v):
        attention_inputs.append((k[0].clone(), v[0].clone()))
        return q

    module = dense_backbone if variant == "mini" else moe_backbone
    monkeypatch.setattr(module, "video_rotary", lambda grids, start, *a, **kw: phases(start, grids[0][0]))
    monkeypatch.setattr(module, "temporal_rotary", lambda start, length, *a, **kw: phases(start, length))
    monkeypatch.setattr(module, "apply_rotary", rotate)
    monkeypatch.setattr(module, "build_vidu_attention", lambda *a, **kw: attend)
    model = _attention_only_backbone(variant)
    features = torch.ones(1, 1, 25)
    request = ViduS3AvatarBackboneRequest(audio_ref=features, speech_cond=features)
    vk = torch.ones(1, 1, 16, dtype=model.dtype)
    ak = torch.full((8, 1, 16), 2, dtype=model.dtype)

    def run(prepare):
        model.reset()
        model.npu_static_kv = prepare
        model.generator = torch.Generator().manual_seed(7)
        model.grid, model.chunk_index = (1, 1), 1
        model.prompt = vk[0]
        if variant == "mini":
            model.caption_kv = (dense_backbone.KV(vk, -vk),)
        else:
            model.caption_cache = [(vk, -vk)]
        pool = make_cache(
            num_layers=1,
            num_kv_heads=1,
            head_size=16,
            dtype=model.dtype,
            segmented=ARDiffusionSegmentedKVSpec(16, 65, 3, 28, 1, 93),
        )
        owner = make_state(pool)
        cache = owner.segmented("main")
        ViduS3PagedHistory(cache, 1, 8).append([(vk, -vk, ak, -ak)], sink_chunks=2, window_chunks=1)
        attention_inputs.clear()
        buffers = None
        for video_len, audio_len, passes in [(1, 8, 4), (4, 33, 3), (7, 58, 3), (7, 58, 3)]:
            rotations.clear()
            model.infer(request, ar_kv=cache)
            history = [video_len] if variant == "mini" else [video_len, audio_len]
            assert rotations == history * (1 if prepare else passes)
            if variant == "mini" and prepare:
                if buffers is None:
                    buffers = model._avatar_static_kv_bufs
                assert model._avatar_static_kv_bufs is buffers
        retained = ViduS3PagedHistory(cache, 3, 25).layers[0]
        torch.testing.assert_close(retained[0], (vk, -vk, ak, -ak), rtol=0, atol=0)
        raw = tuple(tuple(t.clone() for t in part) for part in retained)
        owner.close()
        return list(attention_inputs), raw

    baseline = run(False)
    prepared = run(True)
    torch.testing.assert_close(prepared, baseline, rtol=0, atol=0)
    video_keys, video_values = prepared[0][0]
    assert torch.equal(video_values[:1], -vk)
    if variant == "mini":
        assert torch.equal(video_keys[:1], vk + 5)
        model.reset()
        assert model._avatar_static_kv_bufs is None and model._avatar_static_kv_cap == 0
    else:
        audio_keys, audio_values = prepared[0][1]
        assert torch.equal(video_keys[:1], vk * 2 + 5)
        assert torch.equal(video_keys[1:9], audio_keys[:8])
        assert torch.equal(audio_keys[:1], ak[:1] * 3)
        assert torch.equal(audio_values[:8], -ak)
