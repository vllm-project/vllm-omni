# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import json
import os
from pathlib import Path

import pytest
import torch

from vllm_omni.diffusion.models.wan2_2.wan2_2_animate_transformer import (
    WanAnimate2KVCache,
    WanAnimate2Transformer3DModel,
    apply_wan_rope,
    apply_wan_rope_fp32,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _make_tiny_model(num_layers: int = 2, slg_layer_idx: int | None = 1) -> WanAnimate2Transformer3DModel:
    return WanAnimate2Transformer3DModel(
        patch_size=(1, 2, 2),
        text_len=8,
        in_dim=36,
        dim=48,
        ffn_dim=96,
        freq_dim=16,
        text_dim=32,
        out_dim=16,
        num_heads=2,
        num_layers=num_layers,
        use_img_emb=True,
        img_emb_dim=16,
        img_context_len=4,
        refer_offset_t=1,
        refer_offset_h=0,
        refer_offset_w=-1,
        refer_stride=1,
        log_scale=-1.3,
        slg_layer_idx=slg_layer_idx,
    ).eval()


def _make_inputs(device: torch.device, dtype: torch.dtype):
    x_ref = torch.randn(1, 36, 2, 4, 4, device=device, dtype=dtype)
    x_gen = torch.randn(1, 36, 3, 4, 4, device=device, dtype=dtype)
    grid_sizes = torch.tensor([[3, 2, 2]], dtype=torch.long, device=device)
    context = torch.randn(1, 8, 32, device=device, dtype=dtype)
    clip_fea = torch.randn(1, 4, 16, device=device, dtype=dtype)
    t = torch.tensor([500.0], device=device, dtype=torch.float32)
    return x_ref, x_gen, grid_sizes, context, clip_fea, t


@pytest.mark.parametrize(
    "device_str",
    ["cpu"] + (["cuda"] if torch.cuda.is_available() else []),
)
def test_optimized_path_matches_reference(device_str: str) -> None:
    torch.manual_seed(0)
    device = torch.device(device_str)
    dtype = torch.float32
    model = _make_tiny_model().to(device=device, dtype=dtype)
    x_ref, x_gen, grid_sizes, context, clip_fea, t = _make_inputs(device, dtype)

    with torch.no_grad():
        cache_ref = WanAnimate2KVCache()
        model.forward_ref(x_ref, grid_sizes, cache_ref, context, t, clip_fea_ref=clip_fea, cache_post_rope_k=False)
        out_ref = model.forward_gen(
            x_gen,
            cache_ref,
            context,
            t,
            origin_len=4,
            origin_area=(32, 32),
            clip_fea=clip_fea,
            reuse_workspace=False,
        )

        cache_opt = WanAnimate2KVCache()
        model.forward_ref(x_ref, grid_sizes, cache_opt, context, t, clip_fea_ref=clip_fea, cache_post_rope_k=True)
        out_opt = model.forward_gen(
            x_gen,
            cache_opt,
            context,
            t,
            origin_len=4,
            origin_area=(32, 32),
            clip_fea=clip_fea,
            reuse_workspace=True,
        )

    assert out_opt.shape == (1, 16, 3, 4, 4)
    torch.testing.assert_close(out_opt, out_ref, rtol=1e-4, atol=1e-4)

    cache_opt.clear()
    assert len(cache_opt.k_cache) == 0
    assert len(cache_opt.v_cache) == 0
    assert cache_opt.grid_sizes_ref is None
    assert cache_opt._q_buf is None
    assert cache_opt._k_buf is None
    assert cache_opt._v_buf is None


def test_slg_skips_target_layer_on_uncond() -> None:
    torch.manual_seed(1)
    device = torch.device("cpu")
    model = _make_tiny_model(num_layers=2, slg_layer_idx=1)
    x_ref, x_gen, grid_sizes, context, clip_fea, t = _make_inputs(device, torch.float32)

    with torch.no_grad():
        cache = WanAnimate2KVCache()
        model.forward_ref(x_ref, grid_sizes, cache, context, t, clip_fea_ref=clip_fea)
        out_cond = model.forward_gen(
            x_gen,
            cache,
            context,
            t,
            origin_len=4,
            origin_area=(32, 32),
            clip_fea=clip_fea,
            is_uncondition=False,
        )
        out_uncond = model.forward_gen(
            x_gen,
            cache,
            context,
            t,
            origin_len=4,
            origin_area=(32, 32),
            clip_fea=clip_fea,
            is_uncondition=True,
        )

    assert not torch.allclose(out_cond, out_uncond)


def test_slg_disabled_when_none() -> None:
    torch.manual_seed(1)
    device = torch.device("cpu")
    model = _make_tiny_model(num_layers=2, slg_layer_idx=None)
    x_ref, x_gen, grid_sizes, context, clip_fea, t = _make_inputs(device, torch.float32)

    with torch.no_grad():
        cache = WanAnimate2KVCache()
        model.forward_ref(x_ref, grid_sizes, cache, context, t, clip_fea_ref=clip_fea)
        out_cond = model.forward_gen(
            x_gen,
            cache,
            context,
            t,
            origin_len=4,
            origin_area=(32, 32),
            clip_fea=clip_fea,
            is_uncondition=False,
        )
        out_uncond = model.forward_gen(
            x_gen,
            cache,
            context,
            t,
            origin_len=4,
            origin_area=(32, 32),
            clip_fea=clip_fea,
            is_uncondition=True,
        )

    torch.testing.assert_close(out_cond, out_uncond)


def test_freqs_cache_lru_eviction() -> None:
    model = _make_tiny_model()
    device = torch.device("cpu")
    limit = model._MAX_CACHE_ENTRIES

    for i in range(limit):
        model._get_freqs(device, offset_t=i)
    assert len(model._freqs_cache) == limit

    model._get_freqs(device, offset_t=0)
    model._get_freqs(device, offset_t=limit)

    assert len(model._freqs_cache) == limit
    assert (device, 0, 0, 0) in model._freqs_cache
    assert (device, 1, 0, 0) not in model._freqs_cache
    assert (device, limit, 0, 0) in model._freqs_cache


def test_rope_14b_table_width_and_analytical_golden() -> None:
    with torch.device("meta"):
        model = WanAnimate2Transformer3DModel()
    freqs = model._get_freqs(torch.device("cpu"), offset_t=1, offset_h=0, offset_w=-1)
    assert freqs.shape == (512, 64)

    torch.manual_seed(7)
    x = torch.randn(1, 12, 2, 128, dtype=torch.float32)
    grid_sizes = torch.tensor([[2, 2, 3]], dtype=torch.long)

    out_ref = apply_wan_rope(x, grid_sizes, freqs, time_stride=2)
    out_fp32 = apply_wan_rope_fp32(x, grid_sizes, freqs, time_stride=2)

    expected = torch.empty_like(x, dtype=torch.float64)
    c_t, c_h, c_w = 22, 21, 21
    inv_t = 1.0 / torch.pow(10000.0, torch.arange(0, 2 * c_t, 2, dtype=torch.float64) / (2 * c_t))
    inv_h = 1.0 / torch.pow(10000.0, torch.arange(0, 2 * c_h, 2, dtype=torch.float64) / (2 * c_h))
    inv_w = 1.0 / torch.pow(10000.0, torch.arange(0, 2 * c_w, 2, dtype=torch.float64) / (2 * c_w))
    token = 0
    for f_idx in range(2):
        for h_idx in range(2):
            for w_idx in range(3):
                angles = torch.cat(
                    [
                        (f_idx * 2 + 1) * inv_t,
                        (h_idx + 0) * inv_h,
                        (w_idx - 1) * inv_w,
                    ]
                )
                cos_a = torch.cos(angles)
                sin_a = torch.sin(angles)
                vec = x[0, token].to(torch.float64)
                even = vec[:, 0::2]
                odd = vec[:, 1::2]
                expected[0, token, :, 0::2] = even * cos_a - odd * sin_a
                expected[0, token, :, 1::2] = even * sin_a + odd * cos_a
                token += 1

    torch.testing.assert_close(out_ref, expected.to(torch.float32), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out_fp32, expected.to(torch.float32), rtol=1e-5, atol=1e-5)

    with pytest.raises(ValueError, match="Expected RoPE frequency width 64"):
        apply_wan_rope(x, grid_sizes, freqs[:, :60])


def test_load_weights_rejects_unknown_key_and_shape_mismatch() -> None:
    model = _make_tiny_model()
    with pytest.raises(ValueError, match="Unexpected WanAnimate2Transformer3DModel weight"):
        model.load_weights([("blocks.99.missing.weight", torch.ones(1))])
    with pytest.raises(ValueError, match="Shape mismatch"):
        model.load_weights([("patch_embedding.weight", torch.ones(1))])


def test_default_14b_state_dict_key_count_and_structure() -> None:
    with torch.device("meta"):
        model = WanAnimate2Transformer3DModel()
    actual_keys = set(model.state_dict().keys())
    assert len(actual_keys) == 1303
    assert "patch_embedding.weight" in actual_keys
    assert "blocks.0.self_attn.to_k.weight" in actual_keys
    assert "blocks.39.cross_attn.add_k_proj.weight" in actual_keys
    assert "head.head.weight" in actual_keys

    index_env = os.environ.get("WAN_ANIMATE2_INDEX_JSON")
    if index_env:
        index_path = Path(index_env)
        expected_keys = set(json.loads(index_path.read_text())["weight_map"].keys())
        missing = sorted(expected_keys - actual_keys)
        unexpected = sorted(actual_keys - expected_keys)
        assert not missing and not unexpected, f"missing={missing[:10]} unexpected={unexpected[:10]}"
