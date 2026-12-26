# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise Vidu S3 attention and the Ascend adapter with a CPU implementation of Eagle V2."""

import pytest
import torch

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _phases(tokens, widths):
    from vllm_omni.diffusion.models.vidu_s3.kernels.rope import RotaryPhases

    angles = torch.arange(tokens * sum(widths) // 2, dtype=torch.float32).reshape(tokens, -1) / 10
    return RotaryPhases(angles.cos(), angles.sin(), widths)


def _rotate(
    x, phases, *, norm_weight=None, apply_norm=False, intermediate_cast=True, output_dtype=None, add_bias=None, out=None
):
    from vllm_omni.diffusion.models.vidu_s3.kernels.rope import _apply_rms_norm_torch
    from vllm_omni.platforms.npu.models.vidu_s3 import apply_grouped_rotary

    dtype = output_dtype or x.dtype
    if apply_norm:
        x = _apply_rms_norm_torch(
            x, x.shape[-1], norm_weight, intermediate_cast=intermediate_cast, norm_bf16_gain=False
        )
    result = apply_grouped_rotary(x, *phases, fused=False, low_precision=False, dtype=dtype)
    if add_bias is not None:
        result = result + add_bias
    return result if out is None else out.copy_(result)


@pytest.mark.parametrize(("refiner", "with_audio"), [(False, True), (True, True), (True, False)])
@torch.inference_mode()
def test_eagle_v2_dense_attention(monkeypatch, refiner, with_audio):
    from vllm_omni.diffusion.models.vidu_s3 import dense_backbone, dense_refiner
    from vllm_omni.diffusion.models.vidu_s3.kernels.rope import RotaryPhases
    from vllm_omni.platforms.npu.models import vidu_s3

    module = dense_refiner if refiner else dense_backbone
    calls, inputs, cache_norms = [], [], []

    def eagle(
        qkv,
        q_weight,
        k_weight,
        rope_cos,
        rope_sin,
        split_sizes,
        norm_type,
        rope_mode,
        rotary_dim,
        epsilon,
        output_bnsd,
        *,
        norm_out_fp32=False,
        rope_fused=False,
        norm_bf16_gain=False,
    ):
        assert qkv.is_contiguous() and qkv.shape[1:] == (2, 3, 128)
        assert split_sizes is None and (norm_type, rope_mode, epsilon) == (3, 1, 1e-6)
        assert not norm_bf16_gain and not rope_fused
        assert norm_out_fp32 == output_bnsd == refiner
        calls.append(tuple(rotary_dim))
        phases = RotaryPhases(rope_cos, rope_sin, tuple(rotary_dim))
        q, k, v = qkv.unbind(2)
        q = _rotate(q, phases, norm_weight=q_weight, apply_norm=True, intermediate_cast=not norm_out_fp32)
        k = _rotate(k, phases, norm_weight=k_weight, apply_norm=True, intermediate_cast=not norm_out_fp32)
        if output_bnsd:
            return tuple(t.transpose(0, 1)[None].contiguous() for t in (q, k, v))
        return q, k, v.contiguous()

    def attend(q, k, v):
        inputs.append(tuple(item.clone() for item in (q, k, v)))
        return q

    monkeypatch.setattr(module, "build_vidu_attention", lambda *a, **kw: attend)
    monkeypatch.setattr(module, "apply_rotary", _rotate)
    if refiner:
        attn = dense_refiner.RefinerAttention(256, 2, avatar=with_audio, quantized=False)
    else:
        attn = dense_backbone.DenseAttention(
            256, 2, avatar=True, last=True, quantized=False, dtype=torch.bfloat16, reference_embeddings=2
        )
        attn.r_embed.weight[0].fill_(0.25)
        attn.r_embed.weight[1].fill_(0.5)
        attn.k_layernorm.register_forward_hook(lambda layer, args, result: cache_norms.append(result))
    attn.k_layernorm.weight.fill_(0.75)
    if with_audio:
        attn.a_k_layernorm.weight.fill_(1.25)
    gen = torch.Generator().manual_seed(17)
    video = torch.randn(5, 256, generator=gen, dtype=torch.bfloat16)
    audio = torch.randn(3, 256, generator=gen, dtype=torch.bfloat16)
    video_rope, audio_rope = _phases(5, (32, 48, 48)), _phases(3, (32,))

    def run():
        inputs.clear()
        cache_norms.clear()
        if refiner:
            output = attn(
                video[None], audio[None] if with_audio else None, video_rope, audio_rope if with_audio else None
            )
            return output, list(inputs)
        _, _, _, cond, audio_cache = attn.prepare_conditions(
            video[:2], audio, video[:1], [], audio_rope, None, _phases(1, video_rope.widths), torch.tensor([1]), (2,)
        )
        total = len(video) + len(audio) + 2 + 1
        buffers = tuple(video.new_empty((total, 2, 128)) for _ in range(2))
        prepared = attn.prepare_static_kv_from_raw(cond, [], None, len(video), buffers=buffers)
        saved = []
        for kv in (None, prepared):
            for write in (False, True):
                _, current = attn(video, cond, [], video_rope, None, prepared_kv=kv, write=write)
                if write:
                    saved.append(current)
                else:
                    assert current is None
        return audio_cache, saved, list(inputs)

    reference = run()
    monkeypatch.setattr(module, "try_dense_qkv", vidu_s3.eagle_dense_qkv)
    monkeypatch.setattr(vidu_s3, "_dense_rope_op", lambda name: None)
    torch.testing.assert_close(run(), reference, rtol=0, atol=0)
    monkeypatch.setattr(
        vidu_s3, "_dense_rope_op", lambda name: eagle if name == "eagle_split_norm_rope_concat_v2" else None
    )
    actual = run()
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    assert calls.count((32, 48, 48)) == (1 if refiner else 5)
    assert calls.count((32,)) == int(with_audio)
    if not refiner:
        assert len(cache_norms) == 2
        audio_cache, saved, _ = actual
        raw_k = attn.x_qkv(video).reshape(5, 2, 3, 128)[:, :, 1]
        raw_ak = attn.a_qkv(audio).reshape(3, 2, 3, 128)[:, :, 1]
        assert torch.equal(audio_cache.key, attn.a_k_layernorm(raw_ak))
        for current in saved:
            assert torch.equal(current.key, attn.k_layernorm(raw_k))


def test_eagle_v2_sliced_audio_heads(monkeypatch):
    from vllm_omni.platforms.npu.models import vidu_s3

    qkv = torch.arange(3 * 4 * 3 * 128, dtype=torch.bfloat16).reshape(3, 4, 3, 128)[:, 2:]
    assert not qkv.is_contiguous()
    weight = torch.ones(128, dtype=qkv.dtype)

    def check_packed(qkv, *args, **kwargs):
        assert qkv.is_contiguous()
        return qkv.unbind(2)

    monkeypatch.setattr(vidu_s3, "_dense_rope_op", lambda name: check_packed)
    assert vidu_s3.eagle_dense_qkv(qkv, weight, weight, _phases(3, (64,))) is None
    actual = vidu_s3.eagle_dense_qkv(qkv, weight, weight, _phases(3, (32,)))
    torch.testing.assert_close(actual, qkv.unbind(2), rtol=0, atol=0)


def test_dense_rope_optional_sdk(monkeypatch):
    import sys
    from types import ModuleType
    from unittest.mock import Mock

    from vllm_omni.platforms.npu.models import vidu_s3

    name = "eagle_split_norm_rope_concat_v2"
    resolve = vidu_s3._dense_rope_op.__wrapped__
    monkeypatch.setattr(vidu_s3, "is_a5", lambda: True)
    sdk = ModuleType("mindiesd")
    ops = ModuleType("mindiesd.fused_ops")
    monkeypatch.setattr(sdk, "fused_ops", ops, raising=False)
    monkeypatch.setitem(sys.modules, "mindiesd", sdk)
    assert resolve(name) is None

    errors = [RuntimeError("EZ1008: The tiling function does not exist"), RuntimeError("bad layout")]

    def candidate(rotary_dim=None, norm_out_fp32=False, norm_bf16_gain=False, rope_fused=False):
        raise errors.pop()

    setattr(ops, name, candidate)
    native = Mock()
    monkeypatch.setattr(torch.ops.mindiesd, name, native, raising=False)
    native.default._schema.arguments = []
    assert resolve(name) is None
    native.default._schema.arguments = [Mock() for _ in range(4)]
    for arg, key in zip(native.default._schema.arguments, candidate.__code__.co_varnames, strict=True):
        arg.name = key
    op = resolve(name)
    assert op is not None
    with pytest.raises(RuntimeError, match="bad layout"):
        op()
    assert op() is None
    assert op() is None
    monkeypatch.setattr(vidu_s3, "is_a5", lambda: False)
    assert resolve(name) is None
