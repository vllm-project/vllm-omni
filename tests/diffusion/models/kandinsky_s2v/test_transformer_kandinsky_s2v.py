# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.utils.network_utils import get_file_store_init_method

from vllm_omni.diffusion.models.kandinsky_s2v.kandinsky_s2v_transformer import (
    KandinskyS2VTransformer3DModel,
    _FrameAlignedPlan,
    audio_group_index,
    audio_group_lengths,
)
from vllm_omni.diffusion.models.kandinsky_s2v.pipeline_kandinsky_s2v import (
    audio_rope_pos,
    memory_rope_pos,
    roll_memory,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

LITE = dict(
    out_visual_dim=80,
    time_dim=512,
    model_dim=1792,
    ff_dim=7168,
    num_text_blocks=2,
    num_audio_blocks=2,
    num_visual_blocks=32,
    axes_dims=(16, 24, 24),
    audio_inject_layers=(0, 3, 6, 9, 12, 15, 18, 21, 23, 25, 27, 29, 31),
)
PRO = dict(
    out_visual_dim=80,
    time_dim=1024,
    model_dim=4096,
    ff_dim=16384,
    num_text_blocks=4,
    num_audio_blocks=4,
    num_visual_blocks=60,
    axes_dims=(32, 48, 48),
    audio_inject_layers=(0, 4, 8, 12, 16, 20, 24, 28, 32, 35, 38, 41, 44, 47, 50, 53, 56, 59),
)
TINY = dict(
    in_text_dim=48,
    in_text_dim2=24,
    in_audio_dim=40,
    out_visual_dim=80,
    time_dim=32,
    frame_buckets=(2, 4, 8),
    model_dim=256,
    ff_dim=512,
    num_text_blocks=1,
    num_audio_blocks=1,
    num_visual_blocks=2,
    audio_inject_layers=(1,),
    text_rope_max_pos=64,
)


@pytest.fixture(autouse=True)
def _init_distributed(monkeypatch):
    """The transformer uses vLLM parallel linear layers, which need a tensor-parallel group."""
    from vllm.distributed.parallel_state import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.model_executor.layers.utils import default_unquantized_gemm

    from vllm_omni.diffusion.attention import selector
    from vllm_omni.diffusion.attention.backends.sdpa import SDPABackend

    monkeypatch.setattr(selector, "_cached_get_backend_cls", lambda *_args, **_kwargs: SDPABackend)

    monkeypatch.setattr(
        "vllm.model_executor.layers.linear.dispatch_unquantized_gemm",
        lambda *_args, **_kwargs: default_unquantized_gemm,
    )
    init_distributed_environment(
        world_size=1, rank=0, local_rank=0, distributed_init_method=get_file_store_init_method(), backend="gloo"
    )
    try:
        initialize_model_parallel()
        yield
    finally:
        cleanup_dist_env_and_memory()


def _build(arch: dict, *, dtype: torch.dtype = torch.float32, device: str = "cpu") -> KandinskyS2VTransformer3DModel:
    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.data import AttentionConfig, AttentionSpec

    config = SimpleNamespace(
        diffusion_attention_config=AttentionConfig(default=AttentionSpec(backend="TORCH_SDPA")),
        parallel_config=SimpleNamespace(ring_degree=1, allgather_degree=1),
    )
    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with set_current_diffusion_config(config), torch.device(device):
            return KandinskyS2VTransformer3DModel(**arch).eval()
    finally:
        torch.set_default_dtype(default_dtype)


@pytest.mark.parametrize("arch,fp32,total", [(LITE, 276, 1013), (PRO, 484, 1805)])
def test_checkpoint_dtype_contract(arch, fp32, total):
    """The released checkpoints store the time embedding and every normalisation in fp32;
    the AdaLN modulation is stored in bf16 but held in fp32, as Diffusers'
    ``_keep_in_fp32_modules`` does. The loader casts each tensor to the dtype of the
    parameter it fills, so the model decides what runs in fp32."""
    params = dict(_build(arch, dtype=torch.bfloat16, device="meta").named_parameters())
    assert len(params) == total
    assert sum(p.dtype == torch.float32 for p in params.values()) == fp32
    assert params["visual_transformer_blocks.0.visual_modulation.out_layer.weight"].dtype == torch.float32
    assert params["time_embeddings.in_layer.weight"].dtype == torch.float32
    assert params["text_embeddings.in_layer.weight"].dtype == torch.bfloat16
    assert params["text_embeddings.norm.weight"].dtype == torch.float32
    assert params["visual_transformer_blocks.0.cross_attention_v2a.key_norm.weight"].dtype == torch.float32


@pytest.mark.parametrize("out_dim", [16, 80])
def test_tiny_forward_loads_every_weight_and_keeps_the_grid(out_dim):
    torch.manual_seed(0)
    model = _build(dict(TINY, out_visual_dim=out_dim))
    checkpoint = {name: torch.randn(p.shape) * 0.05 for name, p in model.named_parameters()}
    assert AutoWeightsLoader(model).load_weights(checkpoint.items()) == set(checkpoint)
    for name, param in model.named_parameters():
        assert torch.equal(param, checkpoint[name]), name

    frames, height, width, num_audio = 16, 8, 16, 61
    memory = roll_memory(model, torch.randn(frames, height, width, 16))
    cpu = torch.device("cpu")
    with torch.inference_mode():
        out = model(
            torch.randn(frames, height, width, 16),
            torch.randn(7, 48),
            torch.tensor([937.5]),
            audio_hidden_states=torch.randn(num_audio, 40),
            reference_hidden_states=torch.randn(1, height, width, 16),
            memory_hidden_states=tuple(reversed(memory)),
            pooled_projections=torch.randn(1, 24),
            visual_rope_pos=[torch.arange(frames), torch.arange(height // 2), torch.arange(width // 2)],
            reference_rope_pos=[
                torch.tensor([model.index_rope_ref_image]),
                torch.arange(height // 2),
                torch.arange(width // 2),
            ],
            memory_rope_pos=tuple(reversed(memory_rope_pos(model, memory, cpu))),
            text_rope_pos=torch.arange(7),
            audio_rope_pos=audio_rope_pos(num_audio, frames, cpu),
            scale_factor=(1.0, 2.0, 2.0),
        )
    assert out.shape == (frames, height, width, out_dim)
    assert torch.isfinite(out).all()


def test_audio_groups_cover_frames():
    """The first latent frame takes one token; the rest split the remainder."""
    assert audio_group_lengths(125, 32) == [1] + [4] * 31
    lengths = audio_group_lengths(61, 16)
    assert sum(lengths) == 61 and lengths[0] == 1 and min(lengths) >= 1
    pos = audio_rope_pos(61, 16, torch.device("cpu"))
    assert pos.tolist() == sum(([i] * n for i, n in enumerate(lengths)), [])
    with pytest.raises(ValueError):
        audio_group_lengths(10, 16)


def _frame_aligned_reference(query, key, value, index, mask):
    q = query.reshape(index.shape[0], -1, *query.shape[1:]).transpose(1, 2)
    k, v = key[index].transpose(1, 2), value[index].transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
    return out.transpose(1, 2).flatten(0, 1)


@pytest.mark.parametrize("sp_size", [1, 2, 3, 4, 8])
def test_frame_aligned_plan_matches_full_attention_on_every_shard(sp_size):
    """A rank's slice of the packed ``[clean | noisy]`` sequence may start and end mid-frame;
    its rows must get exactly the attention the full sequence gets."""
    torch.manual_seed(0)
    duration, tokens_per_frame, num_clean, heads, dim = 6, 10, 23, 2, 8
    num_audio = 1 + 5 * 3
    index, mask = audio_group_index(num_audio, duration, torch.device("cpu"))
    noisy = duration * tokens_per_frame
    query = torch.randn(noisy, heads, dim)
    key, value = torch.randn(num_audio, heads, dim), torch.randn(num_audio, heads, dim)
    full = _frame_aligned_reference(query, key, value, index, mask)

    total = num_clean + noisy
    local_len = -(-total // sp_size)
    for rank in range(sp_size):
        start, end = rank * local_len, min((rank + 1) * local_len, total)
        plan = _FrameAlignedPlan(
            local_start=start,
            local_end=end,
            num_clean_tokens=num_clean,
            duration=duration,
            tokens_per_frame=tokens_per_frame,
            kv_index=index,
            kv_mask=mask,
        )
        lo, hi = max(start, num_clean) - num_clean, max(end, num_clean) - num_clean
        assert plan.num_rows == hi - lo
        if plan.num_rows == 0:
            continue
        grid = plan.to_grid(query[lo:hi])
        out = F.scaled_dot_product_attention(
            grid.transpose(1, 2),
            key[plan.kv_index].transpose(1, 2),
            value[plan.kv_index].transpose(1, 2),
            attn_mask=plan.kv_mask[:, None, None, :],
        ).transpose(1, 2)
        torch.testing.assert_close(plan.from_grid(out), full[lo:hi], rtol=0, atol=0)
