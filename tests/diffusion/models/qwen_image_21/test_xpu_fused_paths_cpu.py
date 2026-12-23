# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The XPU fused paths of Qwen-Image-2.1 stay off elsewhere, and the per-request decode buffers stay consistent."""

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.models.qwen_image_21 import xpu_fused_ops as ops
from vllm_omni.diffusion.models.qwen_image_21.pipeline_qwen_image_21 import QwenImage21Pipeline
from vllm_omni.diffusion.models.qwen_image_21.qwen_image_21_transformer import (
    _XPU_KV_FULL_KEYS,
    QwenImage21KVCache,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def test_fused_ops_are_ineligible_off_xpu():
    hidden = torch.zeros(1, 8, 1024, dtype=torch.bfloat16)
    modulation = torch.zeros(1, 4096, dtype=torch.bfloat16)
    assert not ops.ln_modulate_eligible(hidden, modulation, None)
    assert not ops.fused_block_eligible(hidden, modulation, None)
    assert not ops.silu_mul_eligible(hidden, hidden)
    assert torch.equal(ops.tanh_bf16(modulation + 0.5), (modulation + 0.5).tanh())


def _full_cache(prefix: int, rows: int):
    full_key = torch.randn(1, prefix + rows, 2, 4)
    full_value = torch.randn(1, prefix + rows, 2, 4)
    return {
        "key": full_key[:, :prefix],
        "value": full_value[:, :prefix],
        _XPU_KV_FULL_KEYS[0]: full_key,
        _XPU_KV_FULL_KEYS[1]: full_value,
    }


def test_scatter_keeps_prefix_parts_as_views_of_full_buffers():
    merged = [{"cond": _full_cache(prefix=3, rows=5)}]
    state = SimpleNamespace(extra={"kv_cache": QwenImage21KVCache([{}])})

    QwenImage21Pipeline._scatter_kv_cache([state], [1], merged)

    parts = state.extra["kv_cache"][0]["cond"]
    full_key = parts[_XPU_KV_FULL_KEYS[0]]
    assert full_key.data_ptr() != merged[0]["cond"][_XPU_KV_FULL_KEYS[0]].data_ptr()
    assert parts["key"].data_ptr() == full_key.data_ptr() and parts["key"].shape[1] == 3
    assert parts["value"].data_ptr() == parts[_XPU_KV_FULL_KEYS[1]].data_ptr()
    assert torch.equal(parts["key"], merged[0]["cond"]["key"])


def test_batched_decode_merge_skips_full_buffers():
    states = [
        SimpleNamespace(
            extra={"kv_cache": QwenImage21KVCache([{"cond": _full_cache(3, 5)}]), "prefill_prompt_seq_len": 3}
        )
        for _ in range(2)
    ]

    merged, take_ownership = QwenImage21Pipeline._assemble_kv_cache(states)

    assert not take_ownership
    assert set(merged[0]["cond"]) == {"key", "value"}
    assert merged[0]["cond"]["key"].shape == (2, 3, 2, 4)


def test_decode_kv_in_place_is_opt_in(monkeypatch):
    import vllm.distributed as vd
    import vllm.distributed.parallel_state as ps

    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.data import AttentionConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.models.qwen_image_21.qwen_image_21_transformer import QwenImage21Transformer2DModel

    stub = SimpleNamespace(world_size=1, rank_in_group=0)
    monkeypatch.setattr(ps, "get_tp_group", lambda: stub, raising=False)
    monkeypatch.setattr(vd, "get_tp_group", lambda: stub, raising=False)
    monkeypatch.setattr(vd, "get_tensor_model_parallel_world_size", lambda: 1, raising=False)
    monkeypatch.setattr(vd, "get_tensor_model_parallel_rank", lambda: 0, raising=False)

    def build(extras):
        with set_current_diffusion_config(
            OmniDiffusionConfig(diffusion_attention_config=AttentionConfig(default="TORCH_SDPA"), enforce_eager=True)
        ):
            return QwenImage21Transformer2DModel(
                od_config=OmniDiffusionConfig(extras=extras),
                num_layers=1,
                num_attention_heads=2,
                attention_head_dim=8,
                in_channels=4,
                out_channels=4,
                context_in_dim=8,
                axes_dims_rope=(2, 2, 4),
            )

    assert not build({}).transformer_blocks[0].attn.decode_kv_in_place
    assert build({"decode_kv_in_place": True}).transformer_blocks[0].attn.decode_kv_in_place
