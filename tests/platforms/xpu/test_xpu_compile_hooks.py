# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""XPU platform hooks that keep per-block diffusion attention compiled.

Under regional torch.compile, an int block index read in traced code makes
Dynamo compile one graph per block until ``recompile_limit``. The XPU hooks
resolve the index once at construction and pin pointwise configs, so these
checks need no XPU device.
"""

import pytest
import torch
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm_omni.platforms.interface import OmniPlatform
from vllm_omni.platforms.xpu.attention.precision import FORCED_BLOCKS_ENV
from vllm_omni.platforms.xpu.platform import XPUOmniPlatform

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize("layer_idx", [None, 0, 7])
def test_default_ring_layer_idx_keeps_the_index(layer_idx):
    assert OmniPlatform.ring_attention_layer_idx(layer_idx) == layer_idx


def test_xpu_ring_layer_idx_is_one_representative_for_forced_blocks(monkeypatch):
    # The ring selector only tests membership, so every forced block gets the same index (one traced variant).
    monkeypatch.setenv(FORCED_BLOCKS_ENV, "7, 3")
    assert XPUOmniPlatform.ring_attention_layer_idx(3) == 3
    assert XPUOmniPlatform.ring_attention_layer_idx(7) == 3
    assert XPUOmniPlatform.ring_attention_layer_idx(4) is None
    assert XPUOmniPlatform.ring_attention_layer_idx(None) is None


def test_xpu_ring_layer_idx_is_none_without_forced_blocks(monkeypatch):
    monkeypatch.delenv(FORCED_BLOCKS_ENV, raising=False)
    assert all(XPUOmniPlatform.ring_attention_layer_idx(i) is None for i in range(40))


def test_inductor_compile_options():
    assert OmniPlatform.get_inductor_compile_options() == {}
    assert XPUOmniPlatform.get_inductor_compile_options() == {"triton.autotune_pointwise": False}


def test_forced_mxfp8_custom_op_fake_keeps_shape_and_dtype():
    import vllm_omni.platforms.xpu.attention.sage_attn3  # noqa: F401  registers the op

    op = torch.ops.vllm_omni.sage_attn3_forced_mxfp8
    with FakeTensorMode():
        query = torch.empty(1, 256, 8, 128, dtype=torch.bfloat16)
        key = torch.empty(1, 256, 8, 128, dtype=torch.bfloat16)
        output = op(query, key, key, 128**-0.5)
    assert output.shape == query.shape
    assert output.dtype == query.dtype


def test_forced_mxfp8_custom_op_is_opaque_under_compile(monkeypatch):
    import vllm_omni.platforms.xpu.attention.sage_attn3 as sage_attn3

    calls = []

    def _kernel(query, key, value, sm_scale):
        calls.append(sm_scale)
        return query * 2

    # The op body looks up the kernel at call time, so the stand-in replaces deepklox.
    monkeypatch.setattr(sage_attn3, "_forced_mxfp8_sageattn", _kernel)
    counts = CompileCounterWithBackend("eager")

    def _block(query):
        return torch.ops.vllm_omni.sage_attn3_forced_mxfp8(query, query, query, 0.5) + 1

    torch._dynamo.reset()
    query = torch.ones(1, 16, 2, 128, dtype=torch.bfloat16)
    output = torch.compile(_block, backend=counts, fullgraph=True)(query)
    assert torch.equal(output, query * 2 + 1)
    assert calls == [0.5]
    assert counts.frame_count == 1


def test_attention_resolves_the_ring_layer_idx_once_through_the_platform(monkeypatch):
    from types import SimpleNamespace

    import vllm_omni.diffusion.attention.layer as layer_mod
    import vllm_omni.diffusion.attention.selector as selector
    from vllm_omni.diffusion.attention.backends.sdpa import SDPABackend
    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.data import AttentionConfig

    seen = []

    def _ring_layer_idx(layer_idx):
        seen.append(layer_idx)
        return None

    # The backend is irrelevant here; pin it so the test needs no device (no platform is resolved without one).
    monkeypatch.setattr(selector, "_cached_get_backend_cls", lambda *_args, **_kwargs: SDPABackend)
    monkeypatch.setattr(layer_mod.current_omni_platform, "ring_attention_layer_idx", _ring_layer_idx)
    od_config = SimpleNamespace(
        diffusion_attention_config=AttentionConfig(),
        diffusion_kv_mode=layer_mod.DiffusionKVCacheMode.DENSE_LEGACY,
        parallel_config=SimpleNamespace(ring_degree=1),
        diffusion_kv_cache_dtype=None,
        diffusion_kv_cache_skip_step_indices=None,
        diffusion_kv_cache_skip_layer_indices=None,
    )
    with set_current_diffusion_config(od_config):
        attention = layer_mod.Attention(
            num_heads=2, head_size=8, causal=False, softmax_scale=8**-0.5, prefix="transformer_blocks.5.attn"
        )
    assert attention.layer_idx == 5
    assert attention._ring_layer_idx is None
    assert seen == [5]
