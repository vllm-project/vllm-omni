# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.distributed import packed_qkv

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


def _fake_exchange(monkeypatch, world_size: int) -> None:
    monkeypatch.setattr(packed_qkv.dist, "get_world_size", lambda group=None: world_size)
    monkeypatch.setattr(packed_qkv.dist, "all_to_all_single", lambda out, inp, group=None: out.copy_(inp))


def _both_paths(monkeypatch, fn):
    kernel = fn()
    monkeypatch.setattr(packed_qkv, "HAS_TRITON", False)
    reference = fn()
    monkeypatch.setattr(packed_qkv, "HAS_TRITON", True)
    return kernel, reference


@hardware_test(res={"cuda": "L4"})
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("world_size, heads, head_dim", [(4, 24, 128), (2, 6, 96), (8, 40, 64)])
@torch.inference_mode()
def test_pack_kernel_matches_copy_path(monkeypatch, batch, world_size, heads, head_dim):
    _fake_exchange(monkeypatch, world_size)
    qkv = torch.randn(batch, 37, 3, heads, head_dim, device="cuda", dtype=torch.bfloat16)
    query, key, value = qkv.unbind(2)
    assert packed_qkv._pack_with_kernel(query, key, value)

    kernel, reference = _both_paths(monkeypatch, lambda: packed_qkv.packed_qkv_all_to_all(None, query, key, value))

    for out, ref in zip(kernel, reference, strict=True):
        torch.testing.assert_close(out, ref, rtol=0, atol=0)


@hardware_test(res={"cuda": "L4"})
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("world_size, local_heads, head_dim", [(4, 6, 128), (2, 3, 96), (8, 5, 64)])
@torch.inference_mode()
def test_unpack_kernel_matches_copy_path(monkeypatch, batch, world_size, local_heads, head_dim):
    _fake_exchange(monkeypatch, world_size)
    output = torch.randn(batch, 12 * world_size, local_heads, head_dim, device="cuda", dtype=torch.bfloat16)

    kernel, reference = _both_paths(monkeypatch, lambda: packed_qkv.packed_output_all_to_all(None, output))

    torch.testing.assert_close(kernel, reference, rtol=0, atol=0)
