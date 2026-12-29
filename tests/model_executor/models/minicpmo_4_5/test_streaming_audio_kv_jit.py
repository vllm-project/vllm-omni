# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The Whisper KV copy kernels compile once at warmup and never again for a new batch size or cache bucket."""

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.minicpmo_4_5 import streaming_audio_encoder as sae

pytestmark = [pytest.mark.core_model]

LAYERS, DIM, UNIT = 2, 64, 3
PLANES = LAYERS * 2
# (sessions, cache_len): the first entry plays the warmup launch. Later entries change the
# metadata slice offsets (batch size) and cache_len % 16, as live multi-session traffic does.
LAUNCHES = [(1, 25), (2, 48), (3, 32), (8, 7)]


def _variants(kernel) -> int:
    caches = getattr(kernel, "device_caches", None)
    if caches is None:
        pytest.skip("this Triton has no JITFunction.device_caches")
        raise AssertionError("unreachable")
    return sum((len(entry[0]) for entry in caches.values()), 0)


def _launch(kernel, n: int, cache_len: int, commit: bool) -> None:
    device = torch.device("cuda")
    cache = torch.randn(LAYERS, 2, n, cache_len + UNIT, DIM, device=device, dtype=torch.bfloat16)
    pasts = [min(cache_len, 2 + i) for i in range(n)]
    caps = [past + UNIT + 1 for past in pasts]
    bufs = [torch.randn(LAYERS, 2, cap, DIM, device=device, dtype=torch.bfloat16) for cap in caps]
    ptrs = [buf.data_ptr() for buf in bufs]
    block_d, num_warps = sae._kv_triton_block_d(DIM)
    if commit:
        meta = torch.tensor(ptrs + caps + pasts, device=device, dtype=torch.int64)
        kernel[(n * PLANES, UNIT, 1)](
            cache,
            meta[:n],
            meta[n : 2 * n],
            meta[2 * n :],
            cache_len,
            *cache.stride()[:4],
            num_planes=PLANES,
            d_dim=DIM,
            block_d=block_d,
            is_bf16=True,
            num_warps=num_warps,
        )
        torch.accelerator.synchronize()
        for b, (buf, past) in enumerate(zip(bufs, pasts, strict=True)):
            torch.testing.assert_close(buf[:, :, past : past + UNIT], cache[:, :, b, cache_len:], rtol=0, atol=0)
        return
    pads = [cache_len - past for past in pasts]
    meta = torch.tensor(ptrs + caps + pasts + pads, device=device, dtype=torch.int64)
    kernel[(n * PLANES, max(pasts), 1)](
        cache,
        meta[:n],
        meta[n : 2 * n],
        meta[2 * n : 3 * n],
        meta[3 * n :],
        *cache.stride()[:4],
        num_planes=PLANES,
        d_dim=DIM,
        block_d=block_d,
        is_bf16=True,
        num_warps=num_warps,
    )
    torch.accelerator.synchronize()
    for b, (buf, past, pad) in enumerate(zip(bufs, pasts, pads, strict=True)):
        torch.testing.assert_close(cache[:, :, b, pad : pad + past], buf[:, :, :past], rtol=0, atol=0)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not (torch.cuda.is_available() and sae.HAS_TRITON), reason="CUDA and Triton required")
@pytest.mark.parametrize("commit", [True, False], ids=["commit", "gather"])
def test_kv_kernels_compile_once_across_batch_sizes_and_buckets(commit: bool) -> None:
    kernel = sae._fused_kv_commit_kernel if commit else sae._fused_kv_gather_kernel
    n, cache_len = LAUNCHES[0]
    _launch(kernel, n, cache_len, commit)
    warm = _variants(kernel)
    for n, cache_len in LAUNCHES[1:]:
        _launch(kernel, n, cache_len, commit)
    assert _variants(kernel) == warm
