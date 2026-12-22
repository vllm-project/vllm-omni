# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contracts for optional persistent MXFP8 storage."""

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.experimental.ar_diffusion.kv_cache.c8 import C8Pages, page_bytes
from vllm_omni.experimental.ar_diffusion.kv_cache.config import ARDiffusionKVConfig
from vllm_omni.experimental.ar_diffusion.kv_cache.paged_attention import paged_write_attn

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_c8_default_and_memory():
    assert not ARDiffusionKVConfig().npu_c8
    pool = C8Pages(3, 2, torch.device("cpu"))
    assert page_bytes(2) == 64 * 2 * 264
    assert sum(x.nbytes for x in pool.buffers) == 4 * page_bytes(2)


@pytest.mark.parametrize(
    "option",
    [
        {"quant_method": None},
        {"quant_method": "mxfp8"},
        {"fp8_fa_mode": "C8V16_TILING512"},
        {"fp8_kv_prepare": "head_major"},
        {"npu_lengths": None},
    ],
)
def test_c8_incompatible_options(option):
    attrs = dict(c8_state=(), quant_method="fp8", fp8_fa_mode=None, fp8_kv_prepare=None, npu_lengths=(1, 1))
    with pytest.raises(ValueError, match="C8 requires"):
        paged_write_attn(SimpleNamespace(**(attrs | option)), None, None, None, None, None, 1.0)


def test_c8_rejects_invalid_inputs_before_device_ops():
    pool = C8Pages(3, 2, torch.device("cpu"))
    x = torch.ones((1, 2, 128), dtype=torch.bfloat16)
    table = torch.zeros((1, 1), dtype=torch.int32)
    with pytest.raises(ValueError, match="BF16"):
        pool.run(x, x.float(), x, table, 1, 1.0, False, {}, 0)
    with pytest.raises(ValueError, match="block table"):
        pool.run(x, x, x, table, 65, 1.0, False, {}, 0)
    with pytest.raises(RuntimeError, match="tail mismatch"):
        pool.run(x, x, x, table, 2, 1.0, False, {}, 0)


@pytest.mark.parametrize("options", [{"lingbot_share_first_block_kv": True}, {"worldkv": {}}])
@pytest.mark.parametrize("direct", [True, False])
def test_c8_rejects_token_indexed_history(options, direct):
    from vllm_omni.experimental.ar_diffusion.runner import resolve_ar_diffusion_kv_config

    config = SimpleNamespace(model_config=options.copy())
    assert not resolve_ar_diffusion_kv_config(config).npu_c8
    if direct:
        config.ar_diffusion_kv_config = ARDiffusionKVConfig(npu_c8=True)
    else:
        config.model_config["ar_diffusion_kv_config"] = {"npu_c8": True}
    with pytest.raises(ValueError, match="C8 pages"):
        resolve_ar_diffusion_kv_config(config)
